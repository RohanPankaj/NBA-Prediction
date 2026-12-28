"""Do the neural networks get better with far more training?

Each trains for 100 epochs on seasons before 2024-25. The epoch is chosen on 2024-25 and scored on later games.
``stretched`` is the usual schedule (the learning rate rises, then falls to nothing) spread over all the epochs;
``steady`` keeps a low learning rate throughout. Both ridge regressions, trained on the same games, are the yardstick.
"""
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch import nn

from nba_predictor import models, parse, player_models
from nba_predictor.fetch import RAW
from nba_predictor.players import build_players

EPOCHS = 100
CHOOSE, UNTOUCHED = 2024, pd.Timestamp("2026-12-28")
DATA, OUT = RAW / "long_training.pkl", RAW / "long_training"
RUNS = [("graph", s, m) for s in ("stretched", "steady") for m in (0, 1)] + [
    ("mlp", s, m) for s in ("stretched", "steady") for m in (0, 1)] + [
    (k, "stretched", m) for k in ("lineup", "lstm", "transformer") for m in (0, 1)]


def prepare():
    games, teams, lines = parse.load()
    games = games[games.date < UNTOUCHED]
    teams, lines = teams[teams.game_id.isin(games.game_id)], lines[lines.game_id.isin(games.game_id)]
    f, lineup, nodes, edges = build_players(games, teams, lines)
    d = models.Data.make(f, teams, lineup)
    k = (f.season >= models.PLAYER_ERA).to_numpy()
    f = f[k].reset_index(drop=True)
    d = models.Data(f, d.xm[k].reset_index(drop=True), d.xt[k].reset_index(drop=True), d.seq[k], d.lineup[k])
    tr = (f.season < CHOOSE).to_numpy()
    p = player_models.PlayerData(f, nodes[k], edges[k])
    every = np.ones(len(f), bool)
    pd.to_pickle({"d": d, "p": p, "team ridge": np.stack(models.ridge(d, tr, every), 1), "player ridge": np.stack(player_models.player_ridge(False)(p, tr, every), 1)}, DATA)


def graph_inputs(p, tr, base):
    mask = p.nodes[..., -1] > 0
    flat = p.nodes[tr][mask[tr]][:, :-1]
    node = np.clip((p.nodes[..., :-1] - flat.mean(0)) / (flat.std(0) + 1e-6), -5, 5) * mask[..., None]
    cm, ct = p.context()
    ct = np.hstack([ct, p.f[["league_ortg", "league_pace"]].to_numpy(np.float32)])
    cm, ct = ((c - c[tr].mean(0)) / (c[tr].std(0) + 1e-6) for c in (cm, ct))
    parts = [node, p.nodes[..., 0] / 48, mask, p.edges / np.array([4, 4, 1], np.float32), cm, ct]
    return [torch.tensor(x if x.dtype == bool else x.astype(np.float32)) for x in parts], base


def table_inputs(d, tr):
    nm, nt = models.Norm(d.xm[tr]), models.Norm(d.xt[tr])
    return [torch.cat([nm(d.xm), nt(d.xt)], 1), torch.tensor(d.seq), torch.tensor(d.lineup / models.LINEUP_SCALE)]


def train(run):
    kind, schedule, member = run
    torch.set_num_threads(1)
    start, saved = time.time(), pd.read_pickle(DATA)
    d, p = saved["d"], saved["p"]
    f, y = d.f, d.f[["margin", "total"]].to_numpy(np.float32)
    tr = (f.season < CHOOSE).to_numpy()
    ids = np.flatnonzero(tr)
    torch.manual_seed(member)
    if kind == "graph":
        x, base = graph_inputs(p, tr, saved["player ridge"].astype(np.float32))
        net, lr, decay, size = player_models.PlayerGraph("graph"), 5e-4, .1, 128
        call = net
    else:
        x, base = table_inputs(d, tr), np.tile(y[tr].mean(0), (len(y), 1))
        n = x[0].shape[1]
        net = models.TabNet(n, "mlp") if kind == "mlp" else models.LineupNet(n, d.lineup.shape[-1]) if kind == "lineup" else models.SeqNet(n, d.seq.shape[-1], d.seq.shape[2], kind)
        lr, decay, size = 5e-4, .05, 256
        call = lambda *t: net(*t).mean(1)
    scale = y[tr].std(0)
    goal = torch.tensor((y - base) / scale)
    w = torch.tensor(player_models.season_weights(f, tr))
    opt = torch.optim.AdamW(net.parameters(), lr=lr if schedule == "stretched" else lr / 5, weight_decay=decay if schedule == "stretched" else decay * 5)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * lr, total_steps=EPOCHS * (len(ids) // size + 1)) if schedule == "stretched" else None
    out = []

    def look():
        net.eval()
        with torch.no_grad():
            out.append(torch.cat([call(*(t[b] for t in x))[:, 0] for b in torch.arange(len(y)).split(1024)]).numpy() * scale[0] + base[:, 0])

    look()
    for _ in range(EPOCHS):
        net.train()
        for b in torch.randperm(len(ids)).split(size):
            j = torch.tensor(ids)[b]
            loss = (((call(*(t[j] for t in x)) - goal[j]) ** 2).mean(1) * w[b]).sum() / w[b].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if plan:
                plan.step()
        look()
    np.save(OUT / f"{kind}-{schedule}-{member}.npy", np.stack(out).astype(np.float32))
    print(*run, f"{time.time() - start:.0f}s", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    prepare()
    with get_context("spawn").Pool(4) as pool:
        list(pool.imap_unordered(train, RUNS, chunksize=1))
    summary()


def summary():
    from experiments.combined import report
    saved = pd.read_pickle(DATA)
    f, y = saved["d"].f, saved["d"].f.margin.to_numpy()
    parts = {"train": (f.season < CHOOSE).to_numpy(), "choose": (f.season == CHOOSE).to_numpy(), "test": (f.season > CHOOSE).to_numpy()}
    miss = lambda p, k: float(np.sqrt(np.mean((p[k] - y[k]) ** 2)))
    blend = .453 * saved["team ridge"][:, 0] + .638 * saved["player ridge"][:, 0]
    for n, p in (("team ridge", saved["team ridge"][:, 0]), ("player ridge", saved["player ridge"][:, 0]), ("both, as in the daily predictor", blend)):
        print(f"{n:34s}", {k: round(miss(p, v), 3) for k, v in parts.items()})
    preds = {"daily blend": blend}
    for kind, schedule in dict.fromkeys(r[:2] for r in RUNS):
        files = sorted(OUT.glob(f"{kind}-{schedule}-*.npy"))
        if not files:
            continue
        p = np.mean([np.load(x) for x in files], 0)
        c = {k: [miss(e, v) for e in p] for k, v in parts.items()}
        best = int(np.argmin(c["choose"]))
        print(f"{kind} {schedule} ({len(files)} runs): chosen epoch {best}; test then {c['test'][best]:.3f}, after 8 {c['test'][8]:.3f}, after {len(p) - 1} {c['test'][-1]:.3f}, best possible {min(c['test']):.3f} at {int(np.argmin(c['test']))}; "
              f"train {c['train'][0]:.2f} -> {c['train'][best]:.2f} -> {c['train'][-1]:.2f}")
        preds[f"{kind} {schedule}, chosen epoch"] = p[best]
        # how much of the network's opinion the blend wants, fitted on the season used to choose
        k, gap = parts["choose"], p[best] - blend
        share = float(np.clip((gap[k] @ (y - blend)[k]) / (gap[k] @ gap[k]), 0, 1))
        preds[f"  blend + {share:.2f} of it"] = blend + share * gap
    keep = parts["choose"] | parts["test"]
    report({n: pd.DataFrame({"margin": p[keep], "odds": p[keep] / 7.5}, index=f.game_id[keep]) for n, p in preds.items()}, f.set_index("game_id"), "daily blend")


if __name__ == "__main__":
    summary() if sys.argv[1:] == ["summary"] else main()
