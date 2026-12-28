"""A game built up in stages, each predicted by its own part of one model: minutes, then who uses the ball, then what kind of
shot or turnover each use becomes, then whether it goes in, then how many chances a team gets. The score follows from those.

Who uses the ball comes from a graph of the players available: teammates exchange messages, so when a star is out the
others' shares move. No stage ever sees what really happened in an earlier one, only its prediction, and every input is
known before tip-off. Settings are chosen on 2021-22. Run after experiments.end_to_end, experiments.heights and experiments.minutes.
"""
import sys
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from experiments.combined import report
from experiments.compare_players import load_players
from experiments.end_to_end import MEN, RATES, inputs
from experiments.heights import heights
from nba_predictor import parse
from nba_predictor.fetch import RAW

SEASONS, TUNE, FIRST = [2022, 2023, 2024, 2025, 2026], 2021, 2020
MINUTES = "role + situation + coach"
TEAM = ["ortg_l", "ortg_m", "ortg_a_l", "ortg_a_m", "efg_l", "efg_a_l", "fg3_rate_a_l", "fg3_pct_a_l", "ft_rate_a_l", "tov_l", "tov_a_l", "oreb_l", "oreb_a_l",
        "pace", "off", "dfn", "elo", "rest", "b2b", "g7", "travel", "altitude", "lu_reg", "lu_box"]
GAME = ["home_court", "exp_pace", "league_pace", "league_ortg", "rtg_total", "playoffs", "no_fans"]
KINDS = 4  # two-point try, three-point try, trip to the line, turnover


def arrays():
    """Everything the model needs, once: inputs known before the game, and what happened, as targets."""
    path = RAW / "staged.npz"
    if path.exists() and "--rebuild" not in sys.argv:
        return dict(np.load(path))
    f = load_players().f
    totals, form, _, ids = inputs()
    tall = heights()
    m = pd.read_parquet(RAW / "minutes_predicted.parquet")
    mins = {(g, p): v for g, p, v in zip(m.game_id, m.player_id, m[MINUTES])}
    box = parse.load()[2]
    want = ["fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "tov", "ast", "oreb", "dreb", "pts", "min"]
    real = {(g, p): v for g, p, v in zip(box.game_id, box.player_id, box[want].to_numpy(float))}
    expected, happened = np.zeros(ids.shape, np.float32), np.zeros((*ids.shape, len(want)), np.float32)
    body = np.zeros((*ids.shape, 2), np.float32)
    size = {p: (h, q) for p, h, q in zip(tall.index, tall.height, tall.place)}
    for i, g in enumerate(f.game_id):
        for k in range(2):
            for j in range(MEN):
                p = ids[i, k, j]
                if p:
                    expected[i, k, j] = mins.get((g, p), 0)
                    happened[i, k, j] = real[g, p]
                    h, q = size.get(p, (np.nan, np.nan))
                    body[i, k, j] = ((h - 1.99) * 10 if h == h else 0, q - 2 if q == q else 0)
    parts = []
    for h in (1, 3):  # 45 and 300 day half-lives
        t = totals[..., h, :]
        league = totals[..., 3, 1:].sum((0, 1, 2)) / totals[..., 3, 0].sum()
        parts.append(((t[..., 1:] + 200 * league) / (t[..., :1] + 200)) / np.abs(league).clip(.01) - 1)
    # how each player's uses of the ball have ended, and how often shots went in
    t = totals[..., 4, :]
    at = {r: 1 + RATES.index(r) for r in ("fga", "fg3a", "fg3m", "fta", "tov", "pts")}
    three, line = t[..., at["fg3a"]], .44 * t[..., at["fta"]]
    two, lost = t[..., at["fga"]] - three, t[..., at["tov"]]
    kinds = np.stack([two, three, line, lost], -1)
    usual = kinds.sum((0, 1, 2)) / kinds.sum()
    mix = (kinds + 60 * usual) / (kinds.sum(-1, keepdims=True) + 60)
    made3 = (t[..., at["fg3m"]] + 150 * .36) / (three + 150)
    rate = totals[..., 3, :]
    use = ((rate[..., at["fga"]] + .44 * rate[..., at["fta"]] + rate[..., at["tov"]]) + 200 * .43) / (rate[..., 0] + 200)
    node = np.concatenate([*parts, np.log(mix), made3[..., None] * 10 - 3.6, np.log(use)[..., None], expected[..., None] / 24 - 1, form[..., 3:4], form[..., 4:6],
                           np.log1p(totals[..., 5, :1]) / 8, body], -1).clip(-6, 6).astype(np.float32)
    side = np.stack([f[[p + c for c in TEAM]].to_numpy(float) for p in ("h_", "a_")], 1)
    both = f[GAME].to_numpy(float)
    out = {"node": node, "mix": np.log(mix), "use": np.log(use), "made3": made3, "minutes": expected, "side": side, "both": both, "box": happened,
           "season": f.season.to_numpy(), "ok": (expected.sum(-1).min(-1) > 150) & f.margin.notna().to_numpy()}
    np.savez(path, **out)
    return out


class Mates(nn.Module):
    """One round of messages between available teammates, weighted by minutes."""

    def __init__(self, width, heads=4, drop=.1):
        super().__init__()
        self.heads, self.norm, self.q, self.out = heads, nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff, self.drop = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * width, width)), nn.Dropout(drop)

    def forward(self, x, minutes):
        b, n, w = x.shape
        q, k, v = self.q(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = q @ k.transpose(-1, -2) / (w // self.heads) ** .5 + torch.log(minutes / 48 + 1e-6)[:, None, None]
        x = x + self.drop(self.out((a.softmax(-1) @ v).transpose(1, 2).reshape(b, n, w)))
        return x + self.drop(self.ff(x))


class Staged(nn.Module):
    def __init__(self, nodes, sides, width=48, graph=True):
        super().__init__()
        self.enter, self.around = nn.Linear(nodes, width), nn.Linear(sides, width)
        self.mates = nn.ModuleList([Mates(width) for _ in range(2)]) if graph else []
        self.use, self.kind = nn.Linear(width, 1), nn.Linear(width, KINDS)
        self.make = nn.Linear(width, 3)
        self.chances = nn.Linear(sides, 1)
        for h in (self.use, self.kind, self.make, self.chances):
            nn.init.zeros_(h.weight), nn.init.zeros_(h.bias)
        self.base = nn.Parameter(torch.tensor([.17, 0., 1.2]))  # logits of making a two, a three (added to his own record) and a free throw
        self.level = nn.Parameter(torch.tensor(112.))

    def forward(self, node, side, minutes, use, mix, made3):
        x = self.enter(node) + self.around(side)[:, None]
        for layer in self.mates:
            x = layer(x, minutes)
        gone = minutes < 1
        share = (torch.log(minutes.clamp(min=1e-3)) + use + self.use(x)[..., 0]).masked_fill(gone, -30).log_softmax(-1)
        kind = (mix + self.kind(x)).log_softmax(-1)
        make = self.base + self.make(x)
        make = torch.stack([make[..., 0], make[..., 1] + torch.logit(made3), make[..., 2]], -1)
        return share, kind, make, self.level + 5 * self.chances(side)[:, 0]


def points(share, kind, make, chances):
    """Expected points per player."""
    p = torch.sigmoid(make)
    each = 2 * kind[..., 0].exp() * p[..., 0] + 3 * kind[..., 1].exp() * p[..., 1] + kind[..., 2].exp() * p[..., 2] / .44
    return chances[:, None] * share.exp() * each


def prepare(z, season):
    """Both sides of each game as rows, standardised on the training seasons."""
    s, ok = z["season"], z["ok"]
    side = np.concatenate([z["side"], z["side"][:, ::-1], np.repeat(z["both"][:, None], 2, 1), np.tile([[[1.], [-1.]]], (len(s), 1, 1)) * z["both"][:, None, :1]], -1)
    tr = ok & (s >= FIRST) & (s < season)
    mu, sd = np.nanmean(side[tr], (0, 1)), np.nanstd(side[tr], (0, 1)) + 1e-6
    side = np.nan_to_num((side - mu) / sd).clip(-5, 5)
    t = lambda v: torch.tensor(v.reshape(-1, *v.shape[2:]), dtype=torch.float32)
    x = [t(z["node"]), t(side), t(z["minutes"]), t(z["use"]), t(z["mix"]), t(z["made3"])]
    b = t(z["box"])
    fga, fgm, fg3a, fg3m, fta, ftm, tov = b[..., :7].unbind(-1)
    kinds = torch.stack([fga - fg3a, fg3a, .44 * fta, tov], -1)
    y = {"kinds": kinds, "tries": torch.stack([fga - fg3a, fg3a, fta], -1), "made": torch.stack([fgm - fg3m, fg3m, ftm], -1), "points": b[..., 10]}
    return x, y, np.repeat(tr, 2), np.repeat(s == season, 2)


def fit(job):
    season, epochs, rate, decay, weight, graph, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    z = arrays()
    x, y, tr, te = prepare(z, season)
    rows, age = np.flatnonzero(tr), season - np.repeat(z["season"], 2)
    w = torch.tensor(.5 ** (age / 4), dtype=torch.float32)
    m = Staged(x[0].shape[-1], x[1].shape[-1], graph=graph)
    opt = torch.optim.AdamW(m.parameters(), lr=rate, weight_decay=decay)
    steps = epochs * (len(rows) // 256)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, max(steps, 1))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(rows), len(rows) // 256):
            b = torch.tensor(b)
            share, kind, make, chances = m(*(v[b] for v in x))
            k, seen = y["kinds"][b], (x[2][b] >= 1).float()
            used = k.sum(-1) * seen
            loss = -(used / used.sum(-1, keepdim=True) * share * seen).sum(-1) * 3  # who
            loss = loss - (k * kind).sum((-1, -2)) / 100  # what
            tries, made = y["tries"][b], y["made"][b]
            loss = loss + (bce(make, (made / tries.clamp(min=1)).clamp(0, 1), reduction="none") * tries).sum((-1, -2)) / 100  # does it go in
            loss = loss + (chances - k.sum((-1, -2))) ** 2 / 150  # how many chances
            team = points(share, kind, make, chances).sum(-1)
            loss = loss + weight * (team - y["points"][b].sum(-1)) ** 2 / 288
            loss = (loss * w[b]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step(), plan.step()
    m.eval()
    with torch.no_grad():
        idx = torch.tensor(np.flatnonzero(te))
        got = [v.numpy() for v in m(*(v[idx] for v in x))]
        pts = points(*(torch.tensor(v) for v in got)).numpy()
    return job, got, pts


def simulate(got, n=1000, seed=0):
    """Play each game n times: a shared pace, then who uses each chance, how it ends and whether it goes in."""
    rng = np.random.default_rng(seed)
    share, kind, make, chances = got
    g = len(share) // 2
    out = np.zeros((g, n), np.float32)
    pace = rng.normal(0, 5, (g, n))
    for side, sign in ((0, 1), (1, -1)):
        s, k, p, c = np.exp(share[side::2]), np.exp(kind[side::2]), 1 / (1 + np.exp(-make[side::2])), chances[side::2]
        # chance that one use ends in 0, 1, 2 or 3 points; a trip to the line is two free throws
        trip = k[..., 2] / .88
        ends = np.stack([trip * 2 * p[..., 2] * (1 - p[..., 2]), k[..., 0] * p[..., 0] + trip * p[..., 2] ** 2, k[..., 1] * p[..., 1]], -1)
        shift = np.exp(rng.normal(0, .25, (g, n, s.shape[1]))) * s[:, None]  # minutes and roles never go to plan
        shift /= shift.sum(-1, keepdims=True)
        team = np.einsum("gnm,gmk->gnk", shift, ends)
        uses = np.maximum(rng.normal(c[:, None] + pace, 4), 60).round().astype(int)
        three = rng.binomial(uses, team[..., 2])
        two = rng.binomial(uses - three, np.clip(team[..., 1] / (1 - team[..., 2]), 0, 1))
        one = rng.binomial(uses - three - two, np.clip(team[..., 0] / (1 - team[..., 2] - team[..., 1]), 0, 1))
        out += sign * (3 * three + 2 * two + one)
    return out


def main():
    z = arrays()
    f = load_players().f
    y = f.set_index("game_id")
    margin = lambda pts: pts.sum(-1)[::2] - pts.sum(-1)[1::2]
    k21 = z["season"] == TUNE
    truth = f.margin[k21].to_numpy()
    with get_context("spawn").Pool(4) as pool:
        grid = [(TUNE, e, r, d, w, True, 0) for e, r, d, w in product((3, 8, 20), (1e-3, 3e-3), (.1,), (1., 4.))]
        tried = []
        for job, got, pts in pool.imap_unordered(fit, grid):
            tried.append((np.mean((truth - margin(pts)) ** 2), job))
        for v, job in sorted(tried, key=lambda t: t[0]):
            print(round(v, 2), job[1:5], flush=True)
        best = min(tried, key=lambda t: t[0])[1][1:5]
        jobs = [(s, *best, g, seed) for s in [TUNE, *SEASONS] for g in (True, False) for seed in range(3)]
        done = pool.map(fit, jobs, chunksize=1)
    parts = {}
    for graph in (True, False):
        frame = []
        for s in [TUNE, *SEASONS]:
            runs = [(got, pts) for job, got, pts in done if job[0] == s and job[5] == graph]
            got = [np.mean([r[0][i] for r in runs], 0) for i in range(4)]
            pts = np.mean([r[1] for r in runs], 0)
            sims = simulate(got) if graph else None
            d = pd.DataFrame({"margin": margin(pts), "total": pts.sum(-1)[::2] + pts.sum(-1)[1::2]}, index=f.game_id[z["season"] == s])
            if graph:
                d["sim"] = ((sims > 0).mean(1) + (sims == 0).mean(1) / 2).clip(.005, .995)
                d["spread"] = sims.std(1)
            frame.append(d)
        parts[graph] = pd.concat(frame)
    parts[True].to_parquet(RAW / "predictions_staged.parquet")
    daily = pd.read_parquet(RAW / "predictions_moments.parquet")["new report"]
    daily = daily[y.season[daily.index] >= 2022]
    early = (y.season[daily.index] <= 2024).to_numpy()
    a, b = parts[True].margin[daily.index], daily
    plain = parts[False].margin[daily.index]
    w = np.linalg.lstsq(np.c_[a, b][early], y.margin[daily.index][early].to_numpy(), rcond=None)[0]
    print("weights of the staged and the current model, fitted on 2022-23 to 2024-25:", w.round(3))
    frame = lambda m: pd.DataFrame({"margin": m, "odds": m / 7.5})
    sim = parts[True].sim[daily.index]
    preds = {"current model": frame(b), "staged": frame(a), "staged, players apart (no graph)": frame(plain), "staged, chance from simulation": pd.DataFrame({"margin": a, "odds": np.log(sim / (1 - sim))}),
             "blended": frame(w[0] * a + w[1] * b)}
    report(preds, y, "current model")
    print("simulated spread", parts[True].spread.mean().round(2), "total error", {s: round(float((y.total - parts[True].total)[daily.index][m].abs().mean()), 3) for s, m in (("early", early), ("later", ~early))})
    # who uses the ball, and points per player, when a leading user is out
    box, sh = z["box"].reshape(-1, MEN, 12), {}
    for graph in (True, False):
        e = []
        for s in SEASONS:
            runs = [(got, pts) for job, got, pts in done if job[0] == s and job[5] == graph]
            rows = np.repeat(z["season"] == s, 2)
            real = box[rows]
            on = (z["minutes"].reshape(-1, MEN)[rows] >= 12) & (real[..., 11] > 0)
            e.append(np.abs(np.mean([p for _, p in runs], 0) - real[..., 10])[on])
        sh[graph] = np.concatenate(e)
    d = sh[True] - sh[False]
    print(f"points per player, miss: with the graph {sh[True].mean():.3f}, players apart {sh[False].mean():.3f}, change {d.mean():+.4f} (+/- {1.96 * d.std() / len(d) ** .5:.4f})")


if __name__ == "__main__":
    main()
