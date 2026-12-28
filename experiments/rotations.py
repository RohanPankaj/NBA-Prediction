"""Can minutes be predicted better by reading the whole team at once?

    python -m experiments.rotations          # walk-forward test against the model of minutes.py; about an hour and a half on 4 cores
    python -m experiments.rotations train    # writes nba_predictor/rotations.npz, for the season after the last full one

Settings were chosen on 2022-23 to 2024-25. Made-up training games (a player removed and his minutes shared out, or noise added to
the inputs) were tried and did not help, and neither did training longer: 100 epochs instead of 14 raised the error
on 2023-24 from 4.40 to 4.69 minutes.
"""
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch import nn

from nba_predictor import minutes, parse, rotations
from nba_predictor.fetch import RAW

warnings.filterwarnings("ignore")
SEASONS = [2022, 2023, 2024, 2025, 2026]
EPOCHS, RATE, DECAY, BATCH = 14, .0028, .0079, 256
WIDTH, LAYERS, HEADS, DROPOUT = 128, 3, 4, .16
NETS = 3  # averaged, each from its own random start


class Net(nn.Module):
    """Attention between teammates, available and missing, then 240 minutes split between those available."""

    def __init__(self, inputs):
        super().__init__()
        w = WIDTH
        self.own = nn.Sequential(nn.Dropout(.05), nn.Linear(inputs, w), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(w, w))
        self.gone = nn.Sequential(nn.Linear(7, w), nn.GELU(), nn.Linear(w, w))
        self.qkv = nn.ModuleList(nn.Linear(w, 3 * w) for _ in range(LAYERS))
        self.norm1, self.norm2 = (nn.ModuleList(nn.LayerNorm(w) for _ in range(LAYERS)) for _ in range(2))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(2 * w, w), nn.Dropout(DROPOUT)) for _ in range(LAYERS))
        self.pair = nn.Parameter(torch.zeros(LAYERS, HEADS, 3))  # how far apart two players' positions are, and whether the other plays
        self.last, self.out, self.gain = nn.LayerNorm(w), nn.Linear(w, 1), nn.Parameter(torch.tensor(1.))
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, d):
        v = torch.cat([self.own(d["x"]), self.gone(d["gone"])], 1)
        on, pos = torch.cat([d["on"], d["gone_on"]], 1), torch.cat([d["pos"], d["gone_pos"]], 1)
        n, men, w = v.shape
        apart = (pos[:, :, None] - pos[:, None]).abs()
        here = torch.cat([d["on"], torch.zeros_like(d["gone_on"])], 1)[:, None].expand(-1, men, -1).float()
        pair = torch.stack([apart, apart ** 2 / 4, here], -1)
        for i in range(LAYERS):
            q, k, u = (z.view(n, men, HEADS, -1).transpose(1, 2) for z in self.qkv[i](self.norm1[i](v)).chunk(3, -1))
            bias = (pair @ self.pair[i].T).permute(0, 3, 1, 2).masked_fill(~on[:, None, None], -1e9)
            v = v + nn.functional.scaled_dot_product_attention(q, k, u, attn_mask=bias).transpose(1, 2).reshape(n, men, w)
            v = v + self.mlp[i](self.norm2[i](v))
        score = self.gain * d["prior"] + self.out(self.last(v[:, :d["x"].shape[1]]))[..., 0]
        return 240 * score.masked_fill(~d["on"], -1e9).softmax(-1)


def fit(d, seed):
    """Train one network on packed games; returns its averaged weights."""
    torch.manual_seed(seed)
    d = {k: torch.from_numpy(v) for k, v in d.items() if k != "row"}
    n, net = len(d["x"]), Net(d["x"].shape[2])
    best = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, RATE, total_steps=EPOCHS * -(-n // BATCH), pct_start=.15)
    slow = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for _ in range(EPOCHS):
        for i in torch.randperm(n).split(BATCH):
            b = {k: v[i] for k, v in d.items()}
            b["x"][torch.rand(len(i)) < .5, :, -2:] = 0  # hide the starters of half the teams, so it works before and after they are named
            miss = net(b) - b["actual"]
            w = b["on"] * b["weight"]
            loss = (nn.functional.huber_loss(miss, torch.zeros_like(miss), reduction="none", delta=6.) * w).sum() / w.sum() * 5
            best.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            best.step(), plan.step()
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    slow[k].lerp_(v, .01)
    return {k: v.numpy() for k, v in slow.items()}


def job(j):
    torch.set_num_threads(1)
    kind, season, seed = j
    a, missing = pd.read_parquet(RAW / "rotations.parquet"), pd.read_parquet(RAW / "rotations_missing.parquet")
    te = a[a.season == season]
    unknown = te.assign(starting=np.nan)
    if kind == "trees":
        both = a.assign(starting=a.starting.where(a.season < season))
        return kind, season, seed, rotations.trees(both, season, 1), rotations.trees(a, season, 1)
    if kind == "now":
        p = minutes.predict(a, minutes.ALL, [season])[te.index]
        return kind, season, seed, p, p
    _, scale = rotations.pack(a[a.season < 2022], missing)
    d, _ = rotations.pack(a[a.season < season], missing, scale)
    w = fit(d, seed)
    if kind == "final":
        return w, scale
    made = []
    for t in (unknown, te):
        d, _ = rotations.pack(t, missing, scale)
        made.append(rotations.unpack(d, rotations.forward(w, d), t.index))
    return kind, season, seed, *made


def prepare():
    a, missing, f = rotations.table(*parse.load())
    keep = dict.fromkeys(["game_id", "team", "player_id", "date", "season", "actual", "hurt", "starting", *rotations.COLUMNS])
    a[list(keep)].to_parquet(RAW / "rotations.parquet")
    missing.to_parquet(RAW / "rotations_missing.parquet")
    return a, f


def train(pool, season):
    res = pool.map(job, [("final", season, s) for s in range(NETS)], chunksize=1)
    out = {f"{i}/{k}": v.astype(np.float16) for i, (w, _) in enumerate(res) for k, v in w.items()}
    np.savez_compressed(rotations.MODEL, nets=NETS, season=season, **res[0][1], **out)


def main():
    a, _ = prepare()
    with get_context("spawn").Pool(4) as pool:
        if sys.argv[1:] == ["train"]:
            return train(pool, a.season.max())
        jobs = [("net", y, s) for y in reversed(SEASONS) for s in range(NETS)] + [(k, y, 0) for y in SEASONS for k in ("trees", "now")]
        res = pool.map(job, jobs, chunksize=1)
    a = a[a.season.isin(SEASONS)]
    made = {}
    for i, mode in ((3, "starters unknown"), (4, "starters known")):
        part = {k: sum(pd.concat([r[i] for r in res if r[0] == k and r[2] == s]) for s in range(n)) / n for k, n in (("net", NETS), ("trees", 1), ("now", 1))}
        made[f"network, {mode}"], made[f"trees, {mode}"] = part["net"], part["trees"]
        made[f"both, {mode}"] = rotations.scaled(rotations.NET_SHARE * part["net"] + (1 - rotations.NET_SHARE) * part["trees"], a)
    made = pd.DataFrame({"recent average": a.expected, "minutes.py": part["now"], **made})
    made.to_parquet(RAW / "rotations_predicted.parquet")
    rng = np.random.default_rng(0)
    for split, k in (("2022-23 to 2024-25", a.season <= 2024), ("test seasons", a.season >= 2025)):
        print(split, k.sum(), "player-games")
        base = (made["minutes.py"] - a.actual).abs()[k]
        for n in made:
            e = (made[n] - a.actual)[k]
            by = pd.DataFrame({"d": e.abs() - base, "n": 1}).groupby(a.date[k]).sum()
            pick = rng.integers(0, len(by), (3000, len(by)))
            low, high = np.quantile(by.d.to_numpy()[pick].sum(1) / by.n.to_numpy()[pick].sum(1), [.025, .975])
            print(f"  {n:26s} error {e.abs().mean():.3f} ({low:+.3f} to {high:+.3f})  root mean square {np.sqrt((e ** 2).mean()):.3f}  within 5 min {(e.abs() <= 5).mean():.1%}")


if __name__ == "__main__":
    main()
