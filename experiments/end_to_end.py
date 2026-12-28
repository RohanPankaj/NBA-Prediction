"""Learn how fast the past fades, what each box-score line is worth, how much to shrink and who plays how long,
all together, by gradient descent on the game's margin.

Every available player carries running totals at six speeds. The model learns a mix of speeds for each stat (a mix can bend
into a power law and many other shapes), then a value per minute and minutes for each player. Everything starts from hand-set
values and is pulled back toward them. Steps, learning rate and pull are chosen on 2021-22. Run after experiments.combined.
"""
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import softplus

from experiments.combined import report
from experiments.compare_players import load_players
from experiments.losses import student_t
from nba_predictor import parse
from nba_predictor.dataset import design
from nba_predictor.fetch import RAW
from nba_predictor.player_models import season_weights

SEASONS, TUNE = [2022, 2023, 2024, 2025, 2026], 2021
HALF = np.array([15, 45, 120, 300, 700, 2000.0])  # days
START = np.array([0, .05, .15, .4, .3, .1])  # the mix each stat starts from, close to one 400-day half-life
RATES = ["pts", "fga", "fg3a", "fg3m", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pm"]
WORTH = [1., -.7, 0, .4, -.1, .7, .3, .7, 1, .7, -1, -.4, .1]  # value of one of each, about a game score
WORTH = np.array(WORTH) * .3
MEN = 13


def inputs():
    """(games, 2, men, speeds, 1 + stats) running totals before each game, and minutes information."""
    path = RAW / "end_to_end.npz"
    if path.exists():
        z = np.load(path)
        return z["totals"], z["form"], z["actual"], z["ids"]
    games, _, players = parse.load()
    f = load_players().f
    at = {g: i for i, g in enumerate(f.game_id)}
    p = players.merge(games[["game_id", "date", "home"]], on="game_id").sort_values(["date", "game_id"])
    p = p[p.game_id.isin(at)]
    totals, form = np.zeros((len(f), 2, MEN, len(HALF), 1 + len(RATES)), np.float32), np.zeros((len(f), 2, MEN, 6), np.float32)
    actual, state = np.zeros((len(f), 2, MEN), np.float32), {}
    slot = {}
    x = p[["min", *RATES]].to_numpy(float)
    days = (p.date - p.date.min()).dt.days.to_numpy()
    for i, (g, team, home, pid, active, start) in enumerate(zip(p.game_id, p.team, p.home, p.player_id, p.active, p.starter)):
        s = state.get(pid)
        if active:
            side = (at[g], int(team != home))
            slot.setdefault(side, []).append((i, pid, start, None if s is None else (s[0] * .5 ** ((days[i] - s[1]) / HALF)[:, None], s[2], s[3], s[4], days[i] - s[1])))
        if x[i, 0] >= 1:
            fade = 0 if s is None else s[0] * .5 ** ((days[i] - s[1]) / HALF)[:, None]
            slow, fast, st = (x[i, 0], x[i, 0], float(start)) if s is None else (s[2] + .08 * (x[i, 0] - s[2]), s[3] + .3 * (x[i, 0] - s[3]), s[4] + .16 * (start - s[4]))
            state[pid] = (fade + x[i][None], days[i], slow, fast, st)
        elif active and s is not None:
            state[pid] = (s[0], s[1], s[2], s[3] * .85, s[4])
    ids = np.zeros((len(f), 2, MEN), int)
    for (g, k), men in slot.items():
        men.sort(key=lambda m: -(0 if m[3] is None else m[3][1] + m[3][2]) - 20 * m[2])
        for j, (i, pid, start, s) in enumerate(men[:MEN]):
            ids[g, k, j], actual[g, k, j] = pid, x[i, 0]
            form[g, k, j] = (1, 0, 0, start, 0, 0) if s is None else (1, s[1], s[2], start, s[3], min(s[4], 60) / 60)
            if s is not None:
                totals[g, k, j] = s[0]
    np.savez(path, totals=totals, form=form, actual=actual, ids=ids)
    return totals, form, actual, ids


class Model(torch.nn.Module):
    def __init__(self, league, team, flat):
        super().__init__()
        p = lambda v: torch.nn.Parameter(torch.tensor(np.asarray(v), dtype=torch.float32))
        self.mix = p(np.tile(np.log(START + .02), (1 + len(RATES), 1)))  # the first row is for minutes of evidence
        self.prior = p(np.full(len(RATES), np.log(400.)))
        self.typical = p(np.zeros(len(RATES)))  # shift of the level newcomers shrink to, in shares of the league rate
        self.worth = p(WORTH)
        self.newcomer = p(-.03)
        self.minutes = p([0., .5, .5, 4.6, -1.7, 0.])  # constant, usual, recent, starting, usual starts, days out
        self.team = p(team)
        self.scale, self.dof = p(np.log(12.5)), p(2.)
        self.whole = p(.3)
        self.register_buffer("league", torch.tensor(league, dtype=torch.float32))
        self.start = {n: v.detach().clone() for n, v in self.named_parameters()}

    def forward(self, totals, form, x):
        mix = torch.softmax(self.mix[1:], -1)  # stats, speeds
        made = torch.einsum("gsmkr,rk->gsmr", totals[..., 1:], mix)
        time = torch.einsum("gsmk,rk->gsmr", totals[..., 0], mix)
        m0 = self.prior.exp()
        rate = (made + m0 * self.league * (1 + self.typical)) / (time + m0) - self.league
        own = time[..., 0] / (time[..., 0] + 300)
        value = 48 * (rate @ self.worth) + 48 * self.newcomer * (1 - own)
        here = form[..., 0]
        want = softplus((form[..., 1:3] @ self.minutes[1:3]) + self.minutes[0] + form[..., 3] * self.minutes[3] + form[..., 4] * self.minutes[4]
                        + form[..., 5] * self.minutes[5]) * here
        share = 240 * want / want.sum(-1, keepdim=True).clamp(min=1)
        strength = (share * value).sum(-1) / 48
        return self.whole * (strength[:, 0] - strength[:, 1]) + x @ self.team, share

    def pull(self):
        keep = {"team": 0, "mix": 1, "prior": 4, "typical": 20, "worth": 60, "minutes": 1, "newcomer": 100, "whole": 0, "scale": 0, "dof": 1}
        return sum(keep[n] * ((v - self.start[n]) ** 2).sum() for n, v in self.named_parameters() if keep[n])


def fit(job):
    season, steps, rate, pull = job
    torch.set_num_threads(1)
    torch.manual_seed(0)
    d = load_players("started")
    f, (totals, form, actual, _) = d.f, inputs()
    f = f.reset_index(drop=True)
    tr, te = ((f.season < season) & (f.season_day.notna())).to_numpy(), (f.season == season).to_numpy()
    x = design(f, "margin").to_numpy(float)
    x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
    x = np.c_[(x - x[tr].mean(0)) / (x[tr].std(0) + 1e-9), np.ones(len(x))]
    w = season_weights(f, tr).astype(np.float32)
    ridge = np.full(x.shape[1], 3000.0)
    ridge[-1] = 0
    y = f.margin.to_numpy(float)
    team = np.linalg.solve((x[tr].T * w) @ x[tr] + np.diag(ridge), (x[tr].T * w) @ y[tr]) * .6
    s = totals[tr].reshape(-1, len(HALF), 1 + len(RATES))[:, 3].sum(0)
    m = Model(s[1:] / s[0], team, None)
    t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    A, F, X, Y, W, M = t(totals[tr]), t(form[tr]), t(x[tr]), t(y[tr]), t(w / w.sum()), t(actual[tr])
    M = 240 * M / M.sum(-1, keepdim=True).clamp(min=1)
    slow = ["team", "worth", "newcomer", "typical"]
    opt = torch.optim.Adam([{"params": [v for n, v in m.named_parameters() if n in slow], "lr": rate * .2}, {"params": [v for n, v in m.named_parameters() if n not in slow], "lr": rate}])
    n, rng, size = len(Y), torch.Generator().manual_seed(0), 1024
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = (rate * .2 if g is opt.param_groups[0] else rate) * (1 - step / steps)
        b = torch.randint(0, n, (size,), generator=rng)
        out, share = m(A[b], F[b], X[b])
        loss = (W[b] * n * student_t(out, Y[b], m.scale.exp(), 2.5 + m.dof.exp())).mean()
        loss = loss + .002 * (W[b, None, None] * n * (share - M[b]) ** 2 * F[b][..., 0]).mean()
        loss = loss + pull * m.pull() / n + 3000 * (m.team[:-1] ** 2).sum() / (2 * 12.5 ** 2 * float(w.sum()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out, share = m(t(totals[te]), t(form[te]), t(x[te]))
    got = pd.DataFrame({"margin": out.numpy(), "odds": out.numpy() / 7.4}, index=f.game_id[te])
    learned = {n: v.detach().numpy().round(3).tolist() for n, v in m.named_parameters() if n != "team"}
    return job, got, learned


def main():
    inputs()
    y = load_players().f.set_index("game_id")
    q = lambda p: np.logaddexp(0, -np.where(y.margin[p.index] > 0, 1, -1) * p.odds).mean() + .5 * np.log(((y.margin[p.index] - p.margin) ** 2).mean())
    with get_context("spawn").Pool(4) as pool:
        tried = pool.map(fit, [(TUNE, *c) for c in product((0, 300, 1500), (.003, .01, .03), (.1, 1, 10)) if c[0] or c[1:] == (.003, .1)], chunksize=1)
        for j, p, _ in sorted(tried, key=lambda r: q(r[1])):
            print(j[1:], round(q(p), 4))
        best = min(tried, key=lambda r: q(r[1]))[0][1:]
        print("steps, learning rate, pull:", best)
        done = pool.map(fit, [(s, *best) for s in SEASONS], chunksize=1)
        fixed = pool.map(fit, [(s, 0, .003, .1) for s in SEASONS], chunksize=1)
    print({n: v for n, v in done[-1][2].items()})
    mix = np.exp(np.array(done[-1][2]["mix"])[1:])
    print(pd.DataFrame((mix / mix.sum(1, keepdims=True)).round(2), index=RATES, columns=HALF.astype(int)))
    e2e = pd.concat([p for _, p, _ in done])
    daily = pd.read_parquet(RAW / "predictions_combined.parquet")["minutes model told the starters"].loc[e2e.index]
    preds = {"daily, minutes told the starters": daily, "hand-set values, no descent": pd.concat([p for _, p, _ in fixed]), "end to end": e2e,
             "half and half": (daily + e2e) / 2}
    report(preds, y, "daily, minutes told the starters")
    e2e.to_parquet(RAW / "predictions_end_to_end.parquet")


if __name__ == "__main__":
    main()
