"""Score the settings found by experiments.tune, on the seasons it used and on the seasons it never saw.

Then tunes the linear models themselves (penalties, mix, how fast old seasons fade) on the same earlier seasons.
Run after experiments.tune and experiments.combined.
"""
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.combined import joint, linear, report
from experiments.losses import student_t
from experiments.tune import SHAPES, SPACE, TUNED_ON, now, rebuild, score, study, tables
from nba_predictor.dataset import design
from nba_predictor.player_models import aggregates

SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
FADES = {f"half every {h} seasons": (lambda h: lambda a: .5 ** (a / h))(h) for h in (1.5, 2.5, 4, 8)} | {
    "no fade": lambda a: np.ones(len(a)), "sigmoid at 3 seasons": lambda a: 1 / (1 + np.exp((a - 3) / .5)), "power law": lambda a: 1 / (1 + a)}


def ridge(x, f, seasons, alpha, fade):
    out, y, s = [], f.margin.to_numpy(float), f.season.to_numpy()
    for season in seasons:
        tr, te = s < season, s == season
        w = fade(season - 1 - s[tr])
        z = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
        mu = np.average(z[tr], axis=0, weights=w)
        sd = np.sqrt(np.average((z[tr] - mu) ** 2, axis=0, weights=w)) + 1e-9
        a, my = (z[tr] - mu) / sd, np.average(y[tr], weights=w)
        b = np.linalg.solve((a.T * w) @ a + alpha * np.eye(a.shape[1]), (a.T * w) @ (y[tr] - my))
        out.append(pd.Series((z[te] - mu) / sd @ b + my, index=f.game_id[te]))
    return pd.concat(out)


def build(settings):
    return rebuild(settings, tables())


def main():
    s = study()
    done = sorted((t for t in s.trials if t.value is not None), key=lambda t: t.value)
    first = next(t for t in done if t.number == 0)
    print(len(done), "settings tried; start", round(first.value, 5), "best", round(done[0].value, 5))
    for shape in SHAPES:
        got = [t.value for t in done if t.params["shape"] == shape]
        print(f"  {shape:12s} tried {len(got)}, best {min(got):.5f}" if got else f"  {shape} not tried")
    top = done[:12]
    best = dict(top[0].params)
    middle = {n: float(np.exp(np.mean(np.log([t.params[n] for t in top])))) if log else float(np.mean([t.params[n] for t in top])) for n, (*_, log) in SPACE.items()}
    shape = pd.Series([t.params["shape"] for t in top]).mode()[0]
    middle |= {"shape": shape, "half": float(np.exp(np.mean([np.log(t.params["half"]) for t in top if t.params["shape"] == shape])))}
    print(pd.DataFrame({"start": first.params, "in the code": now(), "best": best, "middle of the best 12": middle}).to_string())
    with get_context("spawn").Pool(3) as pool:
        d = dict(zip(("start", "best", "middle"), pool.map(build, [dict(first.params), best, middle])))
    preds = {}
    for n, v in d.items():
        p = linear(v, SEASONS)
        print(n, "on the seasons tuned on", score(p.margin[v.f.set_index("game_id").season[p.index] <= 2024], v.f)[0].round(5))
        preds[n] = p
    # the linear models
    f, tried = d["middle"].f, []
    xs = design(f, "margin").to_numpy(float), aggregates(d["middle"], False)[0].astype(float)
    parts = {}
    for i, grid in enumerate(((500, 1500, 3000, 6000, 15000), (200, 500, 1000, 2500, 6000))):
        for a, fade in product(grid, FADES):
            parts[i, a, fade] = ridge(xs[i], f, TUNED_ON, a, FADES[fade])
    for (i, a, u), (j, b, v) in product([k for k in parts if k[0] == 0], [k for k in parts if k[0] == 1]):
        if u == v:
            for share in (.3, .45, .6, .75, .9):
                for size in (1, 1.05, 1.1):
                    tried.append((score(size * ((1 - share) * parts[i, a, u] + share * parts[j, b, v]), f)[0], a, b, u, share, size))
    tried.sort()
    print("models: as they are", min(t for t in tried if t[1:4] == (3000, 1000, "half every 4 seasons")), "best", tried[:3])
    _, a, b, fade, share, size = tried[0]
    m = size * ((1 - share) * ridge(xs[0], f, SEASONS, a, FADES[fade]) + share * ridge(xs[1], f, SEASONS, b, FADES[fade]))
    preds["middle, models tuned too"] = pd.DataFrame({"margin": m, "odds": m / 7.4})
    p = linear(d["middle"], SEASONS, None, student_t, .3)
    j = joint(d["middle"], SEASONS).loc[p.index]
    preds["middle, spread and joint scores"] = pd.DataFrame({"margin": .75 * preds["middle"].margin + .25 * j, "odds": .75 * p.odds + .25 * j / 7.4})
    seen = f.set_index("game_id")
    preds = {n: p[seen.season[p.index].to_numpy() >= 2022] for n, p in preds.items()}
    report(preds, seen, "start")


if __name__ == "__main__":
    main()
