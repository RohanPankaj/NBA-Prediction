"""What late lineup news is worth to the team-feature blend.

"morning": the predicted season's features assume last game's absences repeat.
"tip-off": they use the official inactive list. Training always uses the true lists.
"""
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.common import TEST, VALID, load
from experiments.compare_models import blend
from nba_predictor.evaluate import fit_scale, score, walk_forward
from nba_predictor.models import MODELS, Data
from nba_predictor.fetch import RAW

NAMES = ["Ridge regression", "LightGBM", "XGBoost", "LSTM on recent games"]


def run(job):
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    name, season = job
    known, last = load(), load("last")
    new = (known.f.season == season).to_numpy()
    f, xm, xt = (pd.concat([a[~new], b[new]]).loc[a.index] for a, b in ((known.f, last.f), (known.xm, last.xm), (known.xt, last.xt)))
    d = Data(f, xm, xt, known.seq, np.where(new[:, None, None, None], last.lineup, known.lineup))
    return name, walk_forward(d, MODELS[name], [season])


def morning_players(season):
    """Player ridge for one season when last game's absences are assumed to repeat."""
    from experiments.compare_players import load_players
    from nba_predictor.player_models import PLAYER_MODELS, PlayerData
    known, last = load_players(), load_players("last")
    new = (known.f.season == season).to_numpy()
    f = pd.concat([known.f[~new], last.f[new]]).loc[known.f.index]
    d = PlayerData(f, np.where(new[:, None, None, None], last.nodes, known.nodes), known.edges)
    p = walk_forward(d, PLAYER_MODELS["Player stats, ridge"], [season], 2019)
    return p.set_index(f.game_id[p.index])


def main():
    d, tip = load(), pd.read_parquet(RAW / "predictions_known.parquet")
    f = d.f.loc[tip.index]
    fit = [2022, *VALID]
    options = {"ridge": NAMES[:1], "ridge+trees": NAMES[:3], "ridge+trees+lstm": NAMES}
    for label, names in options.items():
        p, w = blend(d, tip, names, fit)
        s = fit_scale(p.margin_pred[f.season.isin(fit)].to_numpy(), f.margin[f.season.isin(fit)].to_numpy())
        for split, seasons in (("validation", VALID), ("test", TEST), ("2025-26", [2025]), ("2026-27", [2026])):
            print(label, split, {k: round(float(v), 4) for k, v in score(d, p, seasons, s).items()})
    chosen = NAMES[:3]
    p, w = blend(d, tip, chosen, fit)
    s = fit_scale(p.margin_pred[f.season.isin(fit)].to_numpy(), f.margin[f.season.isin(fit)].to_numpy())
    mean = float(np.mean(np.column_stack([tip[n].total_pred for n in chosen])[f.season.isin(fit).to_numpy()]))
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(run, [(n, y) for n in chosen for y in TEST], chunksize=1)
    am = {n: pd.concat([p for m, p in res if m == n]) for n in chosen}
    q = pd.DataFrame({
        "margin_pred": sum(w["margin"][n] * am[n].margin_pred for n in chosen),
        "total_pred": mean + sum(w["total"][n] * (am[n].total_pred - mean) for n in chosen),
    })
    for label, x in (("morning", q), ("tip-off", p)):
        print(label, {k: round(float(v), 4) for k, v in score(d, x, TEST, s).items()})
    # paired bootstrap on the test seasons
    t = f.season.isin(TEST)
    rng = np.random.default_rng(0)
    orig = tip["Original 2021 model"]
    for label, a, b in (("ridge minus blend, margin error", tip["Ridge regression"], p), ("original minus blend, margin error", orig, p), ("morning minus tip-off, margin error", q, p)):
        e = ((f.margin[t] - a.margin_pred[t[t].index]).abs() - (f.margin[t] - b.margin_pred[t[t].index]).abs()).to_numpy()
        bs = e[rng.integers(0, len(e), (4000, len(e)))].mean(1)
        print(label, e.mean().round(3), np.quantile(bs, [0.025, 0.975]).round(3))
    prob = 1 / (1 + np.exp(-p.margin_pred[t] / s))
    fav = np.maximum(prob, 1 - prob)
    hit = (prob > 0.5) == (f.margin[t] > 0)
    print(pd.DataFrame({"said": fav, "hit": hit}).groupby(pd.cut(fav, [0.5, 0.6, 0.7, 0.8, 0.9, 1])).agg(["mean", "size"]).round(3))


if __name__ == "__main__":
    main()
