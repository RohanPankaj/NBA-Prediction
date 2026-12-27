"""Train every architecture walk-forward and score it on validation and test seasons.

Run with OMP_NUM_THREADS=1; one process per model and season.
"""
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from experiments.common import TEST, VALID, load
from nba_predictor import original, parse
from nba_predictor.evaluate import fit_scale, metrics, score, walk_forward
from nba_predictor.fetch import RAW
from nba_predictor.models import MODELS

SEASONS = [2022, *VALID, *TEST]
MODE = sys.argv[1] if len(sys.argv) > 1 else "known"
_cache = {}


def run(job):
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    name, season, mode = job
    if mode not in _cache:
        _cache[mode] = load(mode)
    return name, walk_forward(_cache[mode], MODELS[name], [season])


def main():
    slow_first = sorted(MODELS, key=lambda n: ("Transformer" in n, "attention" in n, "LSTM" in n, "Extra" in n), reverse=True)
    jobs = [(n, s, MODE) for n in slow_first for s in SEASONS]
    preds = {}
    with get_context("spawn").Pool(4) as pool:
        for name, p in pool.imap_unordered(run, jobs, chunksize=1):
            preds.setdefault(name, []).append(p)
    preds = {n: pd.concat(p).sort_index() for n, p in preds.items()}
    if MODE == "known":
        games, teams, _ = parse.load()
        o = pd.concat([original.predict(games, teams, s) for s in SEASONS])
        o.index = games.game_id[o.index]
        ids = load().f.game_id
        preds = {"Original 2021 model": o.loc[ids[preds["LightGBM"].index]].set_index(preds["LightGBM"].index), **preds}
    pd.concat(preds, axis=1).to_parquet(RAW / f"predictions_{MODE}.parquet")


def blend(d, preds, names, fit_seasons):
    """Non-negative weights for margin and total, learned on the given seasons."""
    f = d.f.loc[preds.index]
    k = f.season.isin(fit_seasons).to_numpy()
    out, weights = {}, {}
    for t in ("margin", "total"):
        x = np.column_stack([preds[n][f"{t}_pred"] for n in names])
        mu = x[k].mean() if t == "total" else 0.0
        w, _ = nnls(x[k] - mu, f[t][k] - mu)
        w = w / w.sum() if t == "total" else w
        out[f"{t}_pred"], weights[t] = (x - mu) @ w + mu, dict(zip(names, w.round(3)))
    return pd.DataFrame(out, index=preds.index), weights


def report():
    d, preds = load(MODE), pd.read_parquet(RAW / f"predictions_{MODE}.parquet")
    f = d.f.loc[preds.index]
    learned = [n for n in MODELS if n not in ("Always pick the home team", "Team ratings only")]
    frames = {n: preds[n] for n in preds.columns.levels[0]}
    frames["Average of all learned models"] = sum(preds[n] for n in learned) / len(learned)
    frames["Weighted blend"], w = blend(d, preds, learned, [2022, *VALID])
    print(w)
    rows = []
    for name, p in frames.items():
        k = f.season.isin([2022, *VALID])
        scale = fit_scale(p.margin_pred[k].to_numpy(), f.margin[k].to_numpy())
        for split, seasons in (("validation", VALID), ("test", TEST)):
            rows.append({"split": split, "model": name, "scale": scale, **score(d, p, seasons, scale)})
    out = pd.DataFrame(rows).sort_values(["split", "log_loss"])
    out.to_csv(f"results/models_{MODE}.csv", index=False, float_format="%.4f")
    print(out.round(4).to_string(index=False))
    return frames


if __name__ == "__main__":
    main()
    report()
