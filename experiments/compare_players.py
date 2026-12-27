"""Player-only and graph models against the team-feature blend, on the same games.

Also writes the weights that daily predictions use to nba_predictor/blend.json.

Run after experiments.prepare_players and experiments.compare_models.
"""
import json
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.common import TEST, VALID, load
from experiments.compare_models import SEASONS, blend
from nba_predictor.evaluate import fit_scale, score, walk_forward
from nba_predictor.fetch import RAW
from nba_predictor.parse import ROOT
from nba_predictor.player_models import PLAYER_MODELS, PlayerData

TEAM = ["Ridge regression", "LightGBM", "XGBoost"]
DAILY = [*TEAM, "Player stats, ridge"]


def save_weights(both, f, k):
    """Weights, probability scale and mean total for the daily blend, and the scale of the player model alone."""
    pred, w = blend(load(), both, DAILY, [2022, *VALID])
    solo = both[DAILY[-1]].margin_pred[k].to_numpy()
    out = {t: {n: float(x) for n, x in w[t].items() if x} for t in w} | {
        "scale": round(float(fit_scale(pred.margin_pred[k].to_numpy(), f.margin[k].to_numpy())), 3),
        "player_scale": round(float(fit_scale(solo, f.margin[k].to_numpy())), 3),
        "total_mean": round(float(np.mean(np.column_stack([both[n].total_pred for n in DAILY])[k])), 2),
    }
    (ROOT / "nba_predictor" / "blend.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


def load_players(mode="known"):
    z = np.load(RAW / f"player_graph_{mode}.npz")
    f = pd.read_parquet(RAW / f"player_games_{mode}.parquet").reset_index(drop=True)
    return PlayerData(f, z["nodes"], z["edges"])


def run(job):
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    name, season = job
    d = load_players()
    p = walk_forward(d, PLAYER_MODELS[name], [season], 2019)
    return name, p.set_index(d.f.game_id[p.index])


def main():
    jobs = [(n, s) for n in reversed(PLAYER_MODELS) for s in reversed(SEASONS)]
    preds = {}
    with get_context("spawn").Pool(4) as pool:
        for name, p in pool.imap_unordered(run, jobs, chunksize=1):
            preds.setdefault(name, []).append(p)
    pd.concat({n: pd.concat(p).sort_index() for n, p in preds.items()}, axis=1).to_parquet(RAW / "predictions_players.parquet")


def report():
    d = load()
    team = pd.read_parquet(RAW / "predictions_known.parquet")
    mine = pd.read_parquet(RAW / "predictions_players.parquet")
    f = d.f.loc[team.index]
    mine = mine.loc[f.game_id].set_index(team.index)
    both = pd.concat([team, mine], axis=1)
    fit = [2022, *VALID]
    k = f.season.isin(fit).to_numpy()
    graph = "Player graph with pair history"
    frames = {n: mine[n] for n in PLAYER_MODELS}
    for label, names in {
        "Team blend": TEAM,
        "Team blend + player ridge": [*TEAM, "Player stats, ridge"],
        "Team blend + player graph": [*TEAM, graph],
        "Trees + player graph": [*TEAM[1:], graph],
    }.items():
        frames[label], w = blend(d, both, names, fit)
        print(label, w)
    save_weights(both, f, k)
    rows = []
    for name, p in frames.items():
        s = fit_scale(p.margin_pred[k].to_numpy(), f.margin[k].to_numpy())
        for split, seasons in (("validation", fit), ("test", TEST)):
            rows.append({"split": split, "model": name, "scale": s, **score(d, p, seasons, s)})
    out = pd.DataFrame(rows).sort_values(["split", "log_loss"])
    out.to_csv("results/players.csv", index=False, float_format="%.4f")
    print(out.round(4).to_string(index=False))
    rng = np.random.default_rng(0)
    for split, seasons in (("all five seasons", SEASONS), ("test", TEST)):
        t = f.season.isin(seasons).to_numpy()
        boot = rng.integers(0, t.sum(), (3000, t.sum()))
        for a, b in (("Player attention, no pair history", graph), ("Player stats, ridge", graph), ("Team blend", graph),
                     ("Team blend", "Team blend + player graph"), ("Team blend", "Team blend + player ridge")):
            for target in ("margin", "total"):
                e = ((f[target] - frames[a][f"{target}_pred"]).abs() - (f[target] - frames[b][f"{target}_pred"]).abs()).to_numpy()[t]
                lo, hi = np.quantile(e[boot].mean(1), [0.025, 0.975])
                print(f"{split}: {target} error, '{a}' minus '{b}': {e.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
    return frames


if __name__ == "__main__":
    main()
    report()
