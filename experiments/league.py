"""League-wide graph network against the player ridge and the daily blend, on the same games."""
import sys
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.common import TEST, VALID
from experiments.compare_players import load_players
from nba_predictor.evaluate import fit_scale, metrics, walk_forward
from nba_predictor.fetch import RAW

SEASONS = [2022, *VALID, *TEST]
KINDS = {"League graph, players only (no game links)": dict(layers=0), "League graph, 1 step": dict(layers=1), "League graph, 3 steps": dict(layers=3)}


def run(job):
    import torch
    from nba_predictor.league_graph import league_graph
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    name, kw, season = job
    d = load_players()
    p = walk_forward(d, league_graph(**kw), [season], 2019)
    return name, p.set_index(d.f.game_id[p.index])


def predict(kinds, seasons):
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(run, [(n, kw, s) for s in reversed(seasons) for n, kw in kinds.items()], chunksize=1)
    return {n: pd.concat([p for m, p in res if m == n]) for n in kinds}


def main():
    out = predict(KINDS, SEASONS)
    pd.concat(out, axis=1).to_parquet(RAW / "predictions_league.parquet")
    f = load_players().f.set_index("game_id")
    out["Player ridge (what it starts from)"] = pd.read_parquet(RAW / "predictions_players.parquet")["Player stats, ridge"]
    daily = pd.read_parquet(RAW / "predictions_minutes.parquet")["current"]
    out["Daily blend"] = daily
    g = f.loc[daily.index]
    fit = (g.season <= 2024).to_numpy()
    for t in (0.25, 0.5):
        out[f"Daily blend + {t:.0%} league graph"] = (1 - t) * daily + t * out["League graph, 3 steps"].loc[daily.index]
    rng = np.random.default_rng(0)
    for split, k in (("2022-23 to 2024-25", fit), ("test", ~fit)):
        boot = rng.integers(0, k.sum(), (3000, k.sum()))
        base = (g.margin - daily.margin_pred).abs()[k].to_numpy()
        for n, p in out.items():
            p = p.loc[g.index]
            s = fit_scale(p.margin_pred[fit].to_numpy(), g.margin[fit].to_numpy())
            r = metrics(g[k], p.margin_pred[k].to_numpy(), p.total_pred[k].to_numpy(), s)
            v = (g.margin - p.margin_pred).abs()[k].to_numpy() - base
            lo, hi = np.quantile(v[boot].mean(1), [.025, .975])
            print(f"{split:19s} {n:44s} winners {r['accuracy']:.4f} log loss {r['log_loss']:.4f} margin {r['margin_mae']:.3f} (vs daily {v.mean():+.3f}, {lo:+.3f} to {hi:+.3f}) total {r['total_mae']:.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # settings are chosen on the two seasons before the comparison starts
        f = load_players().f.set_index("game_id")
        for n, p in predict({str(kw): kw for kw in eval(sys.argv[1])}, [2021, 2022]).items():
            g = f.loc[p.index]
            print(n, {k: round(float(v), 4) for k, v in metrics(g, p.margin_pred.to_numpy(), p.total_pred.to_numpy()).items()})
    else:
        main()
