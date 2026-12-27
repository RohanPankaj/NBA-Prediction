"""Do better minutes, or knowing the coach, improve game predictions?

Rebuilds every lineup feature with the minutes model and tests coach features. Run after experiments.minutes.
"""
import warnings
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.common import TEST, VALID, load
from experiments.compare_players import load_players
from experiments.minutes import as_lookup
from nba_predictor import parse
from nba_predictor.coaches import attach
from nba_predictor.evaluate import fit_scale, metrics, walk_forward
from nba_predictor.fetch import RAW
from nba_predictor.models import MODELS
from nba_predictor.player_models import PLAYER_MODELS
from nba_predictor.players import build_players

warnings.filterwarnings("ignore")
SEASONS = [2022, *VALID, *TEST]
PARTS = {"Ridge regression": (0.446, 0.467), "LightGBM": (0.060, 0.237), "Player stats, ridge": (0.599, 0.296)}
TOTAL = 226.88


def rebuild():
    f, lineups, nodes, edges = build_players(*parse.load(), minutes=as_lookup())
    f.to_parquet(RAW / "features_minutes.parquet")
    np.save(RAW / "lineups_minutes.npy", lineups)
    k = (f.season >= 2019).to_numpy()
    f[k].to_parquet(RAW / "player_games_minutes.parquet")
    np.savez(RAW / "player_graph_minutes.npz", nodes=nodes[k], edges=edges[k])


def coach_features(f):
    """Each coach's record beyond what the players' ratings predicted, before each game."""
    side = pd.concat([pd.DataFrame({"i": f.index, "date": f.date, "team": f[t], "sign": s,
                                    "beat": s * (f.margin - (f.h_lu_reg - f.a_lu_reg) - 2.3 * f.home_court)}) for t, s in (("home", 1), ("away", -1))])
    side = side[side.date >= "2019-07-01"].sort_values(["date", "i"], ignore_index=True)
    side["coach"] = attach(side[["team", "date"]])
    g = side.groupby("coach").beat
    n = g.transform(lambda s: s.shift().notna().ewm(halflife=60, adjust=True).mean() * np.minimum(np.arange(len(s)), 87))
    side["coach_edge"] = g.transform(lambda s: s.shift().ewm(halflife=60).mean()).fillna(0) * n / (n + 40)
    side["coach_games"] = np.log1p(side.groupby(["coach", "team"]).cumcount())
    side["new_coach"] = (side.groupby(["coach", "team"]).cumcount() < 15).astype(float)
    cols = ["coach_edge", "coach_games", "new_coach"]
    h, a = (side[side.sign == s].set_index("i")[cols] for s in (1, -1))
    return (h - a).reindex(f.index).fillna(0.0), (h + a).reindex(f.index).fillna(0.0)


def run(job):
    label, name, season = job
    mode = "minutes" if "minutes" in label else "known"
    if name in PLAYER_MODELS:
        d = load_players(mode)
        p = walk_forward(d, PLAYER_MODELS[name], [season], 2019)
        return label, name, p.set_index(d.f.game_id[p.index])
    d = load(mode)
    if "coach" in label:
        cm, ct = coach_features(d.f)
        d = replace(d, xm=d.xm.join(cm), xt=d.xt.join(ct))
    p = walk_forward(d, MODELS[name], [season])
    return label, name, p.set_index(d.f.game_id[p.index])


def main():
    rebuild()
    labels = ["current", "better minutes", "coach", "better minutes + coach"]
    jobs = [(l, n, s) for n in ("LightGBM", "Ridge regression", "Player stats, ridge") for l in labels for s in SEASONS if not (n.startswith("Player") and "coach" in l)]
    with Pool(4) as pool:
        res = pool.map(run, jobs, chunksize=1)
    f = load().f.set_index("game_id")
    out = {}
    for l in labels:
        m = t = 0
        for n, (wm, wt) in PARTS.items():
            src = l.replace(" + coach", "").replace("coach", "current") if n.startswith("Player") else l
            p = pd.concat([q for a, b, q in res if a == src and b == n])
            m, t = m + wm * p.margin_pred, t + wt * (p.total_pred - TOTAL)
            if l == src:
                g = f.loc[p.index]
                print(f"{l:24s} {n:22s} margin {(g.margin - p.margin_pred).abs().mean():.3f} total {(g.total - p.total_pred).abs().mean():.3f}")
        out[l] = pd.DataFrame({"margin_pred": m, "total_pred": t + TOTAL})
    g = f.loc[out["current"].index]
    fit = g.season.isin([2022, *VALID])
    rng = np.random.default_rng(0)
    for split, k in (("2022-23 to 2024-25", fit), ("test", ~fit)):
        boot = rng.integers(0, k.sum(), (3000, k.sum()))
        base = None
        for l in labels:
            p = out[l]
            s = fit_scale(p.margin_pred[fit].to_numpy(), g.margin[fit].to_numpy())
            r = metrics(g[k], p.margin_pred[k].to_numpy(), p.total_pred[k].to_numpy(), s)
            e = (g.margin - p.margin_pred).abs()[k].to_numpy()
            base = e if base is None else base
            lo, hi = np.quantile((e - base)[boot].mean(1), [.025, .975])
            print(f"{split:20s} {l:24s} winners {r['accuracy']:.4f} log loss {r['log_loss']:.4f} margin {r['margin_mae']:.3f} ({(e - base).mean():+.3f}, {lo:+.3f} to {hi:+.3f}) total {r['total_mae']:.3f}")
    pd.concat(out, axis=1).to_parquet(RAW / "predictions_minutes.parquet")


if __name__ == "__main__":
    main()
