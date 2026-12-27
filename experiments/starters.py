"""What do the announced starting lineups add once the inactive list is known?

Rebuilds the lineups with the predictor's rule for starters, and with a minutes model given the actual starters.
Run after experiments.better_minutes.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.compare_players import load_players
from experiments.extra_factors import blend_like_daily
from nba_predictor.minutes import COACH, ROLE, SITUATION
from nba_predictor import parse
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW
from nba_predictor.player_models import PlayerData
from nba_predictor.players import build_players

BASE = ROLE + SITUATION + COACH
STARTERS = ["starting", "surprise", "minutes_of_usual_starters_benched"]
RULE = "starters, simple rule"
SEASONS = [2022, 2023, 2024, 2025, 2026]


def table():
    a = pd.read_parquet(RAW / "minutes.parquet")
    p = parse.load()[2][["game_id", "team", "player_id", "starter"]]
    a = a.merge(p, on=["game_id", "team", "player_id"], how="left")
    a["starting"] = a.starter.astype(float)
    a["surprise"] = a.starting - a.starts
    benched = (a.starts.fillna(0) * a.expected * (1 - a.starting))
    a["minutes_of_usual_starters_benched"] = benched.groupby([a.game_id, a.team]).transform("sum") - benched
    return a


def fit(job):
    from lightgbm import LGBMRegressor
    label, season = job
    a, cols = table(), BASE + (STARTERS if label == "with starters" else [])
    tr, te = a.season < season, a.season == season
    m = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.7, subsample_freq=1,
                      colsample_bytree=0.5, reg_lambda=10, n_jobs=1, verbose=-1)
    m.fit(a.loc[tr, cols], a.actual[tr])
    return label, pd.Series(m.predict(a.loc[te, cols]).clip(0), index=a.index[te])


def fit_rule(a):
    """The weights of features.STARTER_RULE, from seasons before 2022-23."""
    k = (a.season < 2022).to_numpy()
    usual, new = a.starts.fillna(0), a.starting - a.starts.fillna(0)
    x = np.column_stack([np.ones(len(a)), a.expected, a.starting, usual, new, new * a.expected, a.minutes_of_usual_starters_benched])
    print("weights of the rule for starters:", np.linalg.lstsq(x[k], a.actual[k], rcond=None)[0].round(4))


def rebuilt(job):
    label, minutes = job
    games, teams, players = parse.load()
    games = games[games.season >= 2019].reset_index(drop=True)
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    f, _, nodes, edges = build_players(games, teams, players, minutes=minutes, starters="actual" if label == RULE else None)
    d = PlayerData(f, nodes, edges)
    return label, blend_like_daily(load_players() if label == RULE else d, d, SEASONS)


def main():
    a, labels = table(), ["without starters", "with starters"]
    fit_rule(a)
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(fit, [(n, s) for s in range(2026, 2019, -1) for n in labels], chunksize=1)
        for n in labels:
            a[n] = pd.concat([p for m, p in res if m == n])
            a[n] = (a[n] * 240 / a.groupby(["game_id", "team"])[n].transform("sum")).clip(upper=42)
        later = a[a.season >= 2020]
        jobs = [("current", None), (RULE, None)] + [(n, {k: dict(zip(g.player_id, g[n])) for k, g in later.groupby(["game_id", "team"])}) for n in labels]
        preds = dict(pool.map(rebuilt, jobs, chunksize=1))
    changed = (a.surprise.abs() > 0.7).groupby(a.game_id).sum()
    rng = np.random.default_rng(0)
    f = load_players().f.set_index("game_id")
    base = preds["current"]
    for split, seasons in (("2022-23 to 2024-25", [2022, 2023, 2024]), ("later", [2025, 2026])):
        k = a.season.isin(seasons)
        print(split, "minutes error", {n: round(float((a[n] - a.actual).abs()[k].mean()), 3) for n in ("expected", *labels)})
        for group in ("all games", "a surprise starter"):
            ids = base.index[f.season[base.index].isin(seasons).to_numpy() & ((changed.reindex(base.index).fillna(0) > 0).to_numpy() | (group == "all games"))]
            win, ref = f.margin[ids] > 0, None
            for n in ("current", RULE, "without starters", "with starters"):
                p, early = preds[n], f.season[base.index].to_numpy() <= 2024
                q = expit(p[ids] / fit_scale(p[early].to_numpy(), f.margin[p.index[early]].to_numpy())).clip(.001, .999)
                loss = -np.log(np.where(win, q, 1 - q))
                ref = loss if ref is None else ref
                v = loss - ref
                lo, hi = np.quantile(v[rng.integers(0, len(v), (3000, len(v)))].mean(1), [.025, .975])
                print(f"   {group:18s} {len(ids)} {n:22s} winners {((p[ids] > 0) == win).mean():.4f} log loss {loss.mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {(f.margin[ids] - p[ids]).abs().mean():.3f}")


if __name__ == "__main__":
    main()
