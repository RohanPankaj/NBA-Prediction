"""Predict each player's points, rebounds and assists before the game, against simple averages.

Scored on players who took the court, season by season with models trained on earlier seasons only.
Run after experiments.minutes.
"""
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd

from nba_predictor import parse
from nba_predictor.fetch import RAW
from nba_predictor.player_stats import STATS, predict
from nba_predictor.player_stats import table as player_table

warnings.filterwarnings("ignore")
SEASONS = [2022, 2023, 2024, 2025, 2026]
MINUTES = "role + situation + coach"


def table():
    games, _, players = parse.load()
    minutes = pd.read_parquet(RAW / "minutes_predicted.parquet").rename(columns={MINUTES: "model_minutes"})
    return player_table(games, players, minutes, pd.read_parquet(RAW / "features_known.parquet"))


def fit(job):
    s, season = job
    t = pd.read_parquet(RAW / "player_stats.parquet")
    return s, pd.DataFrame({"model": predict(t, s, season), **{f"q{q}": predict(t, s, season, q) for q in (.1, .5, .9)}})


def compare(name, e, ref, day, rng):
    by = pd.DataFrame({"d": e - ref, "n": 1}).groupby(day).sum()
    pick = rng.integers(0, len(by), (1000, len(by)))
    b = by.d.to_numpy()[pick].sum(1) / by.n.to_numpy()[pick].sum(1)
    return f"{name} {(e - ref).mean():+.3f} ({np.quantile(b, .025):+.3f} to {np.quantile(b, .975):+.3f})"


def main():
    t = table()
    t.to_parquet(RAW / "player_stats.parquet")
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(fit, [(s, y) for y in reversed(SEASONS) for s in STATS], chunksize=1)
    rng = np.random.default_rng(0)
    for s, label in STATS.items():
        t = t.join(pd.concat([p for n, p in res if n == s]).add_prefix(f"{s}_"))
    t[t.season.isin(SEASONS)].to_parquet(RAW / "player_stats_predicted.parquet")
    for s, label in STATS.items():
        for split, k in (("2022-23 to 2024-25", t.season.between(2022, 2024)), ("later", t.season >= 2025)):
            r = t[k & (t.expected >= 12)]
            print(f"\n{label}, {split}: {len(r)} rotation player-games, average {r[s].mean():.1f}")
            base = (r[f"{s}_last10"] - r[s]).abs()
            for c, n in (("last5", "average of last 5"), ("last10", "average of last 10"), ("season", "season average"),
                         ("simple", "rate x predicted minutes"), ("model", "model"), ("q0.5", "model, median")):
                miss = r[f"{s}_{c}"] - r[s]
                print(f"  {n:26s} error {miss.abs().mean():.3f}  root mean square {np.sqrt((miss ** 2).mean()):.3f}  bias {miss.mean():+.2f}  {compare('against last 10', miss.abs(), base, r.date, rng)}")
            season = (r[f"{s}_season"] - r[s]).abs()
            print("  ", compare("model against the season average", (r[f"{s}_model"] - r[s]).abs(), season, r.date, rng))
            inside = (r[s] >= r[f"{s}_q0.1"].round()) & (r[s] <= r[f"{s}_q0.9"].round())
            print(f"   80% range holds {inside.mean():.1%} of the time")


if __name__ == "__main__":
    main()
