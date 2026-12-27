"""Can we predict who plays, and for how long, better than from recent minutes alone?

Three LightGBM models of each available player's minutes, walk-forward by season:
recent minutes and role; plus the game situation; plus the coach's habits.
"""
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from nba_predictor import parse
from nba_predictor.fetch import RAW
from nba_predictor.minutes import COACH, ROLE, SITUATION, predict, table

warnings.filterwarnings("ignore")
SEASONS = [2022, 2023, 2024, 2025, 2026]  # scored; 2020 and 2021 are predicted too, to train the game models


SETS = {"role": ROLE, "role + situation": ROLE + SITUATION, "role + situation + coach": ROLE + SITUATION + COACH, "role + coach": ROLE + COACH}


def fit(job):
    name, season = job
    a = pd.read_parquet(RAW / "minutes.parquet")
    return name, predict(a, SETS[name], [season])[a.season == season]


def as_lookup(column="role + situation + coach"):
    a = pd.read_parquet(RAW / "minutes_predicted.parquet")
    return {k: dict(zip(g.player_id, g[column])) for k, g in a.groupby(["game_id", "team"])}


def main():
    a, _ = table(*parse.load())
    keep = ["game_id", "team", "player_id", "date", "season", "actual", *dict.fromkeys(ROLE + SITUATION + COACH)]
    a[keep].reset_index(drop=True).to_parquet(RAW / "minutes.parquet")
    a = pd.read_parquet(RAW / "minutes.parquet")
    with Pool(4) as pool:
        res = pool.map(fit, [(n, s) for s in range(2026, 2019, -1) for n in SETS], chunksize=1)
    for n in SETS:
        a[n] = pd.concat([p for m, p in res if m == n])
    a[a.season >= 2020].to_parquet(RAW / "minutes_predicted.parquet")
    a = a[a.season.isin(SEASONS)]
    for split, k in (("2022-23 to 2024-25", a.season <= 2024), ("test seasons", a.season >= 2025)):
        print(split, "player-games", k.sum())
        for n in ["expected", *SETS]:
            e = (a[n] - a.actual).abs()[k]
            regular = a.expected[k] >= 12
            print(f"  {n:26s} error {e.mean():.3f} min, rotation players {e[regular].mean():.3f}")
    base, full = (a["role + situation"] - a.actual).abs(), (a["role + situation + coach"] - a.actual).abs()
    by = (base - full).groupby(a.date).mean()
    b = by.to_numpy()[np.random.default_rng(0).integers(0, len(by), (3000, len(by)))].mean(1)
    print("coach features cut the error by", (base - full).mean().round(4), np.quantile(b, [.025, .975]).round(4))


if __name__ == "__main__":
    main()
