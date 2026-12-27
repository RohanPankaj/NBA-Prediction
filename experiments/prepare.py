"""Build and cache the feature tables used by the experiments."""
import sys
from multiprocessing import Pool

import numpy as np

from nba_predictor import features, parse
from nba_predictor.dataset import sequences
from nba_predictor.fetch import RAW


def build(mode):
    games, teams, players = parse.load()
    f, lineups = features.build(games, teams, players, availability=mode)
    f.to_parquet(RAW / f"features_{mode}.parquet")
    np.save(RAW / f"lineups_{mode}.npy", lineups)
    if mode == "known":
        teams.to_parquet(RAW / "teams.parquet")
        np.save(RAW / "sequences.npy", sequences(f, teams))
    return mode, f.shape


if __name__ == "__main__":
    with Pool(2) as pool:
        print(pool.map(build, sys.argv[1:] or ["known", "last"]))
