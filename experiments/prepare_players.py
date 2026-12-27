"""Build and cache the player graphs. Run after experiments.prepare."""
import sys

import numpy as np

from nba_predictor import parse
from nba_predictor.fetch import RAW
from nba_predictor.players import build_players

for mode in sys.argv[1:] or ["known"]:
    f, _, nodes, edges = build_players(*parse.load(), availability=mode)
    keep = (f.season >= 2019).to_numpy()
    f[keep].to_parquet(RAW / f"player_games_{mode}.parquet")
    np.savez(RAW / f"player_graph_{mode}.npz", nodes=nodes[keep], edges=edges[keep])
    print(mode, nodes[keep].shape, edges[keep].shape)
