import numpy as np
import pandas as pd

from nba_predictor.dataset import design
from nba_predictor.fetch import RAW
from nba_predictor.models import Data

VALID, TEST = [2023, 2024], [2025, 2026]


def load(mode="known"):
    f = pd.read_parquet(RAW / f"features_{mode}.parquet")
    return Data(f, design(f, "margin"), design(f, "total"), np.load(RAW / "sequences.npy"), np.load(RAW / f"lineups_{mode}.npy"))
