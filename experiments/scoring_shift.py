"""Does correcting total points for league-wide scoring shifts help? Run after experiments.better_minutes."""
import numpy as np
import pandas as pd

from experiments.common import load
from nba_predictor.evaluate import scoring_shift
from nba_predictor.fetch import RAW


def main():
    pred = pd.read_parquet(RAW / "predictions_minutes.parquet")["current"]
    f = load().f.set_index("game_id").loc[pred.index].assign(pred=pred.total_pred).sort_values("date", kind="stable")
    err = (f.total - f.pred).to_numpy()
    rng = np.random.default_rng(0)
    for carry in (True, False):  # keep the estimate over the summer, or start each season from zero
        for half_life in (25, 50, 100, 200, 400):
            if carry:
                shift = scoring_shift(f.date, err, half_life)
            else:
                shift = np.concatenate([scoring_shift(f.date[k], err[k], half_life) for k in (f.season.to_numpy() == s for s in f.season.unique())])
            line = f"carry over {carry!s:5s} half-life {half_life:3d}"
            for name, k in (("2022-23 to 2024-25", f.season <= 2024), ("test", f.season >= 2025)):
                k = k.to_numpy()
                v = (np.abs(err - shift) - np.abs(err))[k]
                lo, hi = np.quantile(v[rng.integers(0, len(v), (3000, len(v)))].mean(1), [.025, .975])
                line += f" | {name}: {np.abs(err[k]).mean():.3f} -> {np.abs(err - shift)[k].mean():.3f} ({v.mean():+.3f}, {lo:+.3f} to {hi:+.3f})"
            print(line)


if __name__ == "__main__":
    main()
