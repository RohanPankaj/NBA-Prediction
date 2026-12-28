"""Two small changes to how the model learns from the past.

1. Credit tired teams: a past margin is moved by what a back-to-back usually costs before any rating learns from it.
2. Let the weights of rebounding and turnovers follow recent seasons more closely than the other inputs do.
Choices are made on 2021-22 to 2024-25. Run after experiments.tune.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.combined import report
from experiments.extra_factors import fit
from experiments.tune import TUNED_ON, score, tables
from nba_predictor import features, players
from nba_predictor.dataset import design
from nba_predictor.player_models import PlayerData, aggregates, season_weights

SEASONS = [*TUNED_ON, 2025, 2026]
COST = features.BACK_TO_BACK


def build(size):
    features.BACK_TO_BACK = tuple(size * v for v in COST)
    f, _, nodes, edges = players.build_players(*tables(), starters="actual")
    return size, PlayerData(f, nodes, edges)


def margins(d, seasons, half=None, columns=("oreb", "tov")):
    """The daily blend's two linear models; with ``half``, a copy of some inputs that fades by that many seasons."""
    f, out = d.f, []
    team = design(f, "margin")
    mine = np.array([c.split("_")[0] in columns for c in team])
    where = {"oreb": 5, "tov": 10}  # places in the player totals: RATES order
    for s in seasons:
        tr, te, total = (f.season < s).to_numpy(), (f.season == s).to_numpy(), 0
        for i, (x, alpha, w) in enumerate(((team.to_numpy(float), 3000, .453), (aggregates(d, False)[0].astype(float), 1000, .638))):
            x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
            if half:
                pick = x[:, mine] if i == 0 else x[:, [where[c] for c in columns]]
                fade = .5 ** (np.maximum(s - 1 - f.season.to_numpy(), 0) / half)
                x = np.hstack([x, (pick - pick[tr].mean(0)) * fade[:, None]])
            total = total + w * fit(x[tr], f.margin[tr], season_weights(f, tr), alpha).predict(x[te])
        out.append(pd.Series(total, index=f.game_id[te]))
    return pd.concat(out)


def main():
    from nba_predictor.players import RATES
    assert (RATES[5], RATES[10]) == ("oreb", "tov")
    with get_context("spawn").Pool(4) as pool:
        d = dict(pool.map(build, (0, .5, 1, 1.5), chunksize=1))
    f = d[0].f
    seen, preds = f.set_index("game_id").season, {}
    tuned = lambda p: score(p[(seen[p.index] <= 2024).to_numpy()], f)[0].round(5)
    for size, v in d.items():
        preds[f"credit x{size}" if size else "no credit"] = margins(v, SEASONS)
    for half in (.5, 1, 2):
        preds[f"rebounds and turnovers, half-life {half}"] = margins(d[0], SEASONS, half)
        preds[f"rebounds only, half-life {half}"] = margins(d[0], SEASONS, half, ("oreb",))
    preds["both, credit x1, half-life 1"] = margins(d[1], SEASONS, 1)
    print("score on the seasons used to choose (lower is better):", {n: float(tuned(p)) for n, p in preds.items()})
    frames = {n: pd.DataFrame({"margin": p, "odds": p / 7.5})[(seen[p.index] >= 2022).to_numpy()] for n, p in preds.items()}
    report(frames, f.set_index("game_id"), "no credit")


if __name__ == "__main__":
    main()
