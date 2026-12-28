"""Two ideas for reading past games and tonight's lineup.

1. Three-point luck: before any rating learns from a game, take back a share of the points a team scored by making more
   threes than its own usual rate, or give back those it missed out on.
2. Settled lineup: how much tonight's expected players have played together lately, as the share of the team's last 10
   games each of them played 8 minutes or more in, weighted by expected minutes.
"""
from collections import defaultdict, deque
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.combined import report
from experiments.fatigue import margins
from experiments.tune import TUNED_ON, tables
from nba_predictor import features, players
from nba_predictor.player_models import PlayerData

SEASONS = [*TUNED_ON, 2025, 2026]
SHARES = (0, .15, .25, .4, .6)


class LuckReplay(players.PlayerReplay):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.lately = defaultdict(lambda: deque(maxlen=10))  # team -> who played 8 minutes, by game
        self.settled, self.side_now = {}, None

    def lineup(self, code, date, listing):
        self.side_now = code
        return super().lineup(code, date, listing)

    def on_lineup(self, expected, date):
        super().on_lineup(expected, date)
        past = self.lately[self.side_now]
        if past:
            m = np.array([v for _, v in expected])
            self.settled[self.game_id, self.side_now] = float(m @ [np.mean([q in g for g in past]) for q, _ in expected] / m.sum())

    def update(self, g, ts, listing, row):
        super().update(g, ts, listing, row)
        for t in (g["home"], g["away"]):
            if listing:
                self.lately[t].append({p["player_id"] for p in listing[t] if p["min"] >= 8})


def build(share):
    features.THREE_LUCK = share
    f, _ = features.build(*tables(), replay=LuckReplay)
    r = features.build.replay
    d = PlayerData(f, np.stack(r.nodes), np.stack(r.edges))
    settled = pd.DataFrame({s[0] + "_settled": [r.settled.get(k, np.nan) for k in zip(f.game_id, f[s])] for s in ("home", "away")})
    return share, margins(d, SEASONS), margins(PlayerData(pd.concat([f, settled], axis=1), d.nodes, d.edges), SEASONS), f[["game_id", "season", "margin"]]


def main():
    with get_context("spawn").Pool(4) as pool:
        got = pool.map(build, SHARES, chunksize=1)
    preds, f = {}, got[0][3].set_index("game_id")
    for share, plain, settled, _ in got:
        preds[f"three-point luck, {share:.0%} taken back" if share else "as now"] = plain
        if share in (0, .25):
            preds["settled lineup" + (" and 25% of luck" if share else "")] = settled
    seen = f.season
    report({n: pd.DataFrame({"margin": p, "odds": p / 7.5})[(seen[p.index] >= 2021).to_numpy()] for n, p in preds.items()}, f, "as now")


if __name__ == "__main__":
    main()
