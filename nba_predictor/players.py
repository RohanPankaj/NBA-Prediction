"""Player-level inputs: every expected player as a node, every pair of teammates as an edge.

Nothing here is a team statistic. Nodes carry a player's own pregame rates, edges
carry what two teammates have done in games they both played.
"""
from collections import defaultdict

import numpy as np

from .features import REG_PRIOR, REPL_BOX, SHRINK_MIN, Replay, build

K = 10  # players per team
RATES = ["pts", "fga", "fg3a", "fg3m", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf"]
NODE = ["minutes", *RATES, "true_shooting", "usage", "box", "plus_minus", "margin_rating", "total_rating",
        "start_share", "days_out", "experience", "present"]
EDGE = ["games_together", "shared_minutes", "synergy"]
CONTEXT = ["home_court", "playoffs", "no_fans", "h_b2b", "a_b2b", "h_rest", "a_rest", "h_g7", "a_g7", "h_travel", "a_travel"]
RATE_MINUTES = 100  # minutes of evidence at which a player's own rate counts as much as the league's
RATE_DECAY = 0.993  # per game, of the evidence on a player's own rates
RATE_CARRY = 0.64  # share kept from one season to the next
SYNERGY_WEIGHT = 8.0  # games of shared time at which a pair's record counts half


class PlayerReplay(Replay):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.rates = {}  # player_id -> decayed [minutes, *RATES, starts, games]
        self.league = np.array([36.0, 15, 12, 4.5, 1.6, 3, 1.4, 4.5, 3.4, 1.0, 0.7, 1.8, 2.8])
        self.pairs = defaultdict(lambda: [0.0, 0.0, 0.0])  # games, shared time, residual margin x shared time
        self.pending = []
        self.nodes, self.edges = [], []

    def on_lineup(self, expected, date):
        node, edge = np.zeros((K, len(NODE)), np.float32), np.zeros((K, K, len(EDGE)), np.float32)
        top = expected[:K]
        prior = self.league[1:] / self.league[0]
        for i, (pid, m) in enumerate(top):
            r, p = self.rates.get(pid), self.players.get(pid)
            r = np.zeros(15) if r is None else r
            per36 = 36 * (r[1:13] + RATE_MINUTES * prior) / (r[0] + RATE_MINUTES)
            ts = per36[0] / (2 * (per36[1] + 0.44 * per36[4]))
            w = p.poss / (p.poss + SHRINK_MIN) if p else 0.0
            reg = self.reg.value(pid) or (REPL_BOX * REG_PRIOR, 0.0)
            node[i] = [m, *per36, ts, p.usage if p else 0.15, w * p.box + (1 - w) * REPL_BOX if p else REPL_BOX,
                       w * p.pm - (1 - w) if p else -1.0, *reg, r[13] / max(r[14], 1),
                       min((date - p.last).days, 60) / 30 if p and p.last else 2.0, np.log1p(p.games if p else 0), 1.0]
            for j, (other, _) in enumerate(top[:i]):
                n, t, s = self.pairs.get((min(pid, other), max(pid, other)), (0.0, 0.0, 0.0))
                edge[i, j] = edge[j, i] = np.log1p(n), np.log1p(t), s / (t + SYNERGY_WEIGHT)
        self.pending.append((node, edge))

    def add(self, g, listing):
        self.pending = []
        row = super().add(g, listing)
        sides = self.pending if len(self.pending) == 2 else [(np.zeros((K, len(NODE)), np.float32), np.zeros((K, K, len(EDGE)), np.float32))] * 2
        self.nodes.append(np.stack([s[0] for s in sides]))
        self.edges.append(np.stack([s[1] for s in sides]))
        return row

    def update_players(self, g, listing, margin, row):
        played = {c: [(p["player_id"], p["min"] / 48) for p in listing[c] if p["min"] >= 1] for c in (g["home"], g["away"])}
        # how much better the game went than the individual ratings of everyone who played predicted
        expected = row["home_court"] * self.hca
        for code, sign in ((g["home"], 1), (g["away"], -1)):
            expected += sign * sum(s * (self.reg.value(pid) or (REPL_BOX * REG_PRIOR,))[0] for pid, s in played[code])
        surprise = float(np.clip(margin - expected, -30, 30))
        for code, sign in ((g["home"], 1), (g["away"], -1)):
            line = played[code]
            for i, (a, sa) in enumerate(line):
                for b, sb in line[:i]:
                    t = sa * sb
                    e = self.pairs[min(a, b), max(a, b)]
                    e[0] += 1
                    e[1] += t
                    e[2] += sign * surprise * t
            for p in listing[code]:
                if p["min"] < 1:
                    continue
                x = np.array([p["min"], *(p[k] for k in RATES), float(p["starter"]), 1.0]) if "starter" in p else \
                    np.array([p["min"], *(p[k] for k in RATES), 0.0, 1.0])
                old = self.rates.get(p["player_id"])
                self.rates[p["player_id"]] = x if old is None else old * RATE_DECAY + x
                self.league = self.league * 0.99995 + 0.00005 * x[:13] * 36 / 24
        super().update_players(g, listing, margin, row)

    def new_season(self, season):
        super().new_season(season)
        for r in self.rates.values():
            r *= RATE_CARRY
        for e in self.pairs.values():
            e[1] *= 0.7
            e[2] *= 0.7


def build_players(games, teams, players, availability="known", report=None, minutes=None, starters=None):
    """Return (features, lineups, nodes, edges), all aligned by row."""
    f, lineups = build(games, teams, players, availability, report, PlayerReplay, minutes, starters)
    return f, lineups, np.stack(build.replay.nodes), np.stack(build.replay.edges)
