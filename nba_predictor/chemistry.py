"""Player and pair ratings from real time on the floor together.

Extends the player graph: each stint of play-by-play updates an adjusted plus-minus
for every player on the floor and, for each pair of teammates, how much better the
team did than those individual ratings predicted.
"""
import gzip
import json
from functools import lru_cache

import numpy as np

from .features import build
from .fetch import RAW
from .players import EDGE, NODE, K, PlayerReplay

FLOOR_NODE = [*NODE[:-1], "floor_rating", "floor_total", "floor_hours", NODE[-1]]
RIDGE = 25.0  # in 48-minute games of floor time
DECAY = 0.5 ** (1 / 600)  # per day
PAIR_HOURS = 4.0  # shared hours at which a pair's record counts half


@lru_cache(None)
def stints(game_id):
    path = RAW / "stints" / f"{game_id}.json.gz"
    if not path.exists():
        return ()
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    if d["error"] > 0.5:  # substitutions do not add up to the box score
        return ()
    return tuple(s for s in d["stints"] if len(s[1]) == 5 == len(s[2]))


class ChemistryReplay(PlayerReplay):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        n = 512
        self.slot, self.a = {}, np.zeros((n, n))  # weighted co-appearance, signed by side
        self.u = np.zeros((n, n))  # the same, unsigned
        self.bm, self.bt = np.zeros(n), np.zeros(n)
        self.floor_margin, self.floor_total = np.zeros(n), np.zeros(n)
        self.pace48, self.today, self.fitted = 220.0, None, None
        self.floor_pairs = {}  # (a, b) -> [hours together, points above expectation]

    def slots(self, ids):
        for p in ids:
            if p not in self.slot:
                self.slot[p] = len(self.slot)
        while len(self.slot) > len(self.bm):
            n = len(self.bm)
            self.a, self.u = (np.pad(x, (0, n)) for x in (self.a, self.u))
            self.bm, self.bt, self.floor_margin, self.floor_total = (np.pad(x, (0, n)) for x in (self.bm, self.bt, self.floor_margin, self.floor_total))
        return [self.slot[p] for p in ids]

    def fit_players(self, date):
        super().fit_players(date)
        if self.today is not None:
            f = DECAY ** (date - self.today).days
            for x in (self.a, self.u, self.bm, self.bt):
                x *= f
        self.today = date
        if self.slot and (self.fitted is None or (date - self.fitted).days >= 7):
            self.fitted = date
            n = len(self.slot)
            eye = RIDGE * np.eye(n)
            self.floor_margin[:n] = np.linalg.solve(self.a[:n, :n] + eye, self.bm[:n])
            self.floor_total[:n] = np.linalg.solve(self.u[:n, :n] + eye, self.bt[:n])

    def on_lineup(self, expected, date):
        super().on_lineup(expected, date)
        node, edge = self.pending.pop()
        extra = np.zeros((K, 3), np.float32)
        edge = np.zeros_like(edge)
        top = expected[:K]
        for i, (a, _) in enumerate(top):
            j = self.slot.get(a)
            if j is not None:
                extra[i] = self.floor_margin[j], self.floor_total[j], np.log1p(self.a[j, j] * 0.8)
            for k, (b, _) in enumerate(top[:i]):
                h, pts = self.floor_pairs.get((min(a, b), max(a, b)), (0.0, 0.0))
                # per 48 minutes together, shrunk toward no effect
                edge[i, k] = edge[k, i] = float(h > 0), np.log1p(h), pts * 0.8 / (h + PAIR_HOURS)
        self.pending.append((np.hstack([node[:, :-1], extra, node[:, -1:]]), edge))

    def add(self, g, listing):
        row = super().add(g, listing)
        if self.nodes[-1].shape[-1] != len(FLOOR_NODE):
            self.nodes[-1] = np.zeros((2, K, len(FLOOR_NODE)), np.float32)
        return row

    def update(self, g, ts, listing, row):
        super().update(g, ts, listing, row)
        edge48 = row["home_court"] * self.hca
        for sec, home, away, ph, pa in stints(g["game_id"]):
            t = sec / 2880
            h, a = self.slots(home), self.slots(away)
            idx = np.array(h + a)
            sign = np.array([1.0] * 5 + [-1.0] * 5)
            margin, total = ph - pa - edge48 * t, ph + pa - self.pace48 * t
            surprise = margin - t * (self.floor_margin[idx] @ sign)
            self.a[np.ix_(idx, idx)] += t * np.outer(sign, sign)
            self.u[np.ix_(idx, idx)] += t
            self.bm[idx] += sign * margin
            self.bt[idx] += total
            self.pace48 += 0.0005 * total
            for ids, s in ((home, 1), (away, -1)):
                for i in range(5):
                    for j in range(i):
                        e = self.floor_pairs.setdefault((min(ids[i], ids[j]), max(ids[i], ids[j])), [0.0, 0.0])
                        e[0] += t * 0.8
                        e[1] += s * surprise

    def new_season(self, season):
        super().new_season(season)
        for e in self.floor_pairs.values():
            e[0] *= 0.8
            e[1] *= 0.8


def build_chemistry(games, teams, players, availability="known", report=None):
    f, lineups = build(games, teams, players, availability, report, ChemistryReplay)
    return f, lineups, np.stack(build.replay.nodes), np.stack(build.replay.edges)
