"""Pregame features, built by replaying every game in date order.

For each game day the features of all games are written down first and only then
are team, player and referee states updated with that day's results. Nothing from
a game, or from any later game, can reach its own features.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import csr_matrix

HALF_LIVES = {"s": 4, "m": 12, "l": 35}  # games: hot streak, month, season
CARRY = 0.21  # share of a team's rating kept over the summer
HOME_ADV_ELO = 57.0

ARENAS = {  # latitude, longitude, hours from Eastern, altitude in 1000 ft
    "ATL": (33.76, -84.40, 0, 1.0), "BKN": (40.68, -73.97, 0, 0), "BOS": (42.37, -71.06, 0, 0),
    "CHA": (35.23, -80.84, 0, 0.7), "CHI": (41.88, -87.67, -1, 0.6), "CLE": (41.50, -81.69, 0, 0.6),
    "DAL": (32.79, -96.81, -1, 0.4), "DEN": (39.75, -105.01, -2, 5.2), "DET": (42.34, -83.06, 0, 0.6),
    "GSW": (37.77, -122.39, -3, 0), "HOU": (29.75, -95.36, -1, 0), "IND": (39.76, -86.16, 0, 0.7),
    "LAC": (33.94, -118.34, -3, 0.1), "LAL": (34.04, -118.27, -3, 0.3), "MEM": (35.14, -90.05, -1, 0.3),
    "MIA": (25.78, -80.19, 0, 0), "MIL": (43.05, -87.92, -1, 0.6), "MIN": (44.98, -93.28, -1, 0.8),
    "NOP": (29.95, -90.08, -1, 0), "NYK": (40.75, -73.99, 0, 0), "OKC": (35.46, -97.52, -1, 1.2),
    "ORL": (28.54, -81.38, 0, 0.1), "PHI": (39.90, -75.17, 0, 0), "PHX": (33.45, -112.07, -2, 1.1),
    "POR": (45.53, -122.67, -3, 0), "SAC": (38.58, -121.50, -3, 0), "SAS": (29.43, -98.44, -1, 0.6),
    "TOR": (43.64, -79.38, 0, 0.3), "UTA": (40.77, -111.90, -2, 4.2), "WAS": (38.90, -77.02, 0, 0),
}

SHOOT = ["efg", "fg3_rate", "fg3_pct", "ft_rate", "ft_pct"]
BALL = ["tov", "oreb", "ast", "stl", "blk"]
STYLE = ["paint", "fastbreak", "second_chance", "off_tov", "bench", "fouls_drawn"]
STATS = ["ortg", *SHOOT, *BALL, *STYLE]


def km(a, b):
    la1, lo1, la2, lo2 = np.radians([a[0], a[1], b[0], b[1]])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


def game_rates(t, o, minutes):
    """One team's per-possession rates in one game. Returns (rates, possessions)."""
    poss = 0.5 * sum(x["fga"] + 0.44 * x["fta"] - x["oreb"] + x["tov"] for x in (t, o))
    r = {
        "ortg": 100 * t["pts"] / poss,
        "efg": (t["fgm"] + 0.5 * t["fg3m"]) / t["fga"],
        "fg3_rate": t["fg3a"] / t["fga"],
        "fg3_pct": t["fg3m"] / max(t["fg3a"], 1),
        "ft_rate": t["fta"] / t["fga"],
        "ft_pct": t["ftm"] / max(t["fta"], 1),
        "tov": t["tov"] / poss,
        "oreb": t["oreb"] / max(t["oreb"] + o["dreb"], 1),
        "ast": t["ast"] / max(t["fgm"], 1),
        "stl": t["stl"] / poss,
        "blk": t["blk"] / max(o["fga"] - o["fg3a"], 1),
    }
    r |= {k: 100 * t[k] / poss for k in STYLE}
    return r, poss * 48 / minutes


class Ewma:
    """Exponentially weighted means of a stat vector, one per half-life."""

    def __init__(self, prior):
        self.v = {h: prior.copy() for h in HALF_LIVES}

    def update(self, x):
        for h, n in HALF_LIVES.items():
            a = 1 - 0.5 ** (1 / n)
            self.v[h] = np.where(np.isnan(x), self.v[h], np.where(np.isnan(self.v[h]), x, self.v[h] + a * (x - self.v[h])))

    def regress(self, mean):
        for h in self.v:
            self.v[h] = np.where(np.isnan(self.v[h]), mean, CARRY * self.v[h] + (1 - CARRY) * mean)


class Team:
    def __init__(self, n, mean):
        self.own, self.opp = Ewma(mean), Ewma(mean)
        self.pace = np.nan
        self.elo, self.off, self.dfn = 1500.0, 0.0, 0.0  # off/dfn: opponent-adjusted points per 100
        self.margins, self.wins = deque(maxlen=82), deque(maxlen=20)
        self.dates = deque(maxlen=12)
        self.loc, self.tz, self.season_games = None, 0, 0
        self.vol = 13.0
        self.roster = {}  # player_id -> unavailable at the latest game


class Player:
    __slots__ = ("min", "rate", "box", "pm", "poss", "rapm", "last", "games", "team", "starts", "name", "usage", "recent_min")

    def __init__(self, name):
        self.name, self.min, self.recent_min = name, 0.0, 0.0
        self.box = self.pm = self.rapm = self.usage = 0.0
        self.poss = 0.0  # decayed evidence behind box and pm, in minutes
        self.last, self.games, self.team, self.starts = None, 0, None, 0.0


def game_weight(age):
    """How much a game played so many days ago counts in the player regression: a power law."""
    return 1 / (1 + age / REG_HALF_LIFE)


class PlayerRegression:
    """Ridge regression of game margins (and totals) on who played how many minutes.

    Ratings are centred on each player's box value, so a player with few games
    stays near what the box score says about him. Refitted before each game day
    on games already finished.
    """

    def __init__(self, window=2600):
        self.games = deque(maxlen=window)
        self.index, self.margin, self.total, self.fitted = {}, None, None, None

    def add(self, date, lines, margin, total):
        ids = [self.index.setdefault(pid, len(self.index)) for pid, _ in lines]
        self.games.append((date, np.array(ids), np.array([s for _, s in lines]), margin, total))

    def fit(self, date, prior):
        if len(self.games) < 150 or (self.fitted is not None and (date - self.fitted).days < 4):
            return
        self.fitted = date
        cols = np.unique(np.concatenate([g[1] for g in self.games]))
        pos = np.full(len(self.index), -1)
        pos[cols] = np.arange(len(cols))
        counts = [len(g[1]) for g in self.games]
        a = csr_matrix((np.concatenate([g[2] for g in self.games]), pos[np.concatenate([g[1] for g in self.games])], np.r_[0, np.cumsum(counts)]),
                       shape=(len(self.games), len(cols)))
        age = np.array([(date - g[0]).days for g in self.games])
        w = game_weight(age)
        ym, yt = np.array([g[3] for g in self.games]), np.array([g[4] for g in self.games])
        b0 = np.array([prior.get(j, 0.0) for j in cols])
        ident = np.eye(len(cols)) * REG_LAMBDA
        bm = b0 + solve((a.T @ a.multiply(w[:, None]).tocsr()).toarray() + ident, a.T @ (w * (ym - a @ b0)), assume_a="pos")
        u = abs(a)
        yt = yt - np.average(yt, weights=w)
        bt = solve((u.T @ u.multiply(w[:, None]).tocsr()).toarray() + ident, u.T @ (w * yt), assume_a="pos")
        self.margin, self.total = dict(zip(cols, bm)), dict(zip(cols, bt))

    def value(self, pid):
        j = self.index.get(pid)
        if self.margin is None or j not in self.margin:
            return None
        return self.margin[j], self.total[j]


def game_score(p):
    return (p["pts"] + 0.4 * p["fgm"] - 0.7 * p["fga"] - 0.4 * (p["fta"] - p["ftm"]) + 0.7 * p["oreb"]
            + 0.3 * p["dreb"] + p["stl"] + 0.7 * p["ast"] + 0.7 * p["blk"] - 0.4 * p["pf"] - p["tov"])


# The settings below, TEAM_RATE, CARRY, HOME_ADV_ELO and those in players.py were chosen by experiments/tune.py on
# 2021-22 to 2024-25, as the middle of its twelve best tries.
REPL_BOX = -5.66  # replacement-level box value per 36 relative to league average
SHRINK_MIN = 135  # minutes of evidence at which a player counts half himself, half replacement
RAPM_RATE = 0.0122  # learning rate of the lineup-adjusted plus-minus rating
TEAM_RATE = 0.107  # learning rate of the opponent-adjusted team ratings
EVIDENCE_DECAY = 0.983
REG_LAMBDA = 11.3  # ridge penalty of the game-level player regression
REG_HALF_LIFE = 506.0  # days at which a game counts half
PLAYER_CARRY = 0.72  # share of a player's evidence kept from one season to the next
RAPM_CARRY = 0.97
MINUTES_RATE, RECENT_MINUTES_RATE = 0.2, 0.335  # learning rates of a player's usual and recent minutes
RECENT_MINUTES_SHARE = 0.88
REG_PRIOR = 0.66  # points of margin per point of box value, used as the regression's prior
# expected minutes once the starters are known: weights of a constant, usual minutes, starting, usual share of starts,
# the difference of those two, that difference times usual minutes, and the usual minutes of regular starters benched.
# Fitted on seasons before 2022-23 (experiments/starters.py).
STARTER_RULE = (-1.475, 0.991, 4.634, -1.723, 6.357, 0.054, 0.0255)
BACK_TO_BACK = (1.9, 2.3)  # points it costs a home and an away team, estimated on seasons before 2022-23
THREE_LUCK = 0.25  # share of a team's three-point luck taken back before ratings learn from a game (experiments/luck.py)
THREE_DECAY, THREE_PRIOR = 0.985, 800  # its usual rate: how old games fade, and attempts at which it counts as much as the league's
LINEUP_K = 9  # players kept per side for the lineup models
LINEUP_DIM = 8


class Replay:
    def __init__(self, availability="known", report=None):
        """availability: "known" uses the official inactive list of the game itself
        (published before tip-off); "last" assumes whoever sat out last game sits again."""
        self.availability = availability
        self.report = report or {}  # upcoming games only: team -> {player_id: chance of missing the game}
        self.mean = np.full(len(STATS), np.nan)
        self.league_ortg, self.league_pace, self.league_gs36 = 105.0, 95.0, 12.0
        self.teams, self.players, self.refs = {}, {}, defaultdict(lambda: np.zeros(4))
        self.h2h = defaultdict(lambda: deque(maxlen=6))
        self.h2h_season = defaultdict(list)
        self.season = None
        self.rows, self.lineups = [], []
        self.hca = 2.5
        self.reg = PlayerRegression()
        self.minutes = {}  # (game_id, team) -> {player_id: expected minutes}, from a minutes model
        self.game_id = None
        self.starters = {}  # team -> ids of the announced starters, for upcoming games
        self.use_starters = False  # also use the real starters of past games
        self.threes = defaultdict(lambda: np.zeros(2))  # team -> decayed threes (made, attempted)
        self.league_threes = np.array([700.0, 2000.0])

    def team(self, code):
        if code not in self.teams:
            self.teams[code] = Team(len(STATS), self.mean)
        return self.teams[code]

    def new_season(self, season):
        self.season = season
        for t in self.teams.values():
            t.own.regress(self.mean), t.opp.regress(self.mean)
            t.elo = 1505 * 0.25 + t.elo * 0.75
            t.off *= CARRY
            t.dfn *= CARRY
            t.season_games = 0
        for p in self.players.values():
            p.poss *= PLAYER_CARRY
            p.rapm *= RAPM_CARRY

    def fit_players(self, date):
        prior = {}
        for pid, j in self.reg.index.items():
            p = self.players[pid]
            w = p.poss / (p.poss + SHRINK_MIN)
            prior[j] = REG_PRIOR * (w * p.box + (1 - w) * REPL_BOX)
        self.reg.fit(date, prior)

    # ---------- features ----------
    def lineup(self, code, date, listing):
        """Expected minutes and value of the players available to a team."""
        t = self.teams[code]
        if self.availability == "last" or listing is None:
            pool = [(pid, not out) for pid, out in t.roster.items()]
            report = self.report.get((self.game_id, code), self.report.get(code))  # for one game, or for all of a team's
            if listing is None and report is not None:
                ruled_out = {pid for pid, chance in report.items() if chance > 0.5}
                pool = [(pid, pid not in ruled_out) for pid in {**t.roster, **dict.fromkeys(self.starters.get(code, ()))}]
        else:
            pool = [(p["player_id"], p["active"]) for p in listing]
        if not pool:
            return None
        avail, out = [], []
        for pid, active in pool:
            p = self.players.get(pid)
            if p is None or p.games == 0:
                if active:
                    avail.append((3.0, REPL_BOX, -1.0, 0.0, 0.0, 0.0, REPL_BOX * REG_PRIOR, 0.0, pid))
                continue
            days = (date - p.last).days
            # evidence-weighted shrinkage toward replacement level
            w = p.poss / (p.poss + SHRINK_MIN)
            rec = ((1 - RECENT_MINUTES_SHARE) * p.min + RECENT_MINUTES_SHARE * p.recent_min, w * p.box + (1 - w) * REPL_BOX, w * p.pm - (1 - w) * 1.0,
                   p.rapm, p.usage, min(days, 60) / 30, *(self.reg.value(pid) or (REPL_BOX * REG_PRIOR, 0.0)))
            (avail if active else out).append(rec + ((pid,) if active else (days,)))
        starters = self.starters.get(code) if listing is None else {p["player_id"] for p in listing if p["starter"]} if self.use_starters else None
        if starters:
            avail = self.with_starters(avail, starters)
        given = self.minutes.get((self.game_id, code))
        if given:
            avail = [(given.get(r[8], r[0]), *r[1:]) for r in avail]
        avail.sort(reverse=True)
        a = np.array(avail[:13]) if avail else np.zeros((0, 9))
        raw = a[:, 0].sum() if len(a) else 0.0
        if raw < 1:
            return None
        m = a[:, 0].copy()
        for _ in range(4):  # share 240 minutes, nobody above 38
            m = np.minimum(m * 240 / m.sum(), 38)
        lost = [x for x in out if x[8] <= 45]
        f = {
            "lu_box": (m * a[:, 1]).sum() / 48, "lu_pm": (m * a[:, 2]).sum() / 48, "lu_rapm": (m * a[:, 3]).sum() / 48,
            "lu_reg": (m * a[:, 6]).sum() / 48, "lu_reg_total": (m * a[:, 7]).sum() / 48,
            "lu_top1": a[:, 1].max(), "lu_top3": np.sort(a[:, 1])[-3:].mean(),
            "lu_rotation_min": raw,
            "out_min": sum(x[0] for x in lost), "out_box": sum(x[0] * (x[1] - REPL_BOX) for x in lost) / 48,
            "out_rapm": sum(x[0] * x[3] for x in lost) / 48,
            "out_reg": sum(x[0] * x[6] for x in lost) / 48,
            "out_star": max([x[1] for x in lost if x[0] > 24], default=REPL_BOX),
        }
        k = np.zeros((LINEUP_K, LINEUP_DIM), np.float32)
        order = np.argsort(-m)[:LINEUP_K]
        k[: len(order)] = np.column_stack([m, a[:, 1:8]])[order]
        self.on_lineup([(int(a[i, 8]), m[i]) for i in np.argsort(-m)], date)
        return f, k

    def with_starters(self, avail, starters):
        """Move expected minutes toward the players announced as starters."""
        start = np.array([r[8] in starters for r in avail], float)
        usual = np.array([self.players[r[8]].starts if r[8] in self.players else 0.0 for r in avail])
        m = np.array([r[0] for r in avail])
        benched = usual * m * (1 - start)
        new = start - usual
        x = np.stack([np.ones(len(m)), m, start, usual, new, new * m, benched.sum() - benched])
        return [(max(v, 0.0), *r[1:]) for v, r in zip(np.array(STARTER_RULE) @ x, avail)]

    def on_lineup(self, expected, date):
        """Hook for replays that need the expected (player_id, minutes) list itself."""

    def side(self, code, date, home, neutral, venue):
        t = self.team(code)
        f = {}
        for h in HALF_LIVES:
            own, opp = t.own.v[h], t.opp.v[h]
            for i, s in enumerate(STATS):
                if h == "s" and s != "ortg":
                    continue
                f[f"{s}_{h}"], f[f"{s}_a_{h}"] = own[i], opp[i]
            f[f"net_{h}"] = own[0] - opp[0]
        f |= {"elo": t.elo, "off": t.off, "dfn": t.dfn, "pace": t.pace, "vol": t.vol}
        f["win10"] = np.mean(list(t.wins)[-10:]) if t.wins else 0.5
        f["margin5"] = np.mean(list(t.margins)[-5:]) if t.margins else 0.0
        rest = (date - t.dates[-1]).days if t.dates else 10
        f["rest"], f["b2b"] = min(rest, 7), float(rest == 1)
        f["g4"] = sum((date - d).days <= 4 for d in t.dates)
        f["g7"] = sum((date - d).days <= 7 for d in t.dates)
        f["travel"] = 0.0 if t.loc is None or rest > 10 else km(t.loc, venue) / 1000
        f["tz_shift"] = 0.0 if t.loc is None or rest > 10 else venue[2] - t.tz
        f["altitude"] = venue[3] - ARENAS[code][3]
        f["season_games"] = t.season_games
        return f

    def add(self, g, listing):
        date, h, a = g["date"], g["home"], g["away"]
        self.game_id = g["game_id"]
        neutral = g["neutral"]
        venue = ARENAS["ORL"] if neutral == "bubble" else ARENAS[h]
        fh, fa = self.side(h, date, True, neutral, venue), self.side(a, date, False, neutral, venue)
        row = {f"h_{k}": v for k, v in fh.items()} | {f"a_{k}": v for k, v in fa.items()}
        lh = la = None
        if listing is not None or self.teams[h].roster:
            lh = self.lineup(h, date, listing and listing.get(h))
            la = self.lineup(a, date, listing and listing.get(a))
        ks = []
        for pre, l in (("h_", lh), ("a_", la)):
            if l:
                row |= {pre + k: v for k, v in l[0].items()}
            ks.append(l[1] if l else np.zeros((LINEUP_K, LINEUP_DIM), np.float32))
        self.lineups.append(np.stack(ks))
        hca = 0.0 if neutral else 1.0
        eh, ea = self.teams[h], self.teams[a]
        row["elo_p"] = 1 / (1 + 10 ** (-(eh.elo - ea.elo + hca * HOME_ADV_ELO) / 400))
        pace = eh.pace + ea.pace - self.league_pace
        row["exp_pace"] = pace
        row["rtg_margin"] = (eh.off - ea.dfn - ea.off + eh.dfn) * pace / 100 + hca * self.hca
        row["rtg_total"] = (2 * self.league_ortg + eh.off - ea.dfn + ea.off - eh.dfn) * pace / 100
        row["league_ortg"], row["league_pace"] = self.league_ortg, self.league_pace
        pair = (min(h, a), max(h, a))
        past = [m if home == h else -m for home, m in self.h2h[pair]]
        row["h2h_margin"], row["h2h_n"] = (np.mean(past) if past else 0.0), len(past)
        tot = self.h2h_season[(self.season, pair)]
        row["h2h_season_margin"] = np.mean([m if home == h else -m for home, m in tot]) if tot else 0.0
        r = [self.refs[x] for x in g["refs"].split(",") if x] if isinstance(g["refs"], str) else []
        r = [x for x in r if x[0] >= 15]
        for i, k in enumerate(("ref_total", "ref_fta", "ref_home"), 1):
            row[k] = np.mean([x[i] / (x[0] + 40) for x in r]) if r else np.nan
        row["home_court"], row["playoffs"] = hca, float(g["type"] == "playoffs")
        row["season_day"] = min(eh.season_games, ea.season_games)
        row["no_fans"] = float(g["season"] == 2020 and date < pd.Timestamp("2021-03-15") or neutral == "bubble")
        row["month"] = (date.month - 10) % 12
        self.rows.append({"game_id": g["game_id"], **row})
        return row

    # ---------- state updates ----------
    def without_luck(self, g, ts):
        """The game with part of each team's three-point luck taken out: threes made beyond its own usual rate."""
        rate, extra = self.league_threes[0] / self.league_threes[1], {}
        for t in (g["home"], g["away"]):
            shots, (made, tried) = np.array([ts[t]["fg3m"], ts[t]["fg3a"]], float), self.threes[t]
            if np.isfinite(shots).all():
                extra[t] = 3 * THREE_LUCK * (shots[0] - shots[1] * (made + THREE_PRIOR * rate) / (tried + THREE_PRIOR))
                self.threes[t] = THREE_DECAY * self.threes[t] + shots
                self.league_threes = 0.999 * self.league_threes + shots
        return with_points_added(g, ts, -extra.get(g["home"], 0.0), -extra.get(g["away"], 0.0))

    def update(self, g, ts, listing, row):
        h, a = g["home"], g["away"]
        H, A = self.teams[h], self.teams[a]
        mins = 48 + 5 * max(g["periods"] - 4, 0)
        rh, pace = game_rates(ts[h], ts[a], mins)
        ra, _ = game_rates(ts[a], ts[h], mins)
        xh, xa = np.array([rh[s] for s in STATS], float), np.array([ra[s] for s in STATS], float)
        margin = g["home_pts"] - g["away_pts"]
        # league averages
        both = (xh + xa) / 2
        self.mean = np.where(np.isnan(self.mean), both, self.mean + 0.004 * np.nan_to_num(both - self.mean))
        # adjusted offence, defence and home edge
        hca = row["home_court"]
        edge = self.hca / 2
        eh = rh["ortg"] - (self.league_ortg + H.off - A.dfn + hca * edge)
        ea = ra["ortg"] - (self.league_ortg + A.off - H.dfn - hca * edge)
        k = TEAM_RATE * (1.4 if min(H.season_games, A.season_games) < 15 else 1)
        H.off += k * eh
        A.dfn -= k * eh
        A.off += k * ea
        H.dfn -= k * ea
        self.hca += 0.002 * hca * (margin - row["rtg_margin"]) if not np.isnan(row["rtg_margin"]) else 0
        self.league_ortg += 0.004 * ((rh["ortg"] + ra["ortg"]) / 2 - self.league_ortg)
        self.league_pace += 0.004 * (pace - self.league_pace)
        # Elo with a margin-of-victory multiplier
        d = H.elo - A.elo + hca * HOME_ADV_ELO
        win = float(margin > 0)
        mov = (abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * (d if win else -d))
        delta = 20 * mov * (win - row["elo_p"])
        H.elo += delta
        A.elo -= delta
        for T, own, opp, m in ((H, xh, xa, margin), (A, xa, xh, -margin)):
            T.own.update(own), T.opp.update(opp)
            T.pace = pace if np.isnan(T.pace) else T.pace + 0.07 * (pace - T.pace)
            err = abs(margin - row["rtg_margin"]) if not np.isnan(row["rtg_margin"]) else 13
            T.vol += 0.05 * (err - T.vol)
            T.margins.append(m), T.wins.append(float(m > 0)), T.dates.append(g["date"])
            venue = ARENAS["ORL"] if g["neutral"] == "bubble" else ARENAS[h]
            T.loc, T.tz = venue, venue[2]
            T.season_games += 1
        pair = (min(h, a), max(h, a))
        self.h2h[pair].append((h, margin))
        self.h2h_season[(self.season, pair)].append((h, margin))
        if isinstance(g["refs"], str):
            total = g["home_pts"] + g["away_pts"]
            for x in filter(None, g["refs"].split(",")):
                exp_t = row["rtg_total"]
                self.refs[x] = self.refs[x] * 0.995 + np.array([
                    1, total * 48 / mins - exp_t, ts[h]["fta"] + ts[a]["fta"] - 44, margin - row["rtg_margin"]])
        if listing:
            self.update_players(g, listing, margin, row)

    def update_players(self, g, listing, margin, row):
        # ridge-style plus-minus: lineup-weighted prediction error is shared out by minutes
        pred = 0.0
        for code, sgn in ((g["home"], 1), (g["away"], -1)):
            for p in listing[code]:
                q = self.players.get(p["player_id"])
                if q and p["min"]:
                    pred += sgn * q.rapm * p["min"] / 48
        err = np.clip(margin - row["home_court"] * self.hca - pred, -30, 30)
        self.reg.add(g["date"], [(p["player_id"], sgn * p["min"] / 48)
                                 for code, sgn in ((g["home"], 1), (g["away"], -1)) for p in listing[code] if p["min"]],
                     margin - row["home_court"] * self.hca, g["home_pts"] + g["away_pts"])
        for code, sgn in ((g["home"], 1), (g["away"], -1)):
            T = self.teams[code]
            T.roster = {}
            tot = sum(p["min"] for p in listing[code]) or 240
            use_team = sum(p["fga"] + 0.44 * p["fta"] + p["tov"] for p in listing[code]) or 1
            for p in listing[code]:
                T.roster[p["player_id"]] = not p["active"]
                q = self.players.setdefault(p["player_id"], Player(p["name"]))
                if p["min"] < 1:
                    if p["active"] and q.games:
                        q.recent_min *= 0.85  # on the bench, coach's decision
                    continue
                m = p["min"] * 240 / tot
                gs = game_score(p)
                self.league_gs36 += 0.0004 * m / 24 * (gs * 36 / p["min"] - self.league_gs36) if p["min"] > 5 else 0
                n = q.poss
                q.box = (q.box * n + (gs - self.league_gs36 * p["min"] / 36) * 36) / (n + p["min"])
                q.pm = (q.pm * n + p["pm"] * 48) / (n + p["min"])
                q.poss = EVIDENCE_DECAY * (n + p["min"])
                share = p["min"] / 48
                q.rapm += RAPM_RATE * sgn * err * share
                use = (p["fga"] + 0.44 * p["fta"] + p["tov"]) / use_team * tot / (5 * p["min"])
                q.usage = use if q.games == 0 else q.usage + 0.08 * (use - q.usage)
                q.min = m if q.games == 0 else q.min + MINUTES_RATE * (m - q.min)
                q.recent_min = m if q.games == 0 else q.recent_min + RECENT_MINUTES_RATE * (m - q.recent_min)
                q.starts += 0.16 * (bool(p.get("starter")) - q.starts)
                q.games += 1
                q.last, q.team = g["date"], code


def mark_neutral(games):
    """Bubble games and games played outside the home team's usual state."""
    games = games.copy()
    games["neutral"] = ""
    bubble = (games.date >= "2020-07-22") & (games.date <= "2020-10-12")
    if "arena_state" in games:
        usual = games.groupby(["season", "home"]).arena_state.transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        games.loc[usual.notna() & games.arena_state.notna() & (games.arena_state != usual), "neutral"] = "yes"
    games.loc[games.type == "cup", "neutral"] = "yes"
    games.loc[bubble, "neutral"] = "bubble"
    return games


def with_points_added(g, ts, home, away):
    h, a = g["home"], g["away"]
    return (g | {"home_pts": g["home_pts"] + home, "away_pts": g["away_pts"] + away},
            ts | {h: ts[h] | {"pts": ts[h]["pts"] + home}, a: ts[a] | {"pts": ts[a]["pts"] + away}})


def rested(g, ts, row):
    """The game as it would likely have ended had nobody played the day before, for the ratings to learn from."""
    home, away = BACK_TO_BACK
    edge = (away * row["a_b2b"] - home * row["h_b2b"]) / 2  # half of what the schedule gave the home side
    return with_points_added(g, ts, -edge, edge) if edge else (g, ts)


def build(games, teams, players, availability="known", report=None, replay=Replay, minutes=None, starters=None):
    """Return (features, lineups). Games without a score are treated as upcoming.

    starters: "actual" uses the real starters of past games; a dict gives those announced for upcoming ones, by team.
    """
    games = mark_neutral(games.sort_values(["date", "game_id"], ignore_index=True))
    if "refs" not in games:
        games["refs"] = np.nan
    ts, ls = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for r in teams.to_dict("records"):
        ts[r["game_id"]][r["team"]] = r
    for r in players.to_dict("records"):
        ls[r["game_id"]][r["team"]].append(r)
    rp = replay(availability, report)
    rp.minutes = minutes or {}
    if starters == "actual":
        rp.use_starters = True
    else:
        rp.starters = starters or {}
    for _, day in games.groupby("date", sort=True):
        recs = day.to_dict("records")
        if recs[0]["season"] != rp.season:
            rp.new_season(recs[0]["season"])
        rp.fit_players(recs[0]["date"])
        rows = [rp.add(g, ls.get(g["game_id"])) for g in recs]
        for g, row in zip(recs, rows):
            if g["game_id"] in ts:
                rp.update(*rested(*rp.without_luck(g, ts[g["game_id"]]), row), ls.get(g["game_id"]), row)
    out = games.merge(pd.DataFrame(rp.rows), on="game_id", validate="1:1")
    out["margin"] = out.home_pts - out.away_pts
    out["total"] = out.home_pts + out.away_pts
    build.replay = rp
    return out, np.stack(rp.lineups)
