"""Do player form, motivation late in the season, returns from injury and other context add accuracy?

Each group of inputs is added to both ridge models of the daily blend, whose weights stay fixed.
Run after experiments.better_minutes.
"""
import gzip
import json
import sys
from collections import defaultdict, deque
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.common import TEST, VALID, load
from experiments.compare_players import load_players
from nba_predictor import parse
from nba_predictor.dataset import design
from nba_predictor.evaluate import fit_scale
from nba_predictor.features import game_score
from nba_predictor.fetch import RAW
from nba_predictor.models import weights
from nba_predictor.player_models import aggregates, season_weights

EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}
LENGTH = defaultdict(lambda: 82, {2020: 72})
GROUPS = {
    "Player form, last 5 games against long-term": ["form_box", "form_pm"],
    "Player form, last 15 games against long-term": ["form15_box", "form15_pm"],
    "Win and loss streaks": ["streak", "long_win", "long_loss"],
    "Streaks beyond what was expected": ["streak_surprise", "last5_surprise"],
    "Players' own streaks": ["own_streak", "own_run"],
    "Late-season motivation": ["tank", "race", "locked", "late_quality"],
    "Players just back from injury": ["back_quality", "back_minutes"],
    "Recent workload": ["load"],
    "Three-point luck in the last 10 games": ["luck_own", "luck_opp"],
    "Game tomorrow, and next opponent": ["next_b2b", "next_elo"],
    "New teammates": ["new_minutes"],
    "Shot quality, from where shots are taken": ["shot_quality", "shot_quality_opp"],
    "Shot quality and shot making": [f"shot_{c}{x}{h}" for c in ("quality", "making") for x in ("", "_opp") for h in ("", "_fast")],
    "Matchup of styles": ["x_three", "x_boards", "x_turnovers", "x_paint"],
}


class Man:
    """One player's running averages: per 36 minutes, at three speeds."""

    def __init__(self):
        self.min, self.games, self.missed, self.team, self.with_team = 0.0, 0, 0, None, 0
        self.v = {h: np.zeros(3) for h in (5, 15, 60)}  # decayed minutes, box, plus-minus
        self.recent = deque(maxlen=6)
        self.streak = self.run = 0  # games won in a row (negative: lost); games above (below) his own level in a row

    def level(self, h):
        w, box, pm = self.v[h]
        prior = 150
        return box / (w + prior) * 36, pm / (w + prior) * 36


def extend(run, up):
    """A run of ups (positive) or downs (negative), one game longer or starting again."""
    return max(run, 0) + 1 if up else min(run, 0) - 1


def standings(record, season):
    """Late-season stakes for each team, from the records before the day's games."""
    out = {}
    for conf in (EAST, set(record) - EAST):
        table = sorted((t for t in conf if sum(record[t]) > 0), key=lambda t: -record[t][0] / sum(record[t]))
        up = {t: record[t][0] - record[t][1] for t in table}
        for i, t in enumerate(table):
            played = sum(record[t])
            left, late = max(LENGTH[season] - played, 0), np.clip((played / LENGTH[season] - 0.65) / 0.35, 0, 1)
            line = lambda k: (up[table[k]] - up[t]) / 2 if len(table) > k else 0.0  # games behind that place
            cut = min(abs(line(k)) for k in (5, 6, 9, 10) if len(table) > k) if len(table) > 10 else 9.0
            near = min(abs(up[table[j]] - up[t]) / 2 for j in (i - 1, i + 1) if 0 <= j < len(table)) if len(table) > 1 else 0
            out[t] = {"tank": late * np.clip(line(9) / 8, 0, 1), "race": late * (cut <= 2), "locked": float(near > left),
                      "late_quality": late * up[t] / played}
    return out


def extras():
    """Every group's inputs for each game, known before tip-off, as home minus away."""
    games, teams, players = parse.load()
    games = games[games.season >= 2019].sort_values(["date", "game_id"])
    known = load().f.set_index("game_id")
    elo = known[["h_elo", "a_elo"]]
    chance = expit((known.h_lu_reg - known.a_lu_reg + 2.3 * known.home_court).fillna(0) / 7.4)  # from who played and the venue
    ts = {(r["game_id"], r["team"]): r for r in teams[teams.game_id.isin(games.game_id)].to_dict("records")}
    ls = defaultdict(lambda: defaultdict(list))
    for r in players.to_dict("records"):
        ls[r["game_id"]][r["team"]].append(r)
    calendar = defaultdict(list)
    for r in games.itertuples():
        calendar[r.home].append((r.date, elo.a_elo.get(r.game_id))), calendar[r.away].append((r.date, elo.h_elo.get(r.game_id)))
    at = defaultdict(int)
    men, shots = defaultdict(Man), defaultdict(lambda: deque(maxlen=10))
    season, record, rows, gs36 = None, {}, [], 12.0
    run, beat = defaultdict(int), defaultdict(lambda: deque(maxlen=20))
    for date, day in games.groupby("date", sort=True):
        day = day.to_dict("records")
        if day[0]["season"] != season:
            season = day[0]["season"]
            record = defaultdict(lambda: [0, 0])
            run.clear(), beat.clear()
            for m in men.values():
                m.missed = m.streak = m.run = 0
        stakes = standings(record, season)
        for g in day:
            side = []
            for team in (g["home"], g["away"]):
                f = dict.fromkeys([c for v in GROUPS.values() for c in v if not c.startswith(("x_", "shot_"))], 0.0)
                here = [(men[p["player_id"]], p) for p in ls[g["game_id"]][team] if p["active"]]
                total = sum(m.min for m, _ in here) or 1.0
                for m, p in here:
                    s = 5 * m.min / total
                    slow = m.level(60)
                    for h, pre in ((5, "form"), (15, "form15")):
                        fast = m.level(h)
                        f[pre + "_box"] += s * (fast[0] - slow[0])
                        f[pre + "_pm"] += s * (fast[1] - slow[1])
                    if m.missed >= 3 and m.games:
                        f["back_minutes"] += s
                        f["back_quality"] += s * (slow[0] + 3)
                    f["load"] += s * sum(x for d, x in m.recent if (date - d).days <= 7) / 100
                    f["own_streak"] += s * np.clip(m.streak, -8, 8)
                    f["own_run"] += s * np.clip(m.run, -5, 5)
                    f["new_minutes"] += s * (m.team != team or m.with_team < 15)
                if g["type"] == "regular":
                    f |= stakes.get(team, {})
                n = run[team]
                f["streak"], f["long_win"], f["long_loss"] = np.clip(n, -8, 8), float(n >= 5), float(n <= -5)
                if n:
                    f["streak_surprise"] = sum(list(beat[team])[-abs(n):])
                    f["last5_surprise"] = sum(list(beat[team])[-5:])
                if shots[team]:
                    f["luck_own"], f["luck_opp"] = np.mean(list(shots[team]), 0)
                ahead = calendar[team][at[team] + 1:at[team] + 2]  # the schedule is public; results are not used
                if ahead and g["type"] == "regular":
                    f["next_b2b"] = float((ahead[0][0] - date).days == 1)
                    now = elo.a_elo if team == g["home"] else elo.h_elo
                    f["next_elo"] = np.clip((ahead[0][1] - now.get(g["game_id"])) / 100, -4, 4) if (ahead[0][0] - date).days <= 3 else 0.0
                side.append(f)
            rows.append({"game_id": g["game_id"], **{k: side[0][k] - side[1][k] for k in side[0]}})
        for g in day:
            won = g["home_pts"] > g["away_pts"]
            for team, other, w in ((g["home"], g["away"], won), (g["away"], g["home"], not won)):
                at[team] += 1
                run[team] = extend(run[team], w)
                p_home = chance.get(g["game_id"], 0.5)
                beat[team].append(w - (p_home if team == g["home"] else 1 - p_home))
                if g["type"] == "regular":
                    record[team][0 if w else 1] += 1
                a, b = ts[g["game_id"], team], ts[g["game_id"], other]
                shots[team].append((3 * (a["fg3m"] - 0.36 * a["fg3a"]), 3 * (b["fg3m"] - 0.36 * b["fg3a"])))
                for p in ls[g["game_id"]][team]:
                    m = men[p["player_id"]]
                    if p["min"] < 1:
                        m.missed += not p["active"]
                        continue
                    box = game_score(p) - gs36 * p["min"] / 36
                    gs36 += 0.0004 * p["min"] / 24 * (game_score(p) * 36 / p["min"] - gs36) if p["min"] > 5 else 0
                    if m.games >= 10 and p["min"] >= 8:
                        m.run = extend(m.run, 36 * box / p["min"] > m.level(60)[0])
                    m.streak = extend(m.streak, w)
                    for h in m.v:
                        m.v[h] = m.v[h] * 0.5 ** (1 / h) + np.array([p["min"], box, p["pm"]])
                    m.with_team = m.with_team + 1 if m.team == team else 1
                    m.min = p["min"] if not m.games else m.min + 0.2 * (p["min"] - m.min)
                    m.team, m.missed, m.games = team, 0, m.games + 1
                    m.recent.append((date, p["min"]))
    out = pd.DataFrame(rows).set_index("game_id")
    f = load().f.set_index("game_id").loc[out.index]
    z = lambda c: (f[c] - f[c].mean()) / f[c].std()
    for name, own, given in (("x_three", "fg3_rate_l", "fg3_rate_a_l"), ("x_boards", "oreb_l", "oreb_a_l"),
                             ("x_turnovers", "tov_l", "tov_a_l"), ("x_paint", "paint_l", "paint_a_l")):
        out[name] = (z("h_" + own) * z("a_" + given) - z("a_" + own) * z("h_" + given)).fillna(0)
    return out.join(shot_features(games)).fillna(0.0)


def fit(x, y, w, alpha, model=None):
    m = make_pipeline(StandardScaler(), model or Ridge(alpha=alpha))
    return m.fit(x, y, **{f"{m.steps[-1][0]}__sample_weight": w})


def blend_like_daily(old, new, seasons):
    """Margins from both ridge models: trained on old, applied to new, with the daily weights (LightGBM's go to the ridge)."""
    out = []
    for s in seasons:
        total = 0
        for make, alpha, w in ((lambda d: design(d.f, "margin").to_numpy(), 3000, .48), (lambda d: aggregates(d, False)[0], 1000, .62)):
            x, z = make(old), make(new)
            tr, te = (old.f.season < s).to_numpy(), (new.f.season == s).to_numpy()
            mu = np.nanmean(x[tr], 0)
            x, z = np.where(np.isnan(x), mu, x), np.where(np.isnan(z), mu, z)
            total = total + w * fit(x[tr], old.f.margin[tr], season_weights(old.f, tr), alpha).predict(z[te])
        out.append(pd.Series(total, new.f.game_id[te]))
    return pd.concat(out)


def shot_quality():
    """Points per 100 possessions each team should score from where it shoots, and the points above that, per game."""
    rows = []
    for path in sorted((RAW / "box").glob("*.json.gz")):
        with gzip.open(path, "rt") as fh:
            g = json.load(fh)
        for side in ("homeTeam", "awayTeam"):
            t = g[side]["statistics"]
            paint, three = t.get("pointsInThePaintAttempted", 0), t["threePointersAttempted"]
            rows.append((g["gameId"], g[side]["teamTricode"], paint, t.get("pointsInThePaintMade", 0), t["twoPointersAttempted"] - paint,
                         t["twoPointersMade"] - t.get("pointsInThePaintMade", 0), three, t["threePointersMade"], t["freeThrowsAttempted"], t["freeThrowsMade"],
                         t["fieldGoalsAttempted"] + 0.44 * t["freeThrowsAttempted"] + t["turnoversTotal"] - t["reboundsOffensive"]))
    c = ["game_id", "team", "paint_a", "paint", "mid_a", "mid", "three_a", "three", "ft_a", "ft", "poss"]
    return pd.DataFrame(rows, columns=c)


def shot_features(games):
    """Each team's recent shot quality and shot making, for and against, before each game."""
    path = RAW / "shot_mix.parquet"
    if not path.exists():
        shot_quality().to_parquet(path)
    q = pd.read_parquet(path).merge(games[["game_id", "date", "home"]], on="game_id").sort_values(["date", "game_id"], ignore_index=True)
    q["quality"] = q["making"] = 0.0
    for kind, pts in (("paint", 2), ("mid", 2), ("three", 3), ("ft", 1)):
        day = q.groupby("date")[[kind, kind + "_a"]].sum().ewm(halflife=100).mean().shift()  # league rate before the day
        rate = q.date.map(day[kind] / day[kind + "_a"]).bfill()
        q["quality"] += 100 * pts * rate * q[kind + "_a"] / q.poss
        q["making"] += 100 * pts * (q[kind] - rate * q[kind + "_a"]) / q.poss
    other = q[["game_id", "team", "quality", "making"]].rename(columns={"team": "opp", "quality": "quality_opp", "making": "making_opp"})
    q = q.merge(other, on="game_id")
    q = q[q.team != q.opp].sort_values(["date", "game_id"], ignore_index=True)
    names = []
    for c in ("quality", "making", "quality_opp", "making_opp"):
        for label, half in (("", 25), ("_fast", 6)):
            q[f"shot_{c}{label}"] = q.groupby("team")[c].transform(lambda s: s.shift().ewm(halflife=half).mean())
            names.append(f"shot_{c}{label}")
    for c in ("quality", "making", "quality_opp", "making_opp"):
        q[f"shot_{c}_fast"] -= q[f"shot_{c}"]
    h, a = (q[k].set_index("game_id")[names] for k in (q.team == q.home, q.team != q.home))
    return (h - a.reindex(h.index)).fillna(0.0)


def compare(extra, jobs):
    """Score the daily blend with each job's (columns of ``extra``, kind of target) added; the first job is the baseline."""
    d, pl = load(), load_players()
    era = (d.f.season >= 2019).to_numpy()
    tf, tx = d.f[era].reset_index(drop=True), d.xm[era].to_numpy()
    td = replace(d, f=tf)
    pf, px = pl.f, aggregates(pl, False)[0]
    seasons = [2022, *VALID, *TEST]
    lgbm = pd.read_parquet(RAW / "predictions_known.parquet")["LightGBM"].margin_pred
    lgbm.index = d.f.game_id[lgbm.index]

    def run(cols, how="margin"):
        parts = []
        for s in seasons:
            got = []
            for f, x, alpha, wfun in ((tf, tx, 3000, lambda k: weights(td, k)), (pf, px, 1000, lambda k: season_weights(pf, k))):
                x = np.hstack([x, extra.loc[f.game_id, cols].to_numpy()]) if cols else x
                tr, te = (f.season < s).to_numpy(), (f.season == s).to_numpy()
                mu = np.nanmean(x[tr], 0)
                x = np.where(np.isnan(x), mu, x)
                if how == "margin":
                    got.append(pd.Series(fit(x[tr], f.margin[tr], wfun(tr), alpha).predict(x[te]), f.game_id[te]))
                elif how == "capped":
                    got.append(pd.Series(fit(x[tr], f.margin[tr].clip(-20, 20), wfun(tr), alpha).predict(x[te]), f.game_id[te]))
                else:
                    c = LogisticRegression(C=4 / alpha, max_iter=500)
                    got.append(pd.Series(fit(x[tr], f.margin[tr] > 0, wfun(tr), 0, c).decision_function(x[te]) * 7.5, f.game_id[te]))
            a, b = got
            parts.append(0.446 * a + 0.599 * b.loc[a.index] + 0.06 * lgbm.loc[a.index])
        return pd.concat(parts)

    f = d.f.set_index("game_id")
    base = None
    rng = np.random.default_rng(0)
    for name, job in jobs.items():
        p = run(*job)
        g = f.loc[p.index]
        k = (g.season <= 2024).to_numpy()
        prob = expit(p / fit_scale(p[k].to_numpy(), g.margin[k].to_numpy())).clip(.001, .999).to_numpy()
        win = (g.margin > 0).to_numpy()
        loss, hit, err = -np.log(np.where(win, prob, 1 - prob)), (p > 0).to_numpy() == win, (g.margin - p).abs().to_numpy()
        if base is None:
            base = loss, hit, err
        line = f"{name:46s}"
        for label, s in (("2022-23 to 2024-25", k), ("later", ~k)):
            v = (loss - base[0])[s]
            lo, hi = np.quantile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [.025, .975])
            line += f" | {label}: winners {hit[s].mean():.4f} log loss {loss[s].mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {err[s].mean():.3f}"
        print(line, flush=True)


def main():
    path = RAW / "extra_factors.parquet"
    if not path.exists() or "--rebuild" in sys.argv:
        extras().to_parquet(path)
    jobs = {"Daily blend": ([], "margin")} | {n: (c, "margin") for n, c in GROUPS.items()}
    jobs["All of these together"] = (list(dict.fromkeys(c for v in GROUPS.values() for c in v)), "margin")
    jobs["Trained on margins capped at 20"] = ([], "capped")
    jobs["Trained on who won, not by how much"] = ([], "win")
    compare(pd.read_parquet(path), jobs)


if __name__ == "__main__":
    main()
