"""Each player's chance of playing, from the injury report as it stands and his recent absences.

The model in chances.txt is made by ``python -m experiments.morning train``.
"""
import numpy as np
import pandas as pd

from .parse import ROOT

HISTORY = ["out_last", "missed", "rate10", "rate40", "minutes", "recent", "last_min", "days", "games", "gap", "month", "playoffs", "changed",
           "b2b", "played_yesterday", "g7", "load", "home"]
STATUS = ["Out", "Doubtful", "Questionable", "Probable", "Available", "Not listed", "Not in"]  # "Not in": the team has yet to report
MODEL = ROOT / "nba_predictor" / "chances.txt"


def table(games, players):
    """One row per player on a team's list last game, for its next game. ``available`` is missing for games without a score."""
    games = games.sort_values(["date", "game_id"])
    listed = {k: g for k, g in players[players.game_id.isin(games.game_id)].groupby(["game_id", "team"])}
    schedule, men, previous, rows = {}, {}, {}, []
    for g in games.itertuples():
        for t in (g.home, g.away):
            schedule.setdefault((t, g.season), []).append(g.date)
    for g in games.itertuples():
        for t in (g.home, g.away):
            now = listed.get((g.game_id, t))
            if now is None and not np.isnan(g.home_pts):
                continue
            active = None if now is None else dict(zip(now.player_id, now.active))
            days = schedule[t, g.season]
            at = days.index(g.date)
            since = (g.date - days[at - 1]).days if at else 9
            for q, was_out in previous.get(t, {}).items():
                m = men[q]
                if m["n"] == 0:
                    continue
                gap = (g.date - m["last"]).days
                week = [v for d, v in zip(m["dates"], m["mins"]) if (g.date - d).days <= 7]
                rows.append((g.game_id, t, q, g.date, g.season, np.nan if active is None else float(active.get(q, False)),
                             was_out, m["missed"], m["r10"], m["r40"], m["min"], m["fast"], m["line"], gap, m["n"], since, (g.date.month - 10) % 12,
                             g.type == "playoffs", m["changed"], since == 1, since == 1 and gap == 1, len(week), sum(week), t == g.home))
        for t in (g.home, g.away):
            now = listed.get((g.game_id, t))
            if now is None:
                continue
            previous[t] = dict(zip(now.player_id, ~now.active.to_numpy(bool)))
            for q, on, mins in zip(now.player_id, now.active, now["min"]):
                m = men.setdefault(q, {"n": 0, "missed": 0, "r10": 1., "r40": 1., "min": 0., "fast": 0., "line": 0., "last": g.date, "dates": [], "mins": [], "changed": 0., "team": t})
                m["changed"] = 1. if m["team"] != t else m["changed"] * .8
                m["team"], m["missed"] = t, 0 if on else m["missed"] + 1
                m["r10"] += (float(on) - m["r10"]) * .1
                m["r40"] += (float(on) - m["r40"]) * .025
                if mins >= 1:
                    first = m["n"] == 0
                    m["min"], m["fast"], m["line"] = mins if first else m["min"] + .08 * (mins - m["min"]), mins if first else m["fast"] + .3 * (mins - m["fast"]), mins
                    m["n"], m["last"], m["dates"], m["mins"] = m["n"] + 1, g.date, [*m["dates"][-5:], g.date], [*m["mins"][-5:], mins]
    return pd.DataFrame(rows, columns=["game_id", "team", "player_id", "date", "season", "available", *HISTORY])


def inputs(t):
    """Model inputs; ``t.status`` holds one of STATUS, or anything else where no report is known."""
    return pd.concat([t[HISTORY].astype(float), *((t.status == s).astype(float).rename(s.replace(" ", "_")) for s in STATUS)], axis=1)


def fit(t):
    from lightgbm import LGBMClassifier
    m = LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=100, subsample=.7, subsample_freq=1, colsample_bytree=.8, reg_lambda=10, n_jobs=1, verbose=-1)
    return m.fit(inputs(t), t.available, sample_weight=np.where(t.status.isin(STATUS), 1., .3))


def chances(games, players, report):
    """{(game_id, team): {player_id: chance}} for games without a score. ``report``: {team: {player_id: status}} of the teams that have reported."""
    import lightgbm
    t = table(games, players)
    t = t[t.available.isna()].reset_index(drop=True)
    if t.empty:
        return {}
    t["status"] = [report[team].get(q, "Not listed") if team in report else "Not in" for team, q in zip(t.team, t.player_id)]
    t["chance"] = lightgbm.Booster(model_file=str(MODEL)).predict(inputs(t))
    out = {k: dict(zip(g.player_id, g.chance)) for k, g in t.groupby(["game_id", "team"])}
    # men who have yet to play an NBA game have no history to go by: they repeat last game
    last = players.merge(games[["game_id", "date"]], on="game_id").sort_values(["date", "game_id"], kind="stable")
    last = {team: g[g.game_id == g.game_id.iloc[-1]] for team, g in last.groupby("team")}
    for (_, team), chance in out.items():
        for q, active in zip(last[team].player_id, last[team].active):
            chance.setdefault(q, float(active))
    return out


def drawn(chance, draws, seed=0):
    """``draws`` rows of who plays. Each player's draws are spread evenly, so he plays in close to his chance's share of them."""
    start = np.random.default_rng(seed).random(len(chance))
    return (start + np.arange(draws)[:, None] / draws) % 1 < np.asarray(chance)
