"""Expected minutes: who plays tonight, and for how long, from past games, the situation and the coach's habits."""
import numpy as np
import pandas as pd

from .coaches import attach
from .features import build
from .players import PlayerReplay


class MinutesReplay(PlayerReplay):
    """Records the current expected minutes of every available player."""
    log = []

    def on_lineup(self, expected, date):
        super().on_lineup(expected, date)
        self.log.append(expected)


def ewm(g, col, half_life):
    return g[col].transform(lambda s: s.shift().ewm(halflife=half_life).mean())


def table(games, teams, players, report=None):
    """Return (player-games, game features). Games without a score are upcoming: whoever may play in them gets a row."""
    MinutesReplay.log = []
    f, _ = build(games, teams, players, replay=MinutesReplay, report=report)
    live = f[f.h_lu_box.notna() & f.a_lu_box.notna()]
    log = MinutesReplay.log
    assert len(log) == 2 * len(live), (len(log), len(live))
    exp = [(g, t, int(p), m) for i, (g, h, a) in enumerate(zip(live.game_id, live.home, live.away)) for j, t in enumerate((h, a)) for p, m in log[2 * i + j]]
    exp = pd.DataFrame(exp, columns=["game_id", "team", "player_id", "expected"])
    todo = exp[exp.game_id.isin(games.game_id[games.home_pts.isna()])]
    if len(todo):
        names = players.drop_duplicates("player_id", keep="last").set_index("player_id").name
        players = pd.concat([players, todo[["game_id", "team", "player_id"]].assign(name=todo.player_id.map(names), active=True)], ignore_index=True)
        players["active"] = players.active.astype(bool)
    p = players.merge(games[["game_id", "date", "season", "periods", "home", "home_pts", "away_pts"]], on="game_id").sort_values(["date", "game_id"], ignore_index=True)
    p["actual"] = p["min"] * 240 / p.groupby(["game_id", "team"])["min"].transform("sum")
    p["coach"] = attach(p[["team", "date"]])
    p["margin"] = np.where(p.team == p.home, 1, -1) * (p.home_pts - p.away_pts)
    act = p[p.active].copy()
    g = act.groupby("player_id")
    act["last"], act["last2"], act["last3"] = g.actual.shift(1), g.actual.shift(2), g.actual.shift(3)
    act["fast"], act["slow"] = ewm(g, "actual", 2), ewm(g, "actual", 12)
    act["played"] = (act.actual > 0).astype(float)
    act["play_rate"], act["starts"] = ewm(g, "played", 6), ewm(g, "starter", 4)
    act["foul_rate"] = ewm(g, "pf", 15) / (act.slow + 5)
    act["spread_out"] = g.actual.transform(lambda s: s.shift().rolling(12, min_periods=3).std())
    act["days"] = g.date.diff().dt.days.clip(upper=60)
    act["same_team"] = (act.team == g.team.shift()).astype(float)
    for c in ("reb", "ast", "fg3a", "blk", "pts"):
        act[f"r_{c}"] = ewm(g, "dreb" if c == "reb" else c, 15) / (act.slow + 5)
    # minutes when games were lopsided against when they were close, relative to the player's norm
    dev = act.actual - act.slow
    for name, k in (("blowout_dev", act.margin.abs() >= 18), ("close_dev", act.margin.abs() <= 7)):
        act["_d"] = dev.where(k)
        act[name] = act.groupby("player_id")["_d"].transform(lambda s: s.shift().ewm(halflife=8, ignore_na=True).mean())
    act = act.merge(exp, on=["game_id", "team", "player_id"], how="inner")
    side = ["game_id", "team"]
    act["rank"] = act.groupby(side).expected.rank(ascending=False, method="first")
    act["n_active"] = act.groupby(side).expected.transform("size")
    big, guard = act.r_reb.fillna(0), act.r_ast.fillna(0)
    act["bigs_available"] = (big * act.slow.fillna(0)).groupby([act.game_id, act.team]).transform("sum") - big * act.slow.fillna(0)
    act["guards_available"] = (guard * act.slow.fillna(0)).groupby([act.game_id, act.team]).transform("sum") - guard * act.slow.fillna(0)
    act["next_man"] = act.sort_values("rank").groupby(side).expected.shift(-1)
    # the game
    game = f.set_index("game_id")
    home = act.team == act.home
    pick = lambda c: np.where(home, game[f"h_{c}"].reindex(act.game_id), game[f"a_{c}"].reindex(act.game_id))
    other = lambda c: np.where(home, game[f"a_{c}"].reindex(act.game_id), game[f"h_{c}"].reindex(act.game_id))
    act["exp_margin"] = np.where(home, 1, -1) * (game.h_lu_reg - game.a_lu_reg).reindex(act.game_id).to_numpy() + np.where(home, 2, -2)
    act["exp_blowout"] = act.exp_margin.abs()
    for c in ("rest", "b2b", "g7", "season_games", "out_min", "out_box"):
        act[c] = pick(c)
    for c in ("oreb_l", "fg3_rate_l", "paint_l", "pace"):
        act[f"opp_{c}"] = other(c)
    act["playoffs"] = game.playoffs.reindex(act.game_id).to_numpy()
    # the coach: how he spreads minutes, uses his bench, reacts to blowouts and back-to-backs
    t = act.assign(top5=act.actual.where(act.groupby(side).actual.rank(ascending=False) <= 5, 0), used=(act.actual >= 8).astype(float),
                   star=act.groupby(side).actual.transform("max"))
    t = t.groupby(["date", "game_id", "team", "coach"], as_index=False).agg(top5=("top5", "sum"), used=("used", "sum"), star=("star", "first"), change=("starter", "sum"))
    t = t.sort_values(["date", "game_id"])
    for c in ("top5", "used", "star"):
        t[f"coach_{c}"] = t.groupby("coach")[c].transform(lambda s: s.shift().ewm(halflife=25).mean())
    t["coach_games"] = t.groupby(["coach", "team"]).cumcount()
    act = act.merge(t[["game_id", "team", "coach_top5", "coach_used", "coach_star", "coach_games"]], on=side)
    act["trust"] = act.groupby(["player_id", "coach"]).actual.transform(lambda s: s.shift().ewm(halflife=15).mean())
    act["trust_games"] = act.groupby(["player_id", "coach"]).cumcount()
    act["over"] = act.actual - act.expected
    act["coach_dev"] = act.groupby(["player_id", "coach"]).over.transform(lambda s: s.shift().ewm(halflife=5).mean())
    # a coach's habit for this spot in the rotation
    act["coach_rank_min"] = act.groupby(["coach", "rank"]).actual.transform(lambda s: s.shift().ewm(halflife=30).mean())
    act["coach_rank_blowout"] = act.actual.where(act.margin.abs() >= 18).groupby([act.coach, act["rank"]]).transform(lambda s: s.shift().ewm(halflife=15, ignore_na=True).mean())
    return act, f


ROLE = ["expected", "rank", "last", "last2", "last3", "fast", "slow", "play_rate", "starts", "spread_out", "days", "same_team", "foul_rate", "next_man", "n_active"]
SITUATION = ["exp_margin", "exp_blowout", "blowout_dev", "close_dev", "rest", "b2b", "g7", "season_games", "out_min", "out_box", "playoffs", "bigs_available",
             "guards_available", "r_reb", "r_ast", "r_fg3a", "r_blk", "r_pts", "opp_oreb_l", "opp_fg3_rate_l", "opp_paint_l", "opp_pace"]
COACH = ["coach_top5", "coach_used", "coach_star", "coach_games", "trust", "trust_games", "coach_dev", "coach_rank_min", "coach_rank_blowout"]
ALL = ROLE + SITUATION + COACH
FIRST_TRAINED = 2020


def predict(a, columns=ALL, seasons=None):
    """Minutes for each season from models trained on earlier seasons, scaled so that a team adds up to 240."""
    from lightgbm import LGBMRegressor
    out = pd.Series(np.nan, index=a.index)
    for season in seasons or range(FIRST_TRAINED, a.season.max() + 1):
        tr, te = (a.season < season) & a.actual.notna(), a.season == season
        m = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=200, subsample=0.7, subsample_freq=1,
                          colsample_bytree=0.5, reg_lambda=10, n_jobs=0, verbose=-1)
        m.fit(a.loc[tr, columns], a.actual[tr])
        out[te] = m.predict(a.loc[te, columns]).clip(0)
    return (out * 240 / out.groupby([a.game_id, a.team]).transform("sum")).clip(upper=42)
