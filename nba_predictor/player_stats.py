"""Each player's points, rebounds and assists, from their own past games, expected minutes, teammates and opponent."""
import numpy as np
import pandas as pd

from .minutes import ALL

STATS = {"pts": "points", "reb": "rebounds", "ast": "assists"}
GAME = ["rtg_total", "rtg_margin", "exp_pace", "league_ortg", "home_court"]
OPPONENT = [*STATS, "fga", "fg3a", "fta", "tov"]
PRIOR = 150  # minutes of evidence at which a player's own rate counts as much as the league's


def past(s, by, half_life, least=1):
    return s.groupby(by).transform(lambda v: v.shift().ewm(halflife=half_life, min_periods=least).mean())


def table(games, players, minutes, features):
    """One row per player who took the court, plus everyone who may play in games without a score yet.

    ``minutes`` is the table from ``minutes.table`` with a ``model_minutes`` column.
    """
    box = ["min", "pts", "oreb", "dreb", "ast", "fga", "fta", "fg3a", "tov"]
    side = ["game_id", "team", "player_id"]
    upcoming = games.game_id[games.home_pts.isna()]
    p = pd.concat([players.loc[players["min"] > 0, [*side, *box]], minutes.loc[minutes.game_id.isin(upcoming), side]], ignore_index=True)
    p = p.merge(games[["game_id", "date", "season", "home", "away"]], on="game_id")
    p["reb"] = p.oreb + p.dreb
    p = p.sort_values(["date", "game_id"], ignore_index=True)
    p["opp"] = np.where(p.team == p.home, p.away, p.home)
    who = p.player_id
    totals = p.groupby("date")[[*STATS, "min"]].sum().cumsum().shift().bfill()  # the league before each day
    per_minute = totals[list(STATS)].div(totals["min"], axis=0)
    for s in STATS:
        g = p.groupby("player_id")[s]
        for n in (5, 10):
            p[f"{s}_last{n}"] = g.transform(lambda v, n=n: v.shift().rolling(n, min_periods=1).mean())
        p[f"{s}_season"] = p.groupby(["player_id", "season"])[s].transform(lambda v: v.shift().expanding().mean()).fillna(p[f"{s}_last10"])
        league = p.date.map(per_minute[s])
        for h in (5, 20, 60):
            made, played = past(p[s], who, h), past(p["min"], who, h)
            weight = 1.44 * h * (1 - 0.5 ** (p.groupby("player_id").cumcount() / h)) * played.fillna(0)
            p[f"{s}_rate{h}"] = ((made * weight / played.clip(lower=.1)).fillna(0) + league * PRIOR) / (weight + PRIOR)
    p["shots_rate"] = past(p.fga + .44 * p.fta, who, 20) / past(p["min"], who, 20)
    p["three_share"] = past(p.fg3a, who, 20) / past(p.fga, who, 20).clip(lower=.1)
    # what the opponent has been giving up, against the league
    allowed = p.groupby(["date", "game_id", "opp"], as_index=False)[OPPONENT].sum().sort_values(["date", "game_id"])
    for s in OPPONENT:
        level = allowed.groupby("date")[s].mean().ewm(halflife=20).mean().shift()
        allowed[f"allowed_{s}"] = past(allowed[s], allowed.opp, 15, 5) - allowed.date.map(level)
    p = p.merge(allowed[["game_id", "opp", *[f"allowed_{s}" for s in OPPONENT]]], on=["game_id", "opp"])
    # everyone available, played or not, so that nothing depends on who got into the game
    t = minutes.drop(columns=[c for c in minutes if c in p and c not in side]).merge(p, on=side, how="left")
    order = games.set_index("game_id").date.reindex(t.game_id).to_numpy()
    t = t.assign(_o=order).sort_values(["_o", "game_id"], ignore_index=True).copy()
    for s in STATS:
        rate = t.groupby("player_id")[f"{s}_rate20"].ffill().fillna(t._o.map(per_minute[s]))
        usual = rate * t.model_minutes
        t[f"{s}_mates"] = usual.groupby([t.game_id, t.team]).transform("sum") - usual
        t[f"{s}_simple"] = usual
    t = t[t.date.notna()].drop(columns="_o").reset_index(drop=True)
    game = features.set_index("game_id")
    home = np.where(t.team == t.home, 1, -1)
    for c in GAME:
        t[c] = game[c].reindex(t.game_id).to_numpy() * (home if c in ("rtg_margin", "home_court") else 1)
    return t


def inputs(s):
    own = [f"{s}_{k}" for k in ("last5", "last10", "season", "rate5", "rate20", "rate60", "mates", "simple")]
    return [*own, "shots_rate", "three_share", "model_minutes", *[f"allowed_{x}" for x in OPPONENT], *GAME, *ALL]


def predict(t, s, season, quantile=None, columns=None):
    """A season's predictions of one stat, from a model trained on earlier seasons."""
    from lightgbm import LGBMRegressor
    kind = {} if quantile is None else {"objective": "quantile", "alpha": quantile}
    x = columns or inputs(s)
    m = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1,
                      colsample_bytree=0.4, reg_lambda=20, n_jobs=0, verbose=-1, **kind)
    tr = (t.season < season) & (t.season >= 2020)
    m.fit(t.loc[tr, x], t[s][tr])
    te = t.season == season
    return pd.Series(m.predict(t.loc[te, x]).clip(0), index=t.index[te])
