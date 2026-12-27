"""The original 2021 model, rebuilt so it only sees information from before tip-off.

One linear model per team predicts that team's points from the same inputs as
Team-Prediction.ipynb on the original branch (game duration, only known afterwards, is dropped).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

STATS = ["ftm", "fgm", "fg3m", "fta", "fga", "fg3a"]


def table(games, teams):
    g = pd.concat([games.assign(team=games.home, opp=games.away), games.assign(team=games.away, opp=games.home)])
    g = g[["game_id", "date", "season", "team", "opp"]].merge(teams[["game_id", "team", "pts", *STATS]], on=["game_id", "team"], how="left")
    g = g.sort_values(["date", "game_id"], ignore_index=True)

    def so_far(keys, col):
        return g.groupby(keys)[col].transform(lambda s: s.shift().expanding().mean())

    x = pd.DataFrame({"own_ppg": so_far(["team", "season"], "pts")})
    for c in STATS:
        x[f"h2h_{c}"] = so_far(["team", "opp"], c)
    form = pd.DataFrame({f"opp_{c}": so_far(["team", "season"], c) for c in ("pts", "ftm", "fgm", "fg3m")})
    opp = pd.concat([g[["game_id", "team"]], form], axis=1).rename(columns={"team": "opp"})
    g = pd.concat([g, x], axis=1).merge(opp, on=["game_id", "opp"])
    return g, [*x.columns, *form.columns]


def predict(games, teams, season):
    g, cols = table(games, teams)
    g[cols] = g[cols].fillna(g[g.season < season][cols].mean())
    parts = []
    for _, t in g.groupby("team"):
        tr, te = t[t.season < season], t[t.season == season]
        m = LinearRegression().fit(tr[cols], tr.pts)
        parts.append(te[["game_id", "team"]].assign(pred=m.predict(te[cols])))
    p = pd.concat(parts).set_index(["game_id", "team"]).pred
    s = games[games.season == season]
    h, a = (np.array([p[i, t] for i, t in zip(s.game_id, s[c])]) for c in ("home", "away"))
    return pd.DataFrame({"margin_pred": h - a, "total_pred": h + a}, index=s.index)
