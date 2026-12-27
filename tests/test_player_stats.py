"""A player's stat inputs must not depend on that game's result, or on who ended up playing in it."""
import numpy as np
import pandas as pd

from nba_predictor import minutes, player_stats
from tests.test_no_leakage import fake_season


def tables(games, teams, players):
    m, f = minutes.table(games, teams, players)
    m["model_minutes"] = m.expected
    return player_stats.table(games, players, m, f)


def test_own_result_does_not_change_inputs():
    games, teams, players = fake_season()
    players["starter"] = players.player_id % 100 < 5
    day = games.date.max()
    ids = set(games.game_id[games.date == day])
    changed, late = players.copy(), players.game_id.isin(ids)
    changed.loc[late & changed.active, ["min", "pts", "dreb", "ast"]] = [30.0, 40, 12, 11]
    a, b = (t[t.date == day].set_index("player_id").sort_index() for t in (tables(games, teams, players), tables(games, teams, changed)))
    for s in player_stats.STATS:
        x = player_stats.inputs(s)
        pd.testing.assert_frame_equal(a[x], b[x], rtol=1e-3)


def test_upcoming_games_get_the_same_inputs_as_when_they_are_over():
    games, teams, players = fake_season()
    players["starter"] = players.player_id % 100 < 5
    day = games.date.max()
    past = games[games.date < day]
    todo = games[games.date == day][["game_id", "date", "season", "type", "home", "away"]]
    keep = lambda x: x[x.game_id.isin(past.game_id)]
    out = players[players.game_id.isin(todo.game_id) & ~players.active]
    report = {t: dict.fromkeys(out.player_id[out.team == t], 1.0) for t in games.home.unique()}
    m, f = minutes.table(pd.concat([past, todo], ignore_index=True), keep(teams), keep(players), report)
    m["model_minutes"] = m.expected
    new = player_stats.table(pd.concat([past, todo], ignore_index=True), keep(players), m, f)
    a, b = (t[t.date == day].set_index("player_id").sort_index() for t in (tables(games, teams, players), new))
    assert len(b) and set(a.index) <= set(b.index)
    for s in player_stats.STATS:
        x = player_stats.inputs(s)
        np.testing.assert_allclose(a[x].astype(float), b.loc[a.index, x].astype(float), rtol=1e-3, atol=1e-6)
