"""Expected minutes must not depend on the game itself, and must come out the same before a game as after it."""
import numpy as np
import pandas as pd

from nba_predictor import rotations
from tests.test_no_leakage import fake_season

INPUTS = [*rotations.COLUMNS, "starting"]


def season():
    games, teams, players = fake_season()
    players["starter"] = players.player_id % 100 < 5
    return games, teams, players, games.date.max()


def on(a, day):
    return a[a.date == day].set_index(["team", "player_id"]).sort_index()


def test_own_result_does_not_change_inputs():
    games, teams, players, day = season()
    changed, late = players.copy(), players.game_id.isin(games.game_id[games.date == day])
    changed.loc[late & changed.active, ["min", "pts", "dreb", "ast", "pf"]] = [30.0, 40, 12, 11, 5]
    (a, gone_a, _), (b, gone_b, _) = (rotations.table(games, teams, p) for p in (players, changed))
    pd.testing.assert_frame_equal(on(a, day)[INPUTS], on(b, day)[INPUTS])
    pd.testing.assert_frame_equal(gone_a, gone_b)


def test_upcoming_games_get_the_same_inputs_as_when_they_are_over():
    games, teams, players, day = season()
    past = games[games.date < day]
    todo = games[games.date == day][["game_id", "date", "season", "type", "home", "away"]]
    keep = lambda x: x[x.game_id.isin(past.game_id)]
    tonight = players[players.game_id.isin(todo.game_id)]
    report = {t: dict.fromkeys(g.player_id[~g.active], 1.0) for t, g in tonight.groupby("team")}
    starters = {t: set(g.player_id[g.starter]) for t, g in tonight.groupby("team")}
    named = sorted(starters)[0]
    a, gone_a, _ = rotations.table(games, teams, players)
    b, gone_b, _ = rotations.table(pd.concat([past, todo], ignore_index=True), keep(teams), keep(players), report, {named: starters[named]})
    a, b = on(a, day), on(b, day)
    assert len(a) and a.index.equals(b.index)
    np.testing.assert_allclose(a[INPUTS[:-1]].astype(float), b[INPUTS[:-1]].astype(float), rtol=1e-6, atol=1e-9)
    assert b.loc[named, "starting"].equals(a.loc[named, "starting"]) and b.drop(named, level="team").starting.isna().all()
    order = lambda x: x[x.game_id.isin(todo.game_id)].sort_values(["game_id", "team", "u10"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(order(gone_a), order(gone_b), check_dtype=False)


def test_network_shares_out_a_whole_game():
    games, teams, players, day = season()
    a, missing, _ = rotations.table(games, teams, players)
    made = rotations.scaled(rotations.network(a, missing), a)
    total = made.groupby([a.game_id, a.team]).sum()
    assert made.between(0, rotations.MOST).all() and (total <= 240.01).all() and total.median() > 239
