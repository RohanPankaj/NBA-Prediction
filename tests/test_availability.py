import numpy as np
import pandas as pd

from nba_predictor import availability
from nba_predictor.predict import DRAWS, likely_lineups
from test_no_leakage import fake_season


def split():
    games, _, players = fake_season()
    day = games.date.max()
    todo = games[games.date == day].assign(home_pts=np.nan, away_pts=np.nan)
    past = games[games.date < day]
    return games, past, todo, players


def test_chances_know_nothing_of_the_game_itself():
    games, past, todo, players = split()
    full = availability.table(games, players)
    new = availability.table(pd.concat([past, todo]), players[players.game_id.isin(past.game_id)])
    a, b = (t[t.game_id.isin(todo.game_id)].reset_index(drop=True) for t in (full, new))
    assert b.available.isna().all() and len(b)
    pd.testing.assert_frame_equal(a[availability.HISTORY], b[availability.HISTORY])


def test_the_report_moves_the_chances():
    games, past, todo, players = split()
    every, players = pd.concat([past, todo]), players[players.game_id.isin(past.game_id)]
    home, game = todo.home.iloc[0], todo.game_id.iloc[0]
    plain = availability.chances(every, players, {home: {}})[game, home]
    man = max(plain, key=plain.get)
    by_status = [availability.chances(every, players, {home: {man: s}})[game, home][man] for s in ("Out", "Questionable", "Available")]
    assert by_status == sorted(by_status) and by_status[0] < .1 < by_status[1] < by_status[2]


def test_draws_match_the_chances():
    chance = {("1", "ATL"): {7: 1.0, 8: 0.0, 9: 0.5}}
    copies, sits = likely_lineups(pd.DataFrame({"game_id": ["1"], "home": ["ATL"], "away": ["BOS"]}), chance)
    assert len(copies) == len(sits) == DRAWS and set(copies.copy_of) == {"1"}
    assert [sum(q in men for men in sits.values()) for q in (7, 8, 9)] == [0, DRAWS, DRAWS // 2]
