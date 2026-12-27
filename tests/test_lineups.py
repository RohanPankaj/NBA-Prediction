from nba_predictor.features import Player, Replay
from nba_predictor.lineups import parse_lineups


def side(team, status):
    players = [{"personId": i, "position": "SG" if i < 5 else "", "lineupStatus": status, "rosterStatus": "Active" if i < 8 else "Inactive"} for i in range(10)]
    return {"teamAbbreviation": team, "players": players}


def test_only_confirmed_lineups_count():
    got = parse_lineups([{"homeTeam": side("HOU", "Confirmed"), "awayTeam": side("OKC", "Expected")}])
    assert got == {"HOU": ({0, 1, 2, 3, 4}, {8, 9})}


def test_new_starter_is_expected_to_play_more():
    rp = Replay()
    for i in range(10):
        rp.players[i] = p = Player(str(i))
        p.starts = float(i < 5)
    usual = [(30.0 if i < 5 else 18.0, *[0.0] * 7, i) for i in range(10)]
    before = [r[0] for r in rp.with_starters(usual, {0, 1, 2, 3, 4})]
    after = [r[0] for r in rp.with_starters(usual, {0, 1, 2, 3, 5})]
    assert after[5] > before[5] + 5
    assert after[4] < before[4] - 5
