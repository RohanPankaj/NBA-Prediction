"""Features of a game must not depend on its own result or on anything after it."""
import numpy as np
import pandas as pd

from nba_predictor import features
from nba_predictor.parse import CORE, EXTRA

TEAMS = ["ATL", "BOS", "DEN", "LAL", "MIA", "UTA"]


def fake_season(days=60, seed=0):
    rng = np.random.default_rng(seed)
    games, teams, players = [], [], []
    for d in range(days):
        order = rng.permutation(TEAMS)
        for i in range(3):
            gid, pts = f"00224{d * 3 + i:05d}", rng.integers(90, 130, 2)
            pts[1] += pts[0] == pts[1]
            games.append({"game_id": gid, "date": pd.Timestamp("2024-10-22") + pd.Timedelta(days=d), "season": 2024,
                          "type": "regular", "home": order[2 * i], "away": order[2 * i + 1], "home_pts": pts[0],
                          "away_pts": pts[1], "periods": 4, "refs": f"{d % 5},{i + 10}"})
            for t, p in zip(order[2 * i: 2 * i + 2], pts):
                box = {"fgm": 40, "fga": 85, "fg3m": 12, "fg3a": 35, "ftm": 18, "fta": 22, "oreb": 10, "dreb": 33,
                       "ast": 25, "stl": 7, "blk": 5, "tov": 13, "pf": 20}
                box = {k: v + rng.integers(-3, 4) for k, v in box.items()} | {"pts": p}
                teams.append({"game_id": gid, "team": t, **box, **{k: rng.integers(5, 40) for k in EXTRA}})
                for j in range(10):
                    active = bool(rng.random() > 0.1)
                    players.append({"game_id": gid, "team": t, "player_id": TEAMS.index(t) * 100 + j, "name": f"{t}{j}",
                                    "active": active, "min": 24.0 * active, "pm": float(rng.integers(-15, 15)) * active,
                                    **{k: rng.integers(0, 6) * active for k in CORE}})
    return pd.DataFrame(games), pd.DataFrame(teams), pd.DataFrame(players)


def rows_on(f, day):
    return f[f.date == day].drop(columns=["home_pts", "away_pts", "margin", "total"]).reset_index(drop=True)


def test_own_result_and_future_do_not_change_features():
    games, teams, players = fake_season()
    day = games.date.unique()[55]
    full, full_lineups = features.build(games, teams, players)

    changed = games.copy()
    late = changed.date >= day
    changed.loc[late, ["home_pts", "away_pts"]] = [150, 80]
    ids = set(changed.game_id[late])
    t, p = teams.copy(), players.copy()
    t.loc[t.game_id.isin(ids), ["pts", "fgm"]] = [140, 60]
    p.loc[p.game_id.isin(ids), ["pts", "pm", "fgm"]] = [40, 30, 15]
    other, other_lineups = features.build(changed, t, p)

    pd.testing.assert_frame_equal(rows_on(full, day), rows_on(other, day))
    k = (full.date == day).to_numpy()
    np.testing.assert_array_equal(full_lineups[k], other_lineups[k])
    assert not rows_on(full, games.date.max()).equals(rows_on(other, games.date.max()))


def test_upcoming_games_need_no_result():
    games, teams, players = fake_season()
    day = games.date.max()
    past = games[games.date < day]
    todo = games[games.date == day][["game_id", "date", "season", "type", "home", "away"]]
    keep = lambda x: x[x.game_id.isin(past.game_id)]
    f, _ = features.build(pd.concat([past, todo]), keep(teams), keep(players))
    assert f[f.date == day].margin.isna().all()
    assert f[f.date == day][["h_elo", "h_lu_box", "a_lu_reg", "rtg_margin"]].notna().all().all()


def test_ruling_out_a_player_lowers_the_lineup():
    games, teams, players = fake_season()
    day = games.date.max()
    past, todo = games[games.date < day], games[games.date == day][["game_id", "date", "season", "type", "home", "away"]]
    keep = lambda x: x[x.game_id.isin(past.game_id)]
    home = todo.home.iloc[0]
    best = TEAMS.index(home) * 100

    def out_minutes(report):
        f, _ = features.build(pd.concat([past, todo]), keep(teams), keep(players), report=report)
        return f[f.date == day].h_out_min.iloc[0]

    assert out_minutes({home: {best: 1.0}}) > out_minutes({home: {}}) == 0


def test_player_graph_ignores_own_result_and_links_teammates_symmetrically():
    from nba_predictor.players import build_players

    games, teams, players = fake_season()
    day = games.date.unique()[55]
    f, _, nodes, edges = build_players(games, teams, players)
    ids = set(games.game_id[games.date >= day])
    p = players.copy()
    p.loc[p.game_id.isin(ids), ["pts", "fga", "pm"]] = [40, 30, 25]
    _, _, nodes2, edges2 = build_players(games, teams, p)
    k = (f.date == day).to_numpy()
    np.testing.assert_array_equal(nodes[k], nodes2[k])
    np.testing.assert_array_equal(edges[k], edges2[k])
    assert edges[k].any()
    np.testing.assert_array_equal(edges, edges.swapaxes(2, 3))


def test_a_tired_team_is_credited_before_ratings_learn():
    g = {"home": "ATL", "away": "BOS", "home_pts": 100, "away_pts": 98}
    ts = {"ATL": {"pts": 100}, "BOS": {"pts": 98}}
    assert features.rested(g, ts, {"h_b2b": 0.0, "a_b2b": 0.0}) == (g, ts)
    new, box = features.rested(g, ts, {"h_b2b": 0.0, "a_b2b": 1.0})
    assert new["home_pts"] - new["away_pts"] == box["ATL"]["pts"] - box["BOS"]["pts"] < 2
    assert new["home_pts"] + new["away_pts"] == 198 and g["home_pts"] == 100


def test_a_hot_shooting_night_is_partly_taken_back():
    rp = features.Replay()
    box = lambda made: {"fg3m": made, "fg3a": 40, "pts": 110}
    g, usual = {"home": "ATL", "away": "BOS", "home_pts": 110, "away_pts": 110}, box(14)
    new, ts = rp.without_luck(g, {"ATL": box(24), "BOS": usual})
    assert abs(new["home_pts"] - (110 - 3 * features.THREE_LUCK * 10)) < .01 and new["home_pts"] == ts["ATL"]["pts"]
    assert abs(new["away_pts"] - 110) < .01 and g["home_pts"] == 110
