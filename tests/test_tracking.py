import pandas as pd
import pytest

from nba_predictor import tracking


@pytest.fixture
def site(monkeypatch):
    """A stand-in for the site: three game days, and a list of the days asked for."""
    asked, state = [], {"refuse_after": None}
    log = pd.DataFrame({"GAME_DATE": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"],
                        "TEAM_ID": ["1", "2", "1", "2"], "GAME_ID": ["001", "002", "003", "003"]})

    def request(endpoint, **params):
        if endpoint is tracking.leaguegamelog.LeagueGameLog:
            return log
        if state["refuse_after"] is not None and len(asked) >= state["refuse_after"]:
            raise tracking.Refused("HTTP 403")
        if "game_id" in params:
            asked.append(params["game_id"])
            return pd.DataFrame({"GAME_ID": [params["game_id"]], "OFF_PLAYER_ID": [1], "DEF_PLAYER_ID": [2]})
        if "team_id" in params:
            asked.append((params["team_id"], params["date_from_nullable"], params["date_to_nullable"]))
            return pd.DataFrame({"PLAYER_ID": [1], "PASS_TEAMMATE_PLAYER_ID": [2], "PASS": [9]})
        assert params["date_from_nullable"] == params["date_to_nullable"]
        asked.append(params["date_from_nullable"])
        return pd.DataFrame({"PLAYER_ID": [1], "DRIVES": [5]})

    monkeypatch.setattr(tracking, "request", request)
    return asked, state


def test_stops_when_refused_then_resumes_without_repeats(site, tmp_path):
    asked, state = site
    state["refuse_after"] = 2
    saved, reason = tracking.download([2023], ["drives"], out=tmp_path)
    assert (saved, asked) == (2, ["01/01/2024", "01/02/2024"])
    assert reason.startswith("stopped by the site")

    state["refuse_after"] = None
    assert tracking.download([2023], ["drives"], out=tmp_path) == (1, None)
    assert asked == ["01/01/2024", "01/02/2024", "01/03/2024"]

    tracking.combine(tmp_path)
    assert sorted(pd.read_parquet(tmp_path / "drives.parquet").GAME_DATE) == ["2024-01-01", "2024-01-02", "2024-01-03"]


def test_http_refusal_is_not_retried(monkeypatch):
    calls = []

    class Http:
        def send_api_request(self, **kwargs):
            calls.append(kwargs)
            return type("R", (), {"_status_code": 429})()

    monkeypatch.setattr(tracking, "NBAStatsHTTP", Http)
    monkeypatch.setattr(tracking, "INTERVAL", 0)
    endpoint, params = tracking.DATASETS["drives"]
    with pytest.raises(tracking.Refused):
        tracking.request(endpoint, season="2023-24", **params)
    assert len(calls) == 1


def test_days_keeps_to_the_start_of_the_season(site, tmp_path):
    asked, _ = site
    tracking.download([2023], ["drives"], n_days=2, out=tmp_path)
    assert asked == ["01/01/2024", "01/02/2024"]


def test_pairs_fetch_full_blocks_once(site, tmp_path):
    asked, _ = site
    assert tracking.download_pairs(2023, block=2, out=tmp_path) == (2, None)
    assert asked == [("1", "01/01/2024", "01/02/2024"), ("2", "01/01/2024", "01/02/2024")]
    assert tracking.download_pairs(2023, block=2, out=tmp_path) == (0, None)
    tracking.combine(tmp_path)
    assert set(pd.read_parquet(tmp_path / "pass_pairs.parquet").LAST_DATE) == {"2024-01-02"}


def test_matchups_fetch_each_game_once(site, tmp_path):
    asked, _ = site
    assert tracking.download_matchups(2023, n_days=2, out=tmp_path) == (2, None)
    assert tracking.download_matchups(2023, out=tmp_path) == (1, None)
    assert asked == ["001", "002", "003"]
    tracking.combine(tmp_path)
    assert list(pd.read_parquet(tmp_path / "matchups.parquet").GAME_ID) == asked


def test_matchup_rows_name_both_teams():
    def player(n, *guards):
        return {"personId": n, "matchups": [{"personId": g, "statistics": {"playerPoints": 3}} for g in guards]}

    rows = tracking._matchup_rows({"gameId": "001", "homeTeam": {"teamId": 1, "players": [player(10), player(11, 20, 21)]},
                                   "awayTeam": {"teamId": 2, "players": [player(20, 11)]}})
    assert rows[["OFF_TEAM_ID", "DEF_TEAM_ID", "OFF_PLAYER_ID", "DEF_PLAYER_ID"]].values.tolist() == [
        [1, 2, 11, 20], [1, 2, 11, 21], [2, 1, 20, 11]]
