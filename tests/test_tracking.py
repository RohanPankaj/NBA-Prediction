import pandas as pd
import pytest

from nba_predictor import tracking


@pytest.fixture
def site(monkeypatch):
    """A stand-in for the site: three game days, and a list of the days asked for."""
    asked, state = [], {"refuse_after": None}
    log = pd.DataFrame({"GAME_DATE": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03"]})

    def request(endpoint, **params):
        if endpoint is tracking.leaguegamelog.LeagueGameLog:
            return log
        if state["refuse_after"] is not None and len(asked) >= state["refuse_after"]:
            raise tracking.Refused("HTTP 403")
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
