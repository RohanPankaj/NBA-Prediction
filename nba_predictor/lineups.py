"""Reads the NBA's daily lineups file: starters and who is inactive, confirmed about 30 minutes before tip-off."""
import requests
from nba_api.stats.library.http import NBAStatsHTTP

URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{}.json"


def parse_lineups(games):
    """team -> (starter ids, inactive ids), only for teams whose lineup is confirmed."""
    out = {}
    for g in games:
        for side in ("homeTeam", "awayTeam"):
            team = g[side]
            players = team.get("players", [])
            starters = {p["personId"] for p in players if p.get("position") and p.get("lineupStatus") == "Confirmed"}
            if len(starters) == 5:
                out[team["teamAbbreviation"]] = starters, {p["personId"] for p in players if p.get("rosterStatus") == "Inactive"}
    return out


def confirmed(date):
    """Lineups confirmed so far for a day, or an empty dict if the file is missing."""
    try:
        r = requests.get(URL.format(date.replace("-", "")), headers=NBAStatsHTTP.headers, timeout=20)
        r.raise_for_status()
        return parse_lineups(r.json()["games"])
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"no lineups file: {type(e).__name__}")
        return {}
