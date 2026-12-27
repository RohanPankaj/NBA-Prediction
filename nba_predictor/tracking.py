"""Download player and team tracking stats from stats.nba.com, slowly, for private use.

stats.nba.com does not answer most cloud machines, so run this on a home computer:

    pip install nba_api pandas pyarrow
    python -m nba_predictor.tracking download 2025 --days 80 --only shots_open shots_wide_open
    python -m nba_predictor.tracking combine

Each request covers one game day, so every row is one player or team in one game, and features can be
built from earlier days only. Finished days are kept in ``raw/tracking/`` (git ignores ``raw/``) and a
re-run skips them. If the site refuses a request or stops answering, the download stops: run it again
another day rather than faster.

The data is the NBA's. Their terms (https://www.nba.com/terms) allow private, non-commercial use and bar
republishing, so never commit it. Source: NBA.com.
"""
import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import (
    leaguedashptstats,
    leaguedashteamptshot,
    leaguegamelog,
    leaguehustlestatsplayer,
)
from nba_api.stats.library.http import NBAStatsHTTP

OUT = Path(__file__).resolve().parent.parent / "raw" / "tracking"
INTERVAL = 1.0  # seconds from the end of one request to the start of the next
TIMEOUT = 60

DEFENDER = {
    "very_tight": "0-2 Feet - Very Tight",
    "tight": "2-4 Feet - Tight",
    "open": "4-6 Feet - Open",
    "wide_open": "6+ Feet - Wide Open",
}


def _player(measure):
    return leaguedashptstats.LeagueDashPtStats, {
        "pt_measure_type": measure, "player_or_team": "Player", "per_mode_simple": "Totals"}


# the download finishes one before starting the next. Shots allowed are not listed because
# they equal the opponent's row for the same day.
DATASETS = {
    "catch_shoot": _player("CatchShoot"),
    "pull_up": _player("PullUpShot"),
    "drives": _player("Drives"),
    "touches": _player("Possessions"),
    "passing": _player("Passing"),
    "speed_distance": _player("SpeedDistance"),
    **{f"shots_{k}": (leaguedashteamptshot.LeagueDashTeamPtShot,
                      {"close_def_dist_range_nullable": v, "per_mode_simple": "Totals"}) for k, v in DEFENDER.items()},
    "hustle": (leaguehustlestatsplayer.LeagueHustleStatsPlayer, {"per_mode_time": "Totals"}),
}


class Refused(Exception):
    """The site refused a request or stopped answering."""


_last = [0.0]


def request(endpoint, **params):
    """One request with nba_api's own headers and no retry. Returns the first table."""
    time.sleep(max(0.0, _last[0] + INTERVAL - time.monotonic()))
    call = endpoint(get_request=False, **params)
    try:
        r = NBAStatsHTTP().send_api_request(endpoint=call.endpoint, parameters=call.parameters, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise Refused(f"no answer ({type(e).__name__})") from e
    finally:
        _last[0] = time.monotonic()
    if r._status_code != 200:
        raise Refused(f"HTTP {r._status_code}")
    try:
        table = r.get_dict()["resultSets"]
    except (ValueError, KeyError) as e:
        raise Refused("the answer was not the expected data") from e
    table = table[0] if isinstance(table, list) else table
    return pd.DataFrame(table["rowSet"], columns=table["headers"])


def season_name(season):
    return f"{season}-{(season + 1) % 100:02d}"


def _write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)


def game_dates(season, season_type, out):
    """Days with finished games before today, oldest first."""
    path = out / "games" / f"{season}_{season_type.replace(' ', '_').lower()}.csv.gz"
    finished_season = date.today() > date(season + 1, 8, 1)
    if finished_season and path.exists():
        log = pd.read_csv(path, dtype=str)
    else:
        log = request(leaguegamelog.LeagueGameLog, season=season_name(season), season_type_all_star=season_type)
        _write(log, path)
    return sorted((d for d in set(log["GAME_DATE"].astype(str)) if d < date.today().isoformat()))


def download(seasons, names, season_type="Regular Season", n_days=None, out=OUT):
    """Fetch every missing day, or those among each season's first ``n_days``.

    Returns (days saved, reason it stopped or None).
    """
    saved = 0
    try:
        for season in seasons:
            days = game_dates(season, season_type, out)[:n_days]
            for name in names:
                endpoint, params = DATASETS[name]
                todo = [d for d in days if not (out / name / f"{d}.csv.gz").exists()]
                print(f"{season_name(season)} {name}: {len(todo)} of {len(days)} days to get", flush=True)
                for day in todo:
                    us_day = datetime.strptime(day, "%Y-%m-%d").strftime("%m/%d/%Y")
                    df = request(endpoint, season=season_name(season), season_type_all_star=season_type,
                                 date_from_nullable=us_day, date_to_nullable=us_day, **params)
                    if df.empty:
                        print(f"  {day}: nothing published, will ask again next run", flush=True)
                        continue
                    _write(df, out / name / f"{day}.csv.gz")
                    saved += 1
    except Refused as e:
        return saved, f"stopped by the site: {e}"
    return saved, None


def combine(out=OUT):
    """Join each dataset's days into one parquet file with a GAME_DATE column."""
    for name in DATASETS:
        files = sorted((out / name).glob("*.csv.gz"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f).assign(GAME_DATE=f.name[:10]) for f in files], ignore_index=True)
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(files)} days, {len(df)} rows")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["download", "combine"])
    p.add_argument("seasons", nargs="*", type=int, help="starting years, such as 2025 for 2025-26")
    p.add_argument("--only", nargs="+", choices=list(DATASETS), default=list(DATASETS), metavar="DATASET",
                   help="which of: " + ", ".join(DATASETS))
    p.add_argument("--season-type", default="Regular Season", choices=["Regular Season", "Playoffs", "PlayIn"])
    p.add_argument("--days", type=int, help="only the first this many game days of each season")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.command == "combine":
        combine(a.out)
        return
    if not a.seasons:
        p.error("name at least one season")
    start = time.time()
    saved, reason = download(a.seasons, a.only, a.season_type, a.days, a.out)
    print(f"saved {saved} days in {time.time() - start:.0f} s" + (f"; {reason}" if reason else "; all done"))
    if reason:
        sys.exit(1)


if __name__ == "__main__":
    main()
