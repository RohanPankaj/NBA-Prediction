"""Download player and team tracking stats from stats.nba.com, slowly, for private use.

stats.nba.com does not answer most cloud machines, so run this on a home computer:

    pip install nba_api pandas pyarrow
    python -m nba_predictor.tracking download 2025 --days 80 --only shots_open shots_wide_open
    python -m nba_predictor.tracking pairs 2025 --days 80      # who passes to whom
    python -m nba_predictor.tracking matchups 2025 --days 80   # who guards whom, one request per game
    python -m nba_predictor.tracking combine

Each download request covers one game day, so every row is one player or team in one game, and features can be
built from earlier days only. Passing pairs take one request per team, so they cover blocks of game days:
use only blocks that ended before the game being predicted. Finished days are kept in ``raw/tracking/`` (git ignores ``raw/``) and a
re-run skips them. If the site refuses a request or stops answering, the download stops: run it again
another day rather than faster.

The data is the NBA's. Their terms (https://www.nba.com/terms) allow private, non-commercial use and bar
republishing, so never commit it. Source: NBA.com.

In the player tables TEAM_ID can be a traded player's later team, so take the team from a box score.
"""
import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import (
    boxscorematchupsv3,
    leaguedashptstats,
    leaguedashteamptshot,
    leaguegamelog,
    leaguehustlestatsplayer,
    playerdashptpass,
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
    """One request with nba_api's own headers and no retry. Returns the first table, empty if there is none."""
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
        if endpoint is boxscorematchupsv3.BoxScoreMatchupsV3:
            box = r.get_dict()["boxScoreMatchups"]
            if not any(p["matchups"] for side in ("homeTeam", "awayTeam") for p in box[side]["players"]):
                return pd.DataFrame()
            return _matchup_rows(box)
        table = r.get_dict()["resultSets"]
    except (ValueError, KeyError, TypeError) as e:
        raise Refused("the answer was not the expected data") from e
    table = table[0] if isinstance(table, list) else table
    return pd.DataFrame(table["rowSet"], columns=table["headers"])


def _matchup_rows(box):
    """One row per attacker and defender. nba_api's own parser fails when the first player has no matchups."""
    return pd.DataFrame([
        {"GAME_ID": box["gameId"], "OFF_TEAM_ID": box[side]["teamId"], "DEF_TEAM_ID": box[other]["teamId"],
         "OFF_PLAYER_ID": p["personId"], "DEF_PLAYER_ID": m["personId"], **m["statistics"]}
        for side, other in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam"))
        for p in box[side]["players"] for m in p["matchups"]])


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
                    df = request(endpoint, season=season_name(season), season_type_all_star=season_type,
                                 date_from_nullable=_us(day), date_to_nullable=_us(day), **params)
                    if df.empty:
                        print(f"  {day}: nothing published, will ask again next run", flush=True)
                        continue
                    _write(df, out / name / f"{day}.csv.gz")
                    saved += 1
    except Refused as e:
        return saved, f"stopped by the site: {e}"
    return saved, None


def _us(day):
    return datetime.strptime(day, "%Y-%m-%d").strftime("%m/%d/%Y")


def download_pairs(season, season_type="Regular Season", n_days=None, block=10, out=OUT):
    """Passes from each player to each teammate, per team and block of ``block`` game days.

    Only full blocks are fetched, so a saved block never changes. Returns (tables saved, reason it stopped or None).
    """
    saved = 0
    try:
        days = game_dates(season, season_type, out)[:n_days]
        log = pd.read_csv(out / "games" / f"{season}_{season_type.replace(' ', '_').lower()}.csv.gz", dtype=str)
        for i in range(0, len(days) - block + 1, block):
            first, last = days[i], days[i + block - 1]
            teams = sorted(set(log.loc[log["GAME_DATE"].between(first, last), "TEAM_ID"]))
            todo = [t for t in teams if not (out / "pass_pairs" / f"{first}_{last}_{t}.csv.gz").exists()]
            print(f"{season_name(season)} pass pairs {first} to {last}: {len(todo)} teams to get", flush=True)
            for team in todo:
                # player 0 asks for the whole team in one request
                df = request(playerdashptpass.PlayerDashPtPass, team_id=team, player_id=0, season=season_name(season),
                             season_type_all_star=season_type, date_from_nullable=_us(first), date_to_nullable=_us(last),
                             per_mode_simple="Totals")
                if df.empty:
                    print(f"  team {team}: nothing published, will ask again next run", flush=True)
                    continue
                _write(df, out / "pass_pairs" / f"{first}_{last}_{team}.csv.gz")
                saved += 1
    except Refused as e:
        return saved, f"stopped by the site: {e}"
    return saved, None


def download_matchups(season, season_type="Regular Season", n_days=None, out=OUT):
    """Who guarded whom in each game. Returns (games saved, reason it stopped or None)."""
    saved = 0
    try:
        days = game_dates(season, season_type, out)[:n_days]
        log = pd.read_csv(out / "games" / f"{season}_{season_type.replace(' ', '_').lower()}.csv.gz", dtype=str)
        games = log[log["GAME_DATE"].isin(days)].sort_values(["GAME_DATE", "GAME_ID"])["GAME_ID"].unique()
        todo = [g for g in games if not (out / "matchups" / f"{g}.csv.gz").exists()]
        print(f"{season_name(season)} matchups: {len(todo)} of {len(games)} games to get", flush=True)
        for game in todo:
            df = request(boxscorematchupsv3.BoxScoreMatchupsV3, game_id=game)
            if df.empty:
                print(f"  {game}: nothing published, will ask again next run", flush=True)
                continue
            _write(df, out / "matchups" / f"{game}.csv.gz")
            saved += 1
    except Refused as e:
        return saved, f"stopped by the site: {e}"
    return saved, None


def combine(out=OUT):
    """Join each dataset's days into one parquet file with a GAME_DATE column, and the pairs and matchups into others."""
    files = sorted((out / "matchups").glob("*.csv.gz"))
    if files:
        df = pd.concat([pd.read_csv(f, dtype={"GAME_ID": str}) for f in files], ignore_index=True)
        df.to_parquet(out / "matchups.parquet", index=False)
        print(f"matchups: {len(files)} games, {len(df)} rows")
    files = sorted((out / "pass_pairs").glob("*.csv.gz"))
    if files:
        df = pd.concat([pd.read_csv(f).assign(FIRST_DATE=f.name[:10], LAST_DATE=f.name[11:21]) for f in files],
                       ignore_index=True)
        df.to_parquet(out / "pass_pairs.parquet", index=False)
        print(f"pass_pairs: {len(files)} tables, {len(df)} rows")
    for name in DATASETS:
        files = sorted((out / name).glob("*.csv.gz"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f).assign(GAME_DATE=f.name[:10]) for f in files], ignore_index=True)
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(files)} days, {len(df)} rows")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["download", "pairs", "matchups", "combine"])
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
    if a.command in ("pairs", "matchups"):
        fetch = download_pairs if a.command == "pairs" else download_matchups
        saved = 0
        for season in a.seasons:
            n, reason = fetch(season, a.season_type, a.days, out=a.out)
            saved += n
            if reason:
                break
    else:
        saved, reason = download(a.seasons, a.only, a.season_type, a.days, a.out)
    print(f"saved {saved} files in {time.time() - start:.0f} s" + (f"; {reason}" if reason else "; all done"))
    if reason:
        sys.exit(1)


if __name__ == "__main__":
    main()
