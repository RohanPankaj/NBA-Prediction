"""Download NBA box scores, schedule and odds from the NBA's public CDN.

Uses the request headers that ship with the ``nba_api`` package. Finished games
are cached gzipped under ``raw/`` so a re-run only downloads new ones.
"""
import gzip
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from nba_api.live.nba.library.http import NBALiveHTTP

BASE = "https://cdn.nba.com/static/json/"
RAW = Path(__file__).resolve().parent.parent / "raw"
FIRST_SEASON = 2019  # earliest season the live feed covers
WORKERS = 3
MIN_INTERVAL = 0.2  # seconds between requests; the CDN blocks clients that go much faster
BATCH, BATCH_PAUSE = 1000, 60  # and wants a breather now and then

_session = requests.Session()
_session.headers.update(NBALiveHTTP.headers)
_session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=WORKERS))


_lock, _next, _sent = threading.Lock(), [0.0], [0]


def _pace():
    with _lock:
        now = time.monotonic()
        start = max(now, _next[0])
        _sent[0] += 1
        _next[0] = start + (BATCH_PAUSE if _sent[0] % BATCH == 0 else MIN_INTERVAL)
    time.sleep(start - now)


class RateLimited(requests.RequestException):
    """The CDN is refusing this client for now."""


def get_json(path, retries=6):
    """Return parsed JSON, or None when the CDN has no such file.

    A missing file is a 403 with an S3 XML body. A 403 with any other body means
    we were going too fast, so wait and retry rather than record it as missing.
    """
    for attempt in range(retries):
        _pace()
        try:
            r = _session.get(BASE + path, timeout=30)
            if r.status_code == 404 or (r.status_code == 403 and "<Error>" in r.text):
                return None
            if r.status_code in (403, 429):
                raise RateLimited(f"{r.status_code} for {path}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == retries - 1:
                raise
            if isinstance(e, RateLimited):
                print(f"asked to slow down ({e}), waiting 90 s", flush=True)
                time.sleep(90)
                _session.close()  # start again on a fresh connection
            else:
                time.sleep(2**attempt)


def candidate_ids(season):
    """Every game id a season could contain (regular, playoffs, play-in, Cup final)."""
    yy = f"{season % 100:02d}"
    ids = [f"002{yy}{n:05d}" for n in range(1, 1321 if season == 2019 else 1231)]
    for rnd, n_series in ((1, 8), (2, 4), (3, 2), (4, 1)):
        ids += [f"004{yy}00{rnd}{s}{g}" for s in range(n_series) for g in range(1, 8)]
    ids += [f"005{yy}00{a}{b}1" for a in (0, 1, 2) for b in range(4)]
    ids += [f"005{yy}{n:05d}" for n in range(1, 7)]
    ids += [f"006{yy}00001"]
    return ids


def fetch_boxscore(game_id):
    path = RAW / "box" / f"{game_id}.json.gz"
    if path.exists():
        return "cached"
    data = get_json(f"liveData/boxscore/boxscore_{game_id}.json")
    if data is None:
        return "missing"
    if data["game"]["gameStatus"] != 3:
        return "unfinished"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(data["game"], f)
    tmp.rename(path)
    return "new"


def schedule():
    """Current-season schedule as a flat list of games."""
    s = get_json("staticData/scheduleLeagueV2.json")["leagueSchedule"]
    return s["seasonYear"], [g for d in s["gameDates"] for g in d["games"]]


def sync(seasons=None):
    """Download every finished game not cached yet. Returns counts by outcome."""
    season_year, games = schedule()
    current = int(season_year[:4])
    missing_file = RAW / "missing.txt"  # past-season ids with no finished game
    known_missing = set(missing_file.read_text().split()) if missing_file.exists() else set()
    ids = []
    for season in seasons or range(FIRST_SEASON, current + 1):
        if season == current:
            ids += [g["gameId"] for g in games if g["gameStatus"] == 3 and g["gameId"][:3] in ("002", "004", "005", "006")]
        else:
            ids += [i for i in candidate_ids(season) if i not in known_missing]
    counts = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for game_id, outcome in zip(ids, pool.map(fetch_boxscore, ids)):
            counts[outcome] = counts.get(outcome, 0) + 1
            if outcome in ("missing", "unfinished") and int(game_id[3:5]) != current % 100:
                with missing_file.open("a") as f:
                    f.write(game_id + "\n")
    return counts


if __name__ == "__main__":
    print(sync([int(a) for a in sys.argv[1:]] or None))
