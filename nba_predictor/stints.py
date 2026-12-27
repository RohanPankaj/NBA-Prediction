"""Who was on the floor together, rebuilt from the NBA's play-by-play feed.

Each finished game becomes a list of stints: a stretch with the same ten players,
its length and the points each side scored. Only the stints are kept on disk.
"""
import gzip
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from . import fetch
from .fetch import RAW
from .parse import minutes


def seconds_left(clock):
    m = re.fullmatch(r"PT(\d+)M([\d.]+)S", clock)
    return int(m[1]) * 60 + float(m[2])


def build(actions, box):
    """Return (stints, error): error is the mean absolute gap to box-score minutes per player."""
    sides = [box["homeTeam"], box["awayTeam"]]
    team_of = {p["personId"]: i for i, t in enumerate(sides) for p in t["players"]}
    ids = [t["teamId"] for t in sides]
    floor = [{p["personId"] for p in t["players"] if p["starter"] == "1"} for t in sides]
    stints, played = [], {}
    score, start_score, start = [0, 0], [0, 0], 0.0

    def close(now):
        nonlocal start, start_score
        if now > start:
            stints.append([now - start, sorted(floor[0]), sorted(floor[1]), score[0] - start_score[0], score[1] - start_score[1]])
            for p in floor[0] | floor[1]:
                played[p] = played.get(p, 0) + now - start
            start, start_score = now, score.copy()  # points scored while the clock is stopped go to the next stretch

    offset, period = 0.0, 1
    for a in sorted(actions, key=lambda a: a["orderNumber"]):
        if a["period"] != period:
            offset += 720 if period <= 4 else 300
            period = a["period"]
        now = offset + (720 if period <= 4 else 300) - seconds_left(a["clock"])
        if a["actionType"] == "substitution" and a.get("personId") in team_of:
            close(max(now, start))
            side = ids.index(a["teamId"]) if a.get("teamId") in ids else team_of[a["personId"]]
            (floor[side].add if a["subType"] == "in" else floor[side].discard)(a["personId"])
        if a.get("scoreHome") not in (None, ""):
            score = [int(a["scoreHome"]), int(a["scoreAway"])]
    close(offset + (720 if period <= 4 else 300))
    truth = {p["personId"]: minutes(p["statistics"].get("minutes")) for t in sides for p in t["players"]}
    seen = [p for p in truth if truth[p] or p in played]
    error = sum(abs(truth[p] - played.get(p, 0) / 60) for p in seen) / max(len(seen), 1)
    return stints, error


def fetch_stints(game_id):
    path = RAW / "stints" / f"{game_id}.json.gz"
    if path.exists():
        return "cached"
    data = fetch.get_json(f"liveData/playbyplay/playbyplay_{game_id}.json")
    if data is None:
        return "missing"
    with gzip.open(RAW / "box" / f"{game_id}.json.gz", "rt") as f:
        box = json.load(f)
    try:
        stints, error = build(data["game"]["actions"], box)
    except (KeyError, TypeError, ValueError) as e:
        print(game_id, repr(e), flush=True)
        return "unreadable"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump({"error": round(error, 3), "stints": stints}, f)
    tmp.rename(path)
    return "new"


def sync(limit=None):
    fetch.MIN_INTERVAL = 0.45  # these files are ten times larger than box scores, so go slower
    ids = sorted((p.name[:10] for p in (RAW / "box").glob("*.json.gz")), key=lambda i: i[3:], reverse=True)
    ids = [i for i in ids if not (RAW / "stints" / f"{i}.json.gz").exists()][:limit]
    counts = {}
    with ThreadPoolExecutor(fetch.WORKERS) as pool:
        for r in pool.map(fetch_stints, ids):
            counts[r] = counts.get(r, 0) + 1
    return counts


if __name__ == "__main__":
    print(sync(int(sys.argv[1]) if len(sys.argv) > 1 else None))
