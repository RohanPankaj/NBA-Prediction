"""Turn raw box scores (and the original 2009-2021 CSVs) into tidy tables."""
import gzip
import json
import re
from pathlib import Path

import pandas as pd

from .fetch import RAW

ROOT = Path(__file__).resolve().parent.parent
GAME_TYPES = {"002": "regular", "004": "playoffs", "005": "playin", "006": "cup"}
TEAM_ALIASES = {"NJN": "BKN", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC", "CHH": "CHA"}

# tidy name -> live-feed name, for stats both sources share
CORE = {
    "fgm": "fieldGoalsMade", "fga": "fieldGoalsAttempted",
    "fg3m": "threePointersMade", "fg3a": "threePointersAttempted",
    "ftm": "freeThrowsMade", "fta": "freeThrowsAttempted",
    "oreb": "reboundsOffensive", "dreb": "reboundsDefensive",
    "ast": "assists", "stl": "steals", "blk": "blocks",
    "tov": "turnovers", "pf": "foulsPersonal", "pts": "points",
}
# only in the live feed (2019-20 onwards)
EXTRA = {
    "paint": "pointsInThePaint", "fastbreak": "pointsFastBreak",
    "second_chance": "pointsSecondChance", "off_tov": "pointsFromTurnovers",
    "bench": "benchPoints", "fouls_drawn": "foulsDrawn",
}


def minutes(value):
    m = re.fullmatch(r"PT(?:(\d+)M)?(?:([\d.]+)S)?", value or "")
    return int(m[1] or 0) + float(m[2] or 0) / 60 if m else 0.0


def available(p):
    """Whether a player was available at tip-off. Box scores also call "ACTIVE" men who did not dress (DND) or were not with the team (NWT)."""
    ruled_out = (p.get("notPlayingReason") or "").startswith(("DND_", "NWT_")) and not minutes(p["statistics"].get("minutes"))
    return p["status"] == "ACTIVE" and not ruled_out


def parse_live():
    games, teams, players = [], [], []
    for path in sorted((RAW / "box").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            g = json.load(f)
        gid = g["gameId"]
        if not g["homeTeam"]["statistics"].get("fieldGoalsAttempted"):
            continue
        games.append({
            "game_id": gid, "date": g["gameEt"][:10], "season": 2000 + int(gid[3:5]),
            "type": GAME_TYPES[gid[:3]],
            "home": g["homeTeam"]["teamTricode"], "away": g["awayTeam"]["teamTricode"],
            "home_pts": g["homeTeam"]["score"], "away_pts": g["awayTeam"]["score"],
            "periods": g["period"], "arena_state": g["arena"]["arenaState"],
            "attendance": g["attendance"],
            "refs": ",".join(str(o["personId"]) for o in g["officials"] if o["assignment"].startswith("OFFICIAL")),
        })
        for side in ("homeTeam", "awayTeam"):
            t, s = g[side], g[side]["statistics"]
            row = {"game_id": gid, "team": t["teamTricode"]}
            row |= {k: s.get(v) for k, v in {**CORE, **EXTRA}.items()}
            row["pts"] = t["score"]
            row["tov"] = s.get("turnoversTotal", s["turnovers"])
            teams.append(row)
            for p in t["players"]:
                ps = p["statistics"]
                players.append({
                    "game_id": gid, "team": t["teamTricode"], "player_id": p["personId"], "name": p["name"],
                    "active": available(p), "reason": p.get("notPlayingReason"),
                    "starter": p["starter"] == "1", "position": p.get("position"), "min": minutes(ps.get("minutes")),
                    "pm": ps.get("plusMinusPoints", 0.0),
                    **{k: ps.get(v, 0) for k, v in CORE.items()},
                })
    return pd.DataFrame(games), pd.DataFrame(teams), pd.DataFrame(players)


def parse_legacy(before_season):
    """Team logs from the original project's data/ folder."""
    df = pd.concat([pd.read_csv(p, index_col=0, dtype={"GAME_ID": str}) for p in sorted((ROOT / "data").glob("*.csv"))])
    df = df[df.GAME_ID.notna() & (df.SEASON_YEAR != "SEASON_YEAR")]
    df["season"] = df.SEASON_YEAR.str[:4].astype(int)
    df = df[df.season < before_season].drop_duplicates(["GAME_ID", "TEAM_ID"])
    df["game_id"] = df.GAME_ID.str.zfill(10)
    df["team"] = df.TEAM_ABBREVIATION.replace(TEAM_ALIASES)
    teams = df[["game_id", "team"]].copy()
    for k in CORE:
        teams[k] = pd.to_numeric(df[k.upper()])
    df["pts"], df["min"] = teams.pts, pd.to_numeric(df.MIN)
    h, a = df[df.MATCHUP.str.contains("vs")], df[df.MATCHUP.str.contains("@")]
    m = h.merge(a, on="game_id", suffixes=("", "_a"))
    games = pd.DataFrame({
        "game_id": m.game_id, "date": m.GAME_DATE.str[:10], "season": m.season,
        "type": m.game_id.str[:3].map(GAME_TYPES), "home": m.team, "away": m.team_a,
        "home_pts": m.pts.astype(int), "away_pts": m.pts_a.astype(int),
        "periods": 4 + ((m["min"] - 48) / 5).round().clip(0).astype(int),
    })
    return games, teams[teams.game_id.isin(games.game_id)]


def load():
    games, teams, players = parse_live()
    lg, lt = parse_legacy(2021)
    # the live feed is missing some 2019-20 games; the CSVs have them
    lg = lg[~lg.game_id.isin(games.game_id)]
    lt = lt[lt.game_id.isin(lg.game_id)]
    games = pd.concat([lg, games], ignore_index=True)
    games["date"] = pd.to_datetime(games.date)
    games = games.sort_values(["date", "game_id"], ignore_index=True)
    teams = pd.concat([lt, teams], ignore_index=True)
    return games, teams, players
