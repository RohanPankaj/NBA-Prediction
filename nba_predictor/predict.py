"""Predict the scores of a day's NBA games.

    python -m nba_predictor.predict                       # today, US Eastern time
    python -m nba_predictor.predict --date 2026-12-28 --out-file predictions.json
    python -m nba_predictor.predict --injuries injuries.json

``injuries.json`` maps team codes to players ruled out: {"DEN": ["Nikola Jokic"]}. A
listed team uses that list alone. For other teams, whoever was inactive last game is
assumed to be out again.
"""
import argparse
import json
import unicodedata
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import expit

from . import features, fetch, parse
from .models import MODELS, Data

BLEND = json.loads((parse.ROOT / "nba_predictor" / "blend.json").read_text())


def plain(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(w for w in name.replace(".", "").replace("'", "").split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def market_lines():
    """Median spread and moneyline probability across the books in the NBA's odds feed."""
    out = {}
    for g in (fetch.get_json("liveData/odds/odds_todaysGames.json") or {"games": []})["games"]:
        spreads, probs = [], []
        for m in g["markets"]:
            for b in m["books"]:
                o = {x["type"]: x for x in b["outcomes"]}
                if m["name"] == "spread" and o.get("home", {}).get("spread"):
                    spreads.append(-float(o["home"]["spread"]))
                if m["name"] == "2way" and {"home", "away"} <= o.keys():
                    h, a = 1 / float(o["home"]["odds"]), 1 / float(o["away"]["odds"])
                    probs.append(h / (h + a))
        out[g["gameId"]] = {
            "market_margin": float(np.median(spreads)) if spreads else None,
            "market_home_win": float(np.median(probs)) if probs else None,
        }
    return out


def upcoming(date):
    season_year, sched = fetch.schedule()
    rows = [{
        "game_id": g["gameId"], "date": pd.Timestamp(date), "season": int(season_year[:4]),
        "type": parse.GAME_TYPES[g["gameId"][:3]], "home": g["homeTeam"]["teamTricode"], "away": g["awayTeam"]["teamTricode"],
        "tipoff_utc": g["gameDateTimeUTC"],
    } for g in sched if g["gameDateEst"][:10] == date and g["gameId"][:3] in parse.GAME_TYPES]
    return pd.DataFrame(rows)


def match_injuries(listed, players):
    latest = players.drop_duplicates(["player_id"], keep="last")
    ids = {(r.team, plain(r.name)): r.player_id for r in latest[["team", "name", "player_id"]].itertuples(index=False)}
    report, unmatched = {}, []
    for team, names in listed.items():
        report[team] = {}
        for n in names:
            pid = ids.get((team, plain(n)))
            if pid is None:
                unmatched.append(f"{team} {n}")
            else:
                report[team][pid] = 1.0
    return report, unmatched


def predict(date, injuries=None):
    games, teams, players = parse.load()
    games = games[games.date < date]
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    todo = upcoming(date)
    if todo.empty:
        return []
    order = games.reset_index().set_index("game_id")["index"]
    players = players.assign(o=players.game_id.map(order)).sort_values("o", kind="stable")
    report, unmatched = match_injuries(injuries or {}, players)
    if unmatched:
        warnings.warn(f"Not matched to a player: {unmatched}")
    f, lineups = features.build(pd.concat([games, todo.drop(columns="tipoff_utc")], ignore_index=True), teams, players, report=report)
    d = Data.make(f, teams, lineups)
    te = f.game_id.isin(todo.game_id).to_numpy()
    tr = f.margin.notna().to_numpy()
    margin, total = np.zeros(te.sum()), np.full(te.sum(), BLEND["total_mean"])
    each = {}
    for name in BLEND["margin"]:
        m, t = MODELS[name](d, tr, te)
        each[name] = m
        margin += BLEND["margin"][name] * m
        total += BLEND["total"][name] * (t - BLEND["total_mean"])
    lines = market_lines()
    tip = todo.set_index("game_id").tipoff_utc
    roster = features.build.replay.teams
    names = players.drop_duplicates("player_id", keep="last").set_index("player_id").name
    out = []
    for i, g in enumerate(f[te].itertuples()):
        def missing(team):
            ids = report[team] if team in report else [p for p, o in roster[team].roster.items() if o]
            q = features.build.replay.players
            return [names[p] for p in ids if p in q and q[p].min >= 15]
        out.append({
            "game_id": g.game_id, "date": date, "tipoff_utc": tip[g.game_id], "home": g.home, "away": g.away,
            "home_score": round((total[i] + margin[i]) / 2, 1), "away_score": round((total[i] - margin[i]) / 2, 1),
            "home_win_probability": round(float(expit(margin[i] / BLEND["scale"])), 3),
            "margin_range_across_models": [round(float(min(m[i] for m in each.values())), 1), round(float(max(m[i] for m in each.values())), 1)],
            "assumed_out": {g.home: missing(g.home), g.away: missing(g.away)},
            **lines.get(g.game_id, {}),
        })
    return sorted(out, key=lambda r: r["tipoff_utc"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    ap.add_argument("--injuries", help="JSON file of players ruled out, by team")
    ap.add_argument("--out-file")
    ap.add_argument("--no-sync", action="store_true", help="skip downloading new results first")
    a = ap.parse_args()
    if not a.no_sync:
        print("download:", fetch.sync())
    injuries = None
    if a.injuries:
        with open(a.injuries) as fh:
            injuries = json.load(fh)
    preds = predict(a.date, injuries)
    for p in preds:
        fav, prob = (p["home"], p["home_win_probability"]) if p["home_win_probability"] >= 0.5 else (p["away"], 1 - p["home_win_probability"])
        line = f"{p['away']} {p['away_score']:.0f} @ {p['home']} {p['home_score']:.0f}   {fav} {prob:.0%}"
        if p.get("market_home_win") is not None:
            line += f"   (market: {p['home']} {p['market_home_win']:.0%})"
        print(line)
    if a.out_file:
        with open(a.out_file, "w") as fh:
            json.dump(preds, fh, indent=1)


if __name__ == "__main__":
    main()
