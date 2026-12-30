"""Predict the scores of a day's NBA games.

    python -m nba_predictor.predict                       # today, US Eastern time
    python -m nba_predictor.predict --date 2026-12-28 --out-file predictions.json
    python -m nba_predictor.predict --injuries injuries.json

Who plays is uncertain until the lineups are out, so each game is predicted with many likely
lineups and averaged. They are drawn from each player's chance of playing, which depends on his
status on the NBA's official injury report, his recent absences and the schedule.
Once a team's starting lineup is confirmed, about 30 minutes before tip-off, its
starters are used and its inactive list is added to the absences.
Each game also lists the points, rebounds and assists expected from every player likely to
play 10 minutes or more, with a range that should hold about 8 times in 10.
``injuries.json`` replaces the list for the teams it names: {"DEN": ["Nikola Jokic"]}.
"""
import argparse
import json
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import expit

from . import availability, features, fetch, injuries, lineups, minutes, parse, player_stats, rotations
from .evaluate import scoring_shift
from .models import MODELS, PLAYER_ERA, Data
from .player_models import PLAYER_MODELS, PlayerData
from .players import build_players

DRAWS = 24  # likely lineups to average over
BLEND = json.loads((parse.ROOT / "nba_predictor" / "blend.json").read_text())


def plain(name):
    """Letters only, without accents or suffixes; the injury report runs words together."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"(jr|sr|iii|ii|iv)$", "", re.sub(r"[^a-z]", "", name))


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
    """Player ids for the names on the report: {team: {player_id: status}}, and the names nobody matched."""
    latest = players.drop_duplicates(["player_id"], keep="last")
    ids = {(r.team, plain(r.name)): r.player_id for r in latest[["team", "name", "player_id"]].itertuples(index=False)}
    report, unmatched = {}, []
    for team, names in listed.items():
        report[team] = {}
        for n, status in names.items():
            pid = ids.get((team, plain(n)))
            if pid is None:
                unmatched.append(f"{team} {n}")
            else:
                report[team][pid] = status
    return report, unmatched


def likely_lineups(todo, chance):
    """Copies of the upcoming games, each with its own draw of who sits out: (games, {(game_id, team): {player_id: 1}})."""
    copies = pd.concat([todo.assign(copy_of=todo.game_id, game_id=todo.game_id + f"-{k:02d}") for k in range(DRAWS)], ignore_index=True)
    sits = {}
    for i, ((game, team), men) in enumerate(sorted(chance.items())):
        for k, plays in enumerate(availability.drawn(list(men.values()), DRAWS, seed=i)):
            sits[f"{game}-{k:02d}", team] = {q: 1.0 for q, on in zip(men, plays) if not on}
    return copies, sits


def player_lines(games, teams, players, report, starters):
    """Expected stats, if they play, of everyone available in the games without a score: game -> team -> players by minutes."""
    m, missing, f = rotations.table(games, teams, players, report, starters)
    now = m.season.max()
    # the stat models learn from past seasons' minutes as they would have been predicted at the time, before the starters were known
    past = m.assign(starting=np.nan)
    m["model_minutes"] = pd.concat([*(rotations.trees(past, s) for s in range(minutes.FIRST_TRAINED, now)), rotations.predict(m, missing, now)])
    t = player_stats.table(games, players, m[m.season >= minutes.FIRST_TRAINED], f)
    todo = t.game_id.isin(games.game_id[games.home_pts.isna()])
    season = t.season[todo].iloc[0]
    got = {(s, q): player_stats.predict(t, s, season, q) for s in player_stats.STATS for q in (None, .1, .9)}
    out = {}
    for i, r in t[todo & (t.model_minutes >= 10)].sort_values("model_minutes", ascending=False).iterrows():
        line = {"name": r["name"], "minutes": round(float(r.model_minutes), 1)}
        for s, label in player_stats.STATS.items():
            line[label] = round(float(got[s, None][i]), 1)
            line[f"{label}_range"] = [round(float(got[s, q][i])) for q in (.1, .9)]
        out.setdefault(r.game_id, {}).setdefault(r.team, []).append(line)
    return out


def predict(date, absences=None, confirmed=None, with_players=True):
    games, teams, players = parse.load()
    games = games[games.date < date]
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    todo = upcoming(date)
    if todo.empty:
        return []
    order = games.reset_index().set_index("game_id")["index"]
    players = players.assign(o=players.game_id.map(order)).sort_values("o", kind="stable")
    statuses, unmatched = match_injuries(absences or {}, players)
    if unmatched:
        print(f"on the report but without any NBA game for that team since 2019: {unmatched}")
    confirmed = confirmed or {}
    tip = todo.set_index("game_id").tipoff_utc
    todo = todo.drop(columns="tipoff_utc").assign(home_pts=np.nan, away_pts=np.nan)
    every = pd.concat([games, todo], ignore_index=True)
    chance = availability.chances(every, players, statuses)
    report = {team: {q: 1.0 for q, status in men.items() if status in injuries.OUT} for team, men in statuses.items()}
    for team, (starters, inactive) in confirmed.items():
        # a player can be ruled out and still be on the active list, so keep the injury report's names too
        report[team] = {pid: 1.0 for pid in {*report.get(team, ()), *inactive} - starters}
        for (_, t), men in chance.items():
            if t == team:
                men |= {q: float(q not in report[team]) for q in men}
    copies, sits = likely_lineups(todo, chance)
    f, expected, nodes, edges = build_players(pd.concat([games, copies], ignore_index=True), teams, players, report=sits,
                                              starters={team: ids for team, (ids, _) in confirmed.items()})
    d = Data.make(f, teams, expected)
    te = f.game_id.isin(copies.game_id).to_numpy()
    tr = f.margin.notna().to_numpy()
    recent = (f.season >= PLAYER_ERA).to_numpy()
    graph = PlayerData(f[recent].reset_index(drop=True), nodes[recent], edges[recent])

    def run(name, fit, on):
        if name in PLAYER_MODELS:
            return PLAYER_MODELS[name](graph, fit[recent], on[recent])
        return MODELS[name](d, fit, on)

    each = {n: run(n, tr, te)[0] for n in BLEND["margin"]}
    margin = sum(w * each[n] for n, w in BLEND["margin"].items())
    # Totals come from models trained on earlier seasons, moved by how far this season has run above or below them.
    season = (f.season == todo.season.iloc[0]).to_numpy()
    totals = {n: run(n, tr & ~season, season)[1] for n in BLEND["total"]}
    blended = BLEND["total_mean"] + sum(w * (totals[n] - BLEND["total_mean"]) for n, w in BLEND["total"].items())

    def shifted(t):
        return (t + scoring_shift(f.date[season], f.total[season] - t))[te[season]]

    player = next(n for n in BLEND["margin"] if n in PLAYER_MODELS)
    total, player_margin, player_total = shifted(blended), each[player], shifted(totals[player])
    lines = market_lines()
    usual = {q: p.min for q, p in features.build.replay.players.items() if p.min >= 15}
    names = players.drop_duplicates("player_id", keep="last").set_index("player_id").name
    stat_lines = player_lines(every, teams, players, report, {t: ids for t, (ids, _) in confirmed.items()}) if with_players else {}
    copy_of = f.game_id[te].map(copies.set_index("game_id").copy_of).to_numpy()
    average = lambda v: pd.Series(np.asarray(v, float)).groupby(copy_of).mean()
    margin, total, player_margin, player_total = map(average, (margin, total, player_margin, player_total))
    each = {n: average(m) for n, m in each.items()}
    out = []
    for g in todo.itertuples():
        i = g.game_id
        men = {team: {names[q]: round(float(c), 2) for q, c in chance.get((i, team), {}).items() if q in usual} for team in (g.home, g.away)}
        out.append({
            "game_id": g.game_id, "date": date, "tipoff_utc": tip[g.game_id], "home": g.home, "away": g.away,
            "home_score": round((total[i] + margin[i]) / 2, 1), "away_score": round((total[i] - margin[i]) / 2, 1),
            "home_win_probability": round(float(expit(margin[i] / BLEND["scale"])), 3),
            "players_only": {
                "home_score": round((player_total[i] + player_margin[i]) / 2, 1),
                "away_score": round((player_total[i] - player_margin[i]) / 2, 1),
                "home_win_probability": round(float(expit(player_margin[i] / BLEND["player_scale"])), 3),
            },
            "margin_range_across_models": [round(float(min(m[i] for m in each.values())), 1), round(float(max(m[i] for m in each.values())), 1)],
            "lineups_confirmed": [t for t in (g.home, g.away) if t in confirmed],
            "likely_out": {team: [n for n, c in m.items() if c < .5] for team, m in men.items()},
            "uncertain": {team: {n: c for n, c in m.items() if .1 <= c <= .9} for team, m in men.items()},  # chance of playing
            "players": stat_lines.get(g.game_id, {}),
            **lines.get(g.game_id, {}),
        })
    return sorted(out, key=lambda r: r["tipoff_utc"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
    ap.add_argument("--injuries", help="JSON file of players ruled out, by team, to use instead of the official report")
    ap.add_argument("--out-file")
    ap.add_argument("--no-sync", action="store_true", help="skip downloading new results first")
    ap.add_argument("--no-players", action="store_true", help="skip the points, rebounds and assists of each player")
    a = ap.parse_args()
    if not a.no_sync:
        print("download:", fetch.sync())
    published, absences, pending = injuries.official(a.date)
    print(f"injury report: {published:%b %d %I:%M %p} ET, not submitted: {', '.join(pending) or 'none'}" if published
          else "no official injury report found, going by recent absences")
    if a.injuries:
        with open(a.injuries) as fh:
            absences |= {team: dict.fromkeys(names, "Out") for team, names in json.load(fh).items()}
    confirmed = lineups.confirmed(a.date)
    print(f"starting lineups confirmed: {', '.join(sorted(confirmed)) or 'none yet'}")
    preds = predict(a.date, absences, confirmed, not a.no_players)
    for p in preds:
        fav, prob = (p["home"], p["home_win_probability"]) if p["home_win_probability"] >= 0.5 else (p["away"], 1 - p["home_win_probability"])
        line = f"{p['away']} {p['away_score']:.0f} @ {p['home']} {p['home_score']:.0f}   {fav} {prob:.0%}"
        solo = p["players_only"]["home_win_probability"]
        line += f"   (players only: {fav} {solo if fav == p['home'] else 1 - solo:.0%})"
        if p.get("market_home_win") is not None:
            line += f"   (market: {p['home']} {p['market_home_win']:.0%})"
        print(line)
        for team, stats in p["players"].items():
            print(f"    {team}: " + ", ".join(f"{x['name']} {x['points']:.0f}/{x['rebounds']:.0f}/{x['assists']:.0f}" for x in stats[:5]))
    if a.out_file:
        with open(a.out_file, "w") as fh:
            json.dump(preds, fh, indent=1)


if __name__ == "__main__":
    main()
