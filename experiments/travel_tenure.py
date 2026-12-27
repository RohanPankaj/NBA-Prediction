"""Do distance from home, road trips and time with the team add accuracy, for games and for player stats?

Player lines start in 2019-20, so earlier time with a team is unknown. Tenure is counted up to one season (82 games),
and is left blank for players already on a team when the data starts, until they have played that many.
Run after experiments.better_minutes and experiments.player_stats.
"""
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
import pandas as pd

from experiments.extra_factors import compare
from experiments.player_stats import SEASONS
from experiments.player_stats import compare as change
from nba_predictor import parse
from nba_predictor.coaches import attach
from nba_predictor.features import ARENAS, km, mark_neutral
from nba_predictor.fetch import RAW
from nba_predictor.player_stats import STATS, inputs, predict

FULL = 82
TRAVEL = {
    "Distance from home": ["far", "far_log"],
    "Games and days into a road trip": ["trip_games", "trip_days", "first_home"],
    "Distance traveled in the last 7 days": ["week_km"],
    "Distance and trips on back-to-backs": ["far_b2b", "trip_b2b", "week_b2b"],
}
TENURE = {
    "Players' games with the team": ["team_games", "newcomers"],
    "Players traded in this season": ["traded"],
    "Players back from last season": ["continuity"],
    "Players' games under the coach": ["coach_games"],
}
OWN = {"time with the team": ["own_games", "own_days", "own_traded", "own_coach_games"], "travel": ["far", "trip_games", "trip_days", "week_km"]}


def travel():
    """Per game and team, from the schedule alone."""
    games = mark_neutral(parse.load()[0].sort_values(["date", "game_id"]))
    log, trip, season, rows = defaultdict(list), {}, None, []
    for g in games.itertuples():
        if g.season != season:
            season, log, trip = g.season, defaultdict(list), {}
        venue = ARENAS["ORL"] if g.neutral == "bubble" else ARENAS[g.home]
        for team in (g.home, g.away):
            past, own = log[team], ARENAS[team]
            last = past[-1] if past else (g.date - pd.Timedelta(days=9), own)
            far, away = km(own, venue) / 1000, venue != own
            n, since = trip.get(team, (0, None))
            r = {"game_id": g.game_id, "team": team, "far": far, "far_log": np.log1p(far), "first_home": float(not away and n >= 3)}
            trip[team] = (n + 1, since or g.date) if away else (0, None)
            r |= {"trip_games": min(trip[team][0], 8), "trip_days": min((g.date - since).days, 14) if away and since else 0}
            stops = [x for x in past if (g.date - x[0]).days <= 7] + [(g.date, venue)]
            r["week_km"] = sum(km(a[1], b[1]) for a, b in zip([last if len(stops) == 1 else stops[0], *stops], stops)) / 1000
            b2b = (g.date - last[0]).days == 1
            r |= {"far_b2b": far * b2b, "trip_b2b": r["trip_games"] * b2b, "week_b2b": r["week_km"] * b2b}
            log[team].append((g.date, venue))
            rows.append(r)
    return pd.DataFrame(rows)


def tenure():
    """Per available player: games and days with the team, games under its coach, and whether they were traded in this season."""
    games, _, players = parse.load()
    m = pd.read_parquet(RAW / "minutes.parquet", columns=["game_id", "team", "player_id", "expected"])
    p = players[["game_id", "team", "player_id", "min"]].merge(games[["game_id", "date", "season"]], on="game_id").sort_values(["date", "game_id"], ignore_index=True)
    p["coach"] = attach(p[["team", "date"]])
    p["on"] = (p["min"] > 0).astype(int)
    start = p.date.min()
    who = p.groupby("player_id")
    p["spell"] = (p.team != who.team.shift()).groupby(p.player_id).cumsum()
    for name, key in (("own_games", ["player_id", "spell"]), ("own_coach_games", ["player_id", "coach", "team"])):
        g = p.groupby(key)
        n = g.on.cumsum() - p.on
        unknown = ((g.date.transform("min") - start).dt.days <= 30) & (n < FULL)
        p[name] = n.clip(upper=FULL).astype(float).mask(unknown)
    first = p.groupby(["player_id", "spell"]).date.transform("min")
    p["own_days"] = (p.date - first).dt.days.clip(upper=365).astype(float).mask(((first - start).dt.days <= 30) & ((p.date - first).dt.days < 365))
    began = p.groupby(["player_id", "spell"]).season.transform("first")
    before = p.groupby("player_id").season.shift().where(p.spell != p.groupby("player_id").spell.shift())
    p["own_traded"] = ((before == p.season).groupby([p.player_id, p.spell]).transform("any") & (began == p.season)).astype(float)
    last = p.loc[p.on == 1, ["player_id", "team", "season"]].drop_duplicates().assign(season=lambda t: t.season + 1, own_back=1.0)
    p = p.merge(last, on=["player_id", "team", "season"], how="left")
    p["own_back"] = p.own_back.fillna(0.0).mask(p.season == p.season.min())
    return m.merge(p.drop(columns=["min", "date", "season", "coach", "on", "spell"]), on=["game_id", "team", "player_id"])


def by_team(t):
    """Weighted by expected minutes; players whose tenure is unknown are left out."""
    cols = {"team_games": t.own_games / FULL, "newcomers": (t.own_games < 10).astype(float).mask(t.own_games.isna()),
            "traded": t.own_traded * (1 - t.own_games.fillna(FULL) / FULL), "continuity": t.own_back, "coach_games": t.own_coach_games / FULL}
    key = [t.game_id, t.team]
    return pd.DataFrame({c: (v * t.expected).groupby(key).sum(min_count=1) / t.expected.where(v.notna()).groupby(key).sum(min_count=1) for c, v in cols.items()}).reset_index()


def fit(job):
    s, season, name = job
    t = pd.read_parquet(RAW / "player_stats_tenure.parquet")
    return s, name, predict(t, s, season, columns=inputs(s) + OWN.get(name, []))


def main():
    f = pd.read_parquet(RAW / "features_known.parquet", columns=["game_id", "home", "away", "home_court", "margin", "season"])
    trips, own = travel(), tenure()
    x = trips.merge(by_team(own), on=["game_id", "team"], how="left").set_index(["game_id", "team"])
    h, a = (x.reindex(pd.MultiIndex.from_arrays([f.game_id, f[c]])).set_index(pd.Index(f.game_id)) for c in ("home", "away"))
    extra = h - a
    groups = TRAVEL | {"All travel": sum(TRAVEL.values(), [])} | TENURE | {"All time with the team": sum(TENURE.values(), [])}
    compare(extra, {"Daily blend": ([], "margin")} | {n: (c, "margin") for n, c in groups.items()})

    base = pd.read_parquet(RAW / "predictions_minutes.parquet")["current"].margin_pred
    g = f.set_index("game_id").loc[base.index]
    miss, away = (g.margin - base)[g.home_court == 1], a.far[base.index][g.home_court == 1]
    print("\nhome team against the prediction, by how far the visitors are from home")
    for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 3), (3, 5)):
        v = miss[(away >= lo) & (away < hi)]
        print(f"  {lo * 1000:.0f}-{hi * 1000:.0f} km: {len(v)} games, {v.mean():+.2f} +/- {1.96 * v.std() / len(v) ** .5:.2f} points")

    t = pd.read_parquet(RAW / "player_stats.parquet")
    t = t.merge(own.drop(columns="expected"), on=["game_id", "team", "player_id"], how="left").merge(trips[["game_id", "team", *OWN["travel"]]], on=["game_id", "team"], how="left")
    t.to_parquet(RAW / "player_stats_tenure.parquet")
    names = ["now", *OWN]
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(fit, [(s, y, n) for y in reversed(SEASONS) for s in STATS for n in names], chunksize=1)
    rng = np.random.default_rng(0)
    for s, label in STATS.items():
        p = {n: pd.concat([v for q, m, v in res if q == s and m == n]) for n in names}
        r = t.loc[p["now"].index]
        k = r.expected >= 12
        new = k & (r.own_traded == 1) & (r.own_games < 10)
        for n in OWN:
            for split, m in (("2022-23 to 2024-25", k & (r.season <= 2024)), ("later", k & (r.season > 2024)), ("first 10 games after a trade", new)):
                e, ref = ((p[c] - r[s]).abs()[m] for c in (n, "now"))
                print(f"{label}, {n}, {split}: {m.sum()} player-games, error {ref.mean():.3f} now,", change("change", e, ref, r.date[m], rng))


if __name__ == "__main__":
    main()
