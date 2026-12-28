"""Does the map of who passes to whom help, above all when a usual passer or target is missing?

Uses raw/tracking/pass_pairs.parquet: passes between each pair of teammates, in blocks of ten game days. A game only ever sees
blocks that ended before it. Weights are fitted on the first part of the games and scored on the rest. Run after experiments.passing.
"""
import numpy as np
import pandas as pd

from experiments.passing import ridge
from nba_predictor.fetch import RAW

CUT = "2025-12-10"


def main():
    e = pd.read_parquet(RAW / "tracking" / "pass_pairs.parquet")
    names = pd.read_parquet(RAW / "tracking" / "player_passing.parquet").drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_ABBREVIATION
    e["team"], e["end"] = e.TEAM_ID.map(names), pd.to_datetime(e.LAST_DATE)
    p = pd.read_parquet(RAW / "player_stats_predicted.parquet")
    m = pd.read_parquet(RAW / "minutes_predicted.parquet", columns=["game_id", "team", "player_id", "date", "expected", "role + situation + coach"]).rename(columns={"role + situation + coach": "minutes"})
    m = m[(m.date > e.end.min()) & (m.date <= e.end.max() + pd.Timedelta(days=1))]

    # do links repeat? the share of a passer's passes that go to each teammate, early blocks against later ones
    blocks = sorted(e.end.unique())
    half = [e[e.end.isin(b)].groupby(["team", "PASSER_ID", "RECEIVER_ID"]).PASSES.sum() for b in (blocks[::2], blocks[1::2])]
    both = pd.concat(half, axis=1, keys=["a", "b"]).dropna()
    both = both[both.groupby(level=[0, 1]).transform("sum").min(axis=1) > 200]
    share = both / both.groupby(level=[0, 1]).transform("sum")
    even = share.groupby(level=[0, 1]).a.transform("mean")
    print(f"share of a passer's passes to each teammate, odd against even blocks: {np.corrcoef(share.a - even, share.b - even)[0, 1]:+.2f} ({len(share)} links)")

    players, teams, cache = [], [], {}
    for (g, team), t in m.groupby(["game_id", "team"]):
        date = t.date.iloc[0]
        key = team, sum(b < date for b in blocks)
        if key not in cache:
            x = e[(e.team == team) & (e.end < date)]
            cache[key] = x.groupby(["PASSER_ID", "RECEIVER_ID"])[["PASSES", "AST"]].sum()
        x = cache[key]
        if x.empty or x.PASSES.sum() < 1500:
            continue
        tonight = dict(zip(t.player_id, t.minutes))
        passer, target = x.index.get_level_values(0), x.index.get_level_values(1)
        n, ast = x.PASSES.to_numpy(float), x.AST.to_numpy(float)
        here_from, here_to = passer.isin(tonight), target.isin(tonight)
        ends = ast + .08 * 20 * n / (n + 20)  # assists on this link, with a little weight for every pass
        rows = pd.DataFrame({"passer": passer, "target": target, "n": n, "ends": ends, "from": here_from, "to": here_to})
        out, into = rows.groupby("passer"), rows.groupby("target")
        for q in tonight:
            a = out.get_group(q) if q in out.groups else None
            b = into.get_group(q) if q in into.groups else None
            players.append({"game_id": g, "player_id": q,
                            "targets missing": 0 if a is None else 1 - a.ends[a.to].sum() / a.ends.sum(),
                            "finish of targets": 0 if a is None else (a.ends[a.to].sum() + 3) / (a.n[a.to].sum() + 40) - 3 / 40,
                            "passers missing": 0 if b is None else 1 - b.ends[b["from"]].sum() / b.ends.sum(),
                            "known": float(a is not None and b is not None)})
        sent = rows.groupby("passer").n.sum() / n.sum()
        # how central each player is: where the ball ends up when it keeps following the usual passes
        ids = sorted(set(passer) | set(target))
        at = {q: i for i, q in enumerate(ids)}
        w = np.zeros((len(ids), len(ids)))
        np.add.at(w, ([at[q] for q in passer], [at[q] for q in target]), n)
        w = .9 * w / np.maximum(w.sum(1, keepdims=True), 1) + .1 / len(ids)
        v = np.ones(len(ids)) / len(ids)
        for _ in range(50):
            v = v @ w
            v /= v.sum()
        gone = np.array([q not in tonight for q in ids])
        teams.append({"game_id": g, "team": team, "usual links available": n[here_from & here_to].sum() / n.sum(), "usual assists available": ends[here_from & here_to].sum() / ends.sum(),
                      "hub missing": v[gone].max(initial=0), "ball in few hands": (sent ** 2).sum(), "assists per pass": ast.sum() / n.sum()})
    rng = np.random.default_rng(0)
    players = p.merge(pd.DataFrame(players), on=["game_id", "player_id"])
    players = players[(players.expected >= 12) & (players.known == 1)].sort_values(["date", "game_id"], ignore_index=True)
    train = (players.date < CUT).to_numpy()
    print(f"\nplayer-games: {train.sum()} to fit, {(~train).sum()} to score")
    for s, label, cols in (("ast", "assists", ["targets missing", "finish of targets"]), ("pts", "points", ["passers missing", "targets missing"])):
        miss = (players[s] - players[f"{s}_model"]).to_numpy()
        base = players[["model_minutes", f"{s}_model"]].to_numpy()
        x = np.column_stack([base, *[players[c] * players[f"{s}_model"] for c in cols]])
        a, b = (np.abs(miss - ridge(z, miss, train, 300)) for z in (base, x))
        rows = {"all": ~train, "a quarter or more of his usual partners missing": ~train & (players[cols[0]] >= .25).to_numpy()}
        for name, k in rows.items():
            d = pd.Series((b - a)[k]).groupby(players.date[k].to_numpy()).agg(["sum", "count"]).to_numpy()
            r = d[rng.integers(0, len(d), (3000, len(d)))].sum(1)
            lo, hi = np.quantile(r[:, 0] / r[:, 1], [.025, .975])
            print(f"  {label:8s} {name:48s} n {k.sum():5d} miss {a[k].mean():.3f}, change {(b - a)[k].mean():+.4f} ({lo:+.4f} to {hi:+.4f}), usual miss {miss[k].mean():+.2f}")

    t = pd.DataFrame(teams).set_index(["game_id", "team"])
    f = pd.read_parquet(RAW / "player_games_known.parquet", columns=["game_id", "home", "away", "margin", "date"]).set_index("game_id")
    daily = pd.read_parquet(RAW / "predictions_combined.parquet")["no starters"].margin
    f = f[f.index.isin(t.index.get_level_values(0))]
    h, a = (t.reindex(pd.MultiIndex.from_arrays([f.index, f[c]])).to_numpy() for c in ("home", "away"))
    k = ~np.isnan(h - a).any(1)
    miss = (f.margin - daily[f.index]).to_numpy()
    print(f"\nwhat the daily model still misses, against each team number (home minus away), {k.sum()} games; luck alone gives up to +/- {1.96 / k.sum() ** .5:.3f}")
    for i, c in enumerate(t):
        print(f"  {c:26s} {np.corrcoef((h - a)[k, i], miss[k])[0, 1]:+.3f}")
    early = (f.date < CUT).to_numpy()[k]
    fix = ridge((h - a)[k], miss[k], early, 100)
    d = (miss[k] - fix)[~early] ** 2 - miss[k][~early] ** 2
    print(f"all of them together, fitted before {CUT}: squared miss {d.mean():+.2f} (+/- {1.96 * d.std() / len(d) ** .5:.2f}) of {(miss[k][~early] ** 2).mean():.0f}, on {len(d)} later games")


if __name__ == "__main__":
    main()
