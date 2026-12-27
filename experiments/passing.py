"""Do passes, touches and time on the ball add to the player and game predictions?

Uses raw/tracking/player_passing.parquet, one row per player and game from nba_predictor.tracking, always from earlier games.
Weights are fitted on the first part of the games covered and scored on the rest. Run after experiments.player_stats and experiments.combined.
"""
import numpy as np
import pandas as pd

from nba_predictor.fetch import RAW

COUNTS = ["PASSES_MADE", "PASSES_RECEIVED", "AST", "POTENTIAL_AST", "SECONDARY_AST", "TOUCHES", "TIME_OF_POSS", "PAINT_TOUCHES", "ELBOW_TOUCHES", "POST_TOUCHES"]
PRIOR = 120  # minutes
SETS = {"potential assists": ["POTENTIAL_AST"], "passes and touches": ["PASSES_MADE", "PASSES_RECEIVED", "TOUCHES"],
        "time on the ball": ["TIME_OF_POSS"], "all passing data": COUNTS}


def ridge(x, y, train, penalty):
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
    z = (x - mu) / sd
    b = np.linalg.solve(z[train].T @ z[train] + penalty * np.eye(z.shape[1]), z[train].T @ (y[train] - y[train].mean()))
    return z @ b + y[train].mean()


def main():
    t = pd.read_parquet(RAW / "tracking" / "player_passing.parquet").rename(columns={"GAME_ID": "game_id", "PLAYER_ID": "player_id", "TEAM_ABBREVIATION": "team"})
    t["date"] = pd.to_datetime(t.GAME_DATE)
    t = t.sort_values(["date", "game_id"], ignore_index=True)
    rng, who = np.random.default_rng(0), t.groupby("player_id")
    t["n"] = who.cumcount()
    odd, even = (t[t.n % 2 == k].groupby("player_id")[[*COUNTS, "MIN"]].sum() for k in (0, 1))
    k = odd.index.intersection(even.index)
    k = k[(odd.MIN[k] > 200) & (even.MIN[k] > 200)]
    print(f"how well a player's odd games match the even ones, per minute ({len(k)} players):",
          {c: round(np.corrcoef(odd[c][k] / odd.MIN[k], even[c][k] / even.MIN[k])[0, 1], 2) for c in COUNTS})
    minutes = who.MIN.transform(lambda s: s.shift().cumsum()).fillna(0)
    for c in COUNTS:
        so_far = who[c].transform(lambda s: s.shift().cumsum()).fillna(0)
        t[c + "_rate"] = (so_far + PRIOR * t[c].sum() / t.MIN.sum()) / (minutes + PRIOR)
    p = pd.read_parquet(RAW / "player_stats_predicted.parquet")
    p = p.merge(t[["game_id", "player_id", "n", *[c + "_rate" for c in COUNTS]]], on=["game_id", "player_id"])
    p = p[(p.n >= 5) & (p.expected >= 12)].sort_values(["date", "game_id"], ignore_index=True)
    train = (p.date < "2025-12-10").to_numpy()
    print(f"player-games: {train.sum()} to fit, {(~train).sum()} to score")
    days = p.date[~train].to_numpy()
    for s, label in (("ast", "assists"), ("pts", "points"), ("reb", "rebounds")):
        miss = (p[s] - p[f"{s}_model"]).to_numpy()
        base = ridge(p[["model_minutes", f"{s}_model"]].to_numpy(), miss, train, 300)
        ref = np.abs(miss - base)[~train]
        for name, cols in SETS.items():
            x = np.column_stack([p.model_minutes, p[f"{s}_model"], *[p[c + "_rate"] * p.model_minutes for c in cols]])
            d = pd.Series(np.abs(miss - ridge(x, miss, train, 300))[~train] - ref).groupby(days).agg(["sum", "count"]).to_numpy()
            b = d[rng.integers(0, len(d), (3000, len(d)))].sum(1)
            lo, hi = np.quantile(b[:, 0] / b[:, 1], [.025, .975])
            print(f"  {label:9s} + {name:20s} miss {ref.mean():.3f}, change {d[:, 0].sum() / d[:, 1].sum():+.4f} ({lo:+.4f} to {hi:+.4f})")

    # teams: how the ball usually moves among tonight's players, and how much of the usual passing is missing
    m = pd.read_parquet(RAW / "minutes_predicted.parquet", columns=["game_id", "team", "player_id", "date", "role + situation + coach"]).rename(columns={"role + situation + coach": "minutes"})
    m = m[m.game_id.isin(t.game_id)]
    latest = t[["date", "player_id", *[c + "_rate" for c in COUNTS]]]
    m = pd.merge_asof(m.sort_values("date"), latest.sort_values("date"), on="date", by="player_id").dropna()
    for c in ("PASSES_MADE", "TOUCHES", "TIME_OF_POSS", "POTENTIAL_AST"):
        m[c] = m[c + "_rate"] * m.minutes
    g = m.groupby(["game_id", "team"])
    team = g[["PASSES_MADE", "TOUCHES", "TIME_OF_POSS", "POTENTIAL_AST"]].sum()
    for c in ("PASSES_MADE", "TIME_OF_POSS"):
        team[c + " held by few"] = g[c].agg(lambda v: ((v / v.sum()) ** 2).sum())
    f = pd.read_parquet(RAW / "player_games_known.parquet", columns=["game_id", "home", "away", "margin", "date"]).set_index("game_id")
    daily = pd.read_parquet(RAW / "predictions_combined.parquet")["no starters"].margin
    f = f[f.index.isin(m.game_id) & (f.date >= "2025-11-05")]
    h, a = (team.reindex(pd.MultiIndex.from_arrays([f.index, f[c]])).to_numpy() for c in ("home", "away"))
    miss = (f.margin - daily[f.index]).to_numpy()
    print(f"\nwhat the daily model still misses, against each team number (home minus away), {len(f)} games; luck alone gives up to +/- {1.96 / len(f) ** .5:.3f}")
    for i, c in enumerate(team):
        k = ~np.isnan(h[:, i] - a[:, i])
        print(f"  {c:32s} {np.corrcoef((h - a)[k, i], miss[k])[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
