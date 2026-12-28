"""Do open and wide-open shots say more about a team's next games than the box score does?

Uses raw/tracking/team_open_shots.parquet, one row per team and game from nba_predictor.tracking. Run after experiments.combined.
"""
import numpy as np
import pandas as pd

from nba_predictor import parse
from nba_predictor.fetch import RAW

KINDS = ["OPEN_FG2", "WIDE_OPEN_FG2", "OTHER_FG2", "OPEN_FG3", "WIDE_OPEN_FG3", "OTHER_FG3"]


def table():
    t = pd.read_parquet(RAW / "tracking" / "team_open_shots.parquet").rename(columns={"GAME_ID": "game_id", "TEAM_ABBREVIATION": "team"})
    games, teams, _ = parse.load()
    box = teams[["game_id", "team", "fgm", "fga", "fg3m", "fg3a", "fta", "tov", "oreb", "pts"]]
    t = t.merge(box, on=["game_id", "team"], validate="1:1").merge(games[["game_id", "date", "home", "away"]], on="game_id")
    for x in "MA":
        c = x.lower()
        t["OTHER_FG3" + x] = t["fg3" + c] - t["OPEN_FG3" + x] - t["WIDE_OPEN_FG3" + x]
        t["OTHER_FG2" + x] = t["fg" + c] - t["fg3" + c] - t["OPEN_FG2" + x] - t["WIDE_OPEN_FG2" + x]
    rate = {k: t[k + "M"].sum() / t[k + "A"].sum() for k in KINDS}
    print("made, by kind of shot:", {k: round(v, 3) for k, v in rate.items()})
    worth = {k: rate[k] * (3 if "FG3" in k else 2) for k in KINDS}
    simple = {2: (t.fgm - t.fg3m).sum() / (t.fga - t.fg3a).sum() * 2, 3: t.fg3m.sum() / t.fg3a.sum() * 3}
    v = pd.DataFrame({"game_id": t.game_id, "team": t.team, "date": t.date})
    v["points per shot"] = (2 * t.fgm + t.fg3m) / t.fga
    v["shot quality with openness"] = sum(worth[k] * t[k + "A"] for k in KINDS) / t.fga
    v["shot quality, twos and threes only"] = (simple[2] * (t.fga - t.fg3a) + simple[3] * t.fg3a) / t.fga
    v["share of shots open or wide open"] = sum(t[k + "A"] for k in KINDS if "OTHER" not in k) / t.fga
    v["wide-open threes per shot"] = t.WIDE_OPEN_FG3A / t.fga
    v["three-point percentage"] = t.fg3m / t.fg3a
    v["wide-open three percentage"] = t.WIDE_OPEN_FG3M / t.WIDE_OPEN_FG3A.clip(lower=1)
    names = list(v.columns[3:])
    other = v[["game_id", "team", *names]].rename(columns={"team": "opp"} | {n: "allowed: " + n for n in names})
    v = v.merge(other, on="game_id")
    return v[v.team != v.opp].sort_values(["date", "game_id"], ignore_index=True), names, t


def main():
    v, names, t = table()
    rng = np.random.default_rng(0)
    every = names + ["allowed: " + n for n in names]
    v["n"] = v.groupby("team").cumcount()
    odd, even = (v[v.n % 2 == k].groupby("team")[every].mean() for k in (0, 1))
    print("\nhow well a team's odd games match its even games (30 teams, correlation)")
    for n in names:
        print(f"  {n:38s} own {np.corrcoef(odd[n], even[n])[0, 1]:+.2f}   allowed {np.corrcoef(odd['allowed: ' + n], even['allowed: ' + n])[0, 1]:+.2f}")

    print("\npredicting a team's points per shot in its next 10 games from its average so far (from its 10th game)")
    for side in ("", "allowed: "):
        y = side + "points per shot"
        ahead = v.groupby("team")[y].transform(lambda s: s[::-1].rolling(10, min_periods=5).mean()[::-1])
        past = {n: v.groupby("team")[side + n].transform(lambda s: s.shift().expanding().mean()) for n in names}
        k = (v.n >= 10) & ahead.notna() & (v.groupby("team").n.transform("max") - v.n >= 4)
        teams = v.team[k].unique()

        def r2(cols, who=None):
            d = pd.DataFrame({c: past[c] for c in cols})[k]
            z = (d - d.mean()) / d.std()
            got = np.full(len(z), np.nan)
            for one in teams:  # leave the team out, so no team predicts itself
                out = (v.team[k] == one).to_numpy()
                x = np.c_[np.ones(len(z)), z]
                b = np.linalg.solve(x[~out].T @ x[~out] + np.diag([0] + [20] * len(cols)), x[~out].T @ ahead[k].to_numpy()[~out])
                got[out] = x[out] @ b
            return (ahead[k].to_numpy() - got) ** 2
        base = r2(["points per shot"])
        for cols in (["shot quality, twos and threes only"], ["shot quality with openness"], ["points per shot", "shot quality, twos and threes only"], ["points per shot", "shot quality with openness"]):
            e = pd.Series(r2(cols) - base).groupby(v.team[k].to_numpy()).mean().to_numpy() / base.mean()
            ci = np.quantile(e[rng.integers(0, 30, (4000, 30))].mean(1), [.025, .975])
            print(f"  {'allowed' if side else 'own':8s}{' + '.join(cols):58s} squared miss {e.mean():+.1%} ({ci[0]:+.1%} to {ci[1]:+.1%}) against points per shot alone")

    p = pd.read_parquet(RAW / "predictions_combined.parquet")["minutes model told the starters"].margin
    g = v.set_index(["game_id", "team"])
    f = parse.load()[0].set_index("game_id")
    print("\nwhat the daily model still misses, against shooting luck so far (points per shot above shot quality), home minus away")
    for label, q in (("openness", "shot quality with openness"), ("twos and threes only", "shot quality, twos and threes only")):
        luck = (v["points per shot"] - v[q]) - (v["allowed: points per shot"] - v["allowed: " + q])
        for kind, x in (("luck", luck), ("quality", v[q] - v["allowed: " + q])):
            z = x.groupby(v.team).transform(lambda s: s.shift().ewm(halflife=15).mean()).set_axis(g.index)
            ids = [i for i in f.index[f.index.isin(v.game_id)] if i in p.index]
            d = np.array([z.get((i, f.home[i]), np.nan) - z.get((i, f.away[i]), np.nan) for i in ids])
            miss = (f.home_pts - f.away_pts)[ids].to_numpy() - p[ids].to_numpy()
            k = ~np.isnan(d) & (v.groupby("game_id").n.min()[ids].to_numpy() >= 10)
            c = np.corrcoef(d[k], miss[k])[0, 1]
            print(f"  {kind}, {label:22s} {k.sum()} games, correlation {c:+.3f} (+/- {1.96 / k.sum() ** .5:.3f})")


if __name__ == "__main__":
    main()
