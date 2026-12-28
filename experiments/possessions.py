"""Would ratings from who was on the floor, stretch by stretch, beat ratings from whole games?

Both start from the same box-score value for each player and use only earlier games. Play-by-play is only at hand from late
2024-25, so ratings are scored from the second month of 2025-26 on, and the penalty is chosen on that season's first half.
Run after experiments.end_to_end.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.end_to_end import WORTH, inputs
from experiments.compare_players import load_players
from nba_predictor import parse
from nba_predictor.chemistry import stints
from nba_predictor.fetch import RAW

FADE = 400  # days at which a stretch counts half
EVERY = 5  # days between refits


def main():
    f = load_players().f
    games, _, players = parse.load()
    totals, form, _, ids = inputs()
    start = pd.Timestamp("2025-11-20")
    # box-score value per 48 minutes, as known before each game, with 400 minutes of a below-average player mixed in
    s = totals[..., 3, :]
    league = s[..., 1:].sum((0, 1, 2)) / s[..., 0].sum()
    box = 48 * ((s[..., 1:] + 400 * league) / (s[..., :1] + 400) - league) @ WORTH - 1.5 * 400 / (s[..., 0] + 400)
    date = f.date.to_numpy()
    m = pd.read_parquet(RAW / "minutes_predicted.parquet")
    m = m.merge(f[["game_id", "home"]], on="game_id")
    expected = {k: (g.player_id.to_numpy(), g["role + situation + coach"].to_numpy() / 48) for k, g in m[m.season >= 2025].groupby(["game_id", "team"])}

    slot = {p: i for i, p in enumerate(np.unique(players.player_id))}
    n, day = len(slot), (f.date - f.date.min()).dt.days.to_numpy()
    p = players[players["min"] > 0].merge(games[["game_id", "home"]], on="game_id")
    lines = {k: (np.array([slot[i] for i in g.player_id]), np.where(g.team == g.home, 1, -1) * g["min"].to_numpy() / 48) for k, g in p.groupby("game_id")}
    hca, y = 2.2, f.margin.to_numpy(float)
    prior = np.full(n, -1.5)
    A = {"game": np.zeros((n, n)), "floor": np.zeros((n, n))}
    B = {k: np.zeros(n) for k in A}
    clock, fitted, out, keep = 0, -99, [], {}
    grid = {"box score only": None} | {f"whole games, penalty {v}": ("game", v) for v in (6, 12, 25)} | \
           {f"on the floor, penalty {v}": ("floor", v) for v in (3, 6, 12, 25, 50)} | {f"whole games then floor, penalty {v}": ("both", v) for v in (6, 12, 25, 50)}
    for i in range(len(f)):
        if day[i] != clock:
            fade = .5 ** ((day[i] - clock) / FADE)
            for k in A:
                A[k] *= fade
                B[k] *= fade
            clock = day[i]
        if date[i] >= start:
            if day[i] - fitted >= EVERY:
                fitted = day[i]
                on = np.flatnonzero((np.diag(A["game"]) > 0) | (np.diag(A["floor"]) > 0))
                b0 = prior[on]
                solve = lambda k, v, c: c + np.linalg.solve(A[k][np.ix_(on, on)] + v * np.eye(len(on)), B[k][on] - A[k][np.ix_(on, on)] @ c)
                base = solve("game", 12, b0)
                for name, how in grid.items():
                    r = prior.copy()
                    if how:
                        r[on] = solve("floor", how[1], base) if how[0] == "both" else solve(*how, b0)
                    keep[name] = r
            row = {"game_id": f.game_id[i]}
            sides = [expected.get((f.game_id[i], t)) for t in (f.home[i], f.away[i])]
            if all(sides):
                for name, r in keep.items():
                    row[name] = sum(sg * (r[[slot[q] for q in who]] * w).sum() for sg, (who, w) in zip((1, -1), sides)) + hca * f.home_court[i]
                out.append(row)
        for k in range(2):  # what the box scores said before this game
            who = ids[i, k] > 0
            prior[[slot[q] for q in ids[i, k][who]]] = box[i, k][who]
        if f.game_id[i] not in lines or np.isnan(y[i]):
            continue
        idx, w = lines[f.game_id[i]]
        A["game"][np.ix_(idx, idx)] += np.outer(w, w)
        B["game"][idx] += w * (y[i] - hca * f.home_court[i])
        for sec, h, a, ph, pa in stints(f.game_id[i]):
            q, sign, t = np.array([slot[v] for v in h + a]), np.r_[np.ones(5), -np.ones(5)], sec / 2880
            A["floor"][np.ix_(q, q)] += t * np.outer(sign, sign)
            B["floor"][q] += sign * (ph - pa - hca * f.home_court[i] * t)
    r = pd.DataFrame(out).set_index("game_id")
    g = f.set_index("game_id").loc[r.index]
    daily = pd.read_parquet(RAW / "predictions_combined.parquet")["minutes model told the starters"].margin.loc[r.index]
    tune = (g.date < "2026-02-01").to_numpy()
    print("games", len(r), "used to choose the penalty", tune.sum())
    fit = lambda x, k: np.linalg.lstsq(np.c_[x[k]], g.margin[k].to_numpy(), rcond=None)[0]
    loss = lambda m, k: -np.log(np.where(g.margin[k] > 0, expit(m[k] / 7.4), expit(-m[k] / 7.4))).mean()
    rows = []
    for name in grid:
        x = r[[name]].to_numpy()
        alone = x @ fit(x, tune)
        extra = daily.to_numpy() + (x[:, 0] - r["whole games, penalty 12"].to_numpy()) * .3
        rows.append((name, np.mean((g.margin - alone)[tune] ** 2), np.mean((g.margin - alone)[~tune] ** 2), loss(alone, ~tune), np.mean((g.margin - extra)[tune] ** 2), np.mean((g.margin - extra)[~tune] ** 2), loss(extra, ~tune)))
    print(pd.DataFrame(rows, columns=["rating", "alone, first", "alone, later", "log loss later", "with daily, first", "with daily, later", "with daily log loss"]).round(4).to_string(index=False))
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rows).set_index(0)
    pick = lambda word: rows[[c.startswith(word) for c in rows.index]][1].idxmin()
    a, b, c = pick("whole games, "), pick("on the floor"), pick("whole games then")
    for name in (b, c):
        e = [(g.margin - r[[k]].to_numpy() @ fit(r[[k]].to_numpy(), tune)).to_numpy()[~tune] ** 2 for k in (name, a)]
        d = e[0] - e[1]
        ci = np.quantile(d[rng.integers(0, len(d), (3000, len(d)))].mean(1), [.025, .975])
        print(f"{name} against {a}, later games: squared miss {d.mean():+.2f} ({ci[0]:+.2f} to {ci[1]:+.2f}) of {e[1].mean():.1f}")


if __name__ == "__main__":
    main()
