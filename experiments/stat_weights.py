"""Better starting weights for the stats, so that the game model has less to learn from few games.

A ridge regression pulls every weight toward zero, and equally hard. Here it is pulled toward weights known beforehand
(a "guide", whose own size is still learned), or each group of stats gets a pull of its own:

- player stats: the published Wins Produced and Game Score formulas, and what each stat is worth on the court, learned from
  every player's plus-minus against his teammates' in the same game
- team stats: weights learned from 2009-10 to 2018-19, seasons the daily predictor's margins do not use
- groups: one penalty for each group of stats, chosen on 2021-22 to 2024-25

Every guide uses only seasons before the one predicted. Everything is chosen on 2021-22 to 2024-25 and tested after. Not used in the daily predictor.
"""
import numpy as np
import pandas as pd

from experiments.combined import report
from experiments.tune import TUNED_ON, score
from nba_predictor import parse
from nba_predictor.dataset import GROUPS, design
from nba_predictor.player_models import PlayerData, aggregates
from nba_predictor.players import NODE, RATES, build_players

UNTOUCHED = pd.Timestamp("2026-12-28")
SEASONS = [*TUNED_ON, 2025, 2026]
ERA = 2019
WINS_PRODUCED = {"pts": .032, "fga": -.033, "fta": -.015, "oreb": .034, "dreb": .034, "tov": -.034, "stl": .033, "ast": .022, "blk": .020, "pf": -.018}
GAME_SCORE = {"pts": 1.2, "fga": -.7, "fta": -.5, "oreb": .7, "dreb": .3, "stl": 1, "ast": .7, "blk": .7, "tov": -1, "pf": -.4}  # makes folded into points
STEPS = (.1, .3, 1, 3, 10, 100)


def load():
    games, teams, lines = parse.load()
    games = games[games.date < UNTOUCHED]
    teams, lines = teams[teams.game_id.isin(games.game_id)], lines[lines.game_id.isin(games.game_id)]
    f, _, nodes, edges = build_players(games, teams, lines)
    return f, design(f, "margin"), aggregates(PlayerData(f, nodes, edges), False)[0].astype(float), lines.merge(games[["game_id", "date", "season"]], on="game_id")


class Fit:
    """Weighted ridge for every season to predict, with a penalty for each column; the sums are made once."""

    def __init__(self, x, f, seasons=SEASONS, since=ERA):
        self.f, self.parts, y, s = f, {}, f.margin.to_numpy(float), f.season.to_numpy()
        for season in seasons:
            tr, te = (s < season) & (s >= since), s == season
            w = .5 ** ((season - 1 - s[tr]) / 4)
            x0 = x(season) if callable(x) else x
            z = np.where(np.isnan(x0), np.nanmean(x0[tr], 0), x0)
            mu = np.average(z[tr], axis=0, weights=w)
            sd = np.sqrt(np.average((z[tr] - mu) ** 2, axis=0, weights=w)) + 1e-9
            a, my = (z[tr] - mu) / sd, np.average(y[tr], weights=w)
            self.parts[season] = (a.T * w) @ a, (a.T * w) @ (y[tr] - my), (z[te] - mu) / sd, my, f.game_id[te], sd

    def predict(self, penalty, seasons=SEASONS):
        out = []
        for s in seasons:
            g, c, z, my, ids, _ = self.parts[s]
            out.append(pd.Series(z @ np.linalg.solve(g + np.diag(np.broadcast_to(penalty, len(g))), c) + my, index=ids))
        return pd.concat(out)


def on_court(lines, season):
    """What a unit of each stat per 36 minutes, known before the game, is worth in plus-minus against one's teammates."""
    p = lines[(lines.season < season) & (lines["min"] > 0)].sort_values(["date", "game_id"])
    who, keep = p.player_id, .993
    before = {c: p[c].groupby(who).transform(lambda v: v.ewm(alpha=1 - keep).mean().shift()) for c in [*RATES, "min"]}
    played = p.groupby("player_id").cumcount()
    minutes = before["min"] * (1 - keep ** played) / (1 - keep)
    x = pd.DataFrame({c: before[c] / before["min"].clip(lower=1) * 36 for c in RATES})
    x = x.fillna(x.mean()).to_numpy()
    x = x.mean(0) + (x - x.mean(0)) * (minutes / (minutes + 100)).fillna(0).to_numpy()[:, None]
    y, w = (p.pm / p["min"] * 36).clip(-60, 60).to_numpy(), p["min"].to_numpy()
    side = pd.factorize(p.game_id + p.team)[0]
    total = np.bincount(side, w)
    centre = lambda v: v - (np.bincount(side, w * v) / total)[side]
    x, y = np.column_stack([centre(v) for v in x.T]), centre(y)
    return np.linalg.solve((x.T * w) @ x + 1e4 * np.eye(x.shape[1]), (x.T * w) @ y)


def search(make, groups, start, f, rounds=2):
    """One penalty multiplier for each group, by turns; ``make`` gives the prediction for a penalty vector."""
    best = {g: 1.0 for g in groups}
    vector = lambda m: start * np.prod([np.where(groups[g], m[g], 1.0) for g in groups], axis=0)
    level = score(make(vector(best)), f)[0]
    for _ in range(rounds):
        for g in groups:
            for v in STEPS:
                got = score(make(vector(best | {g: v})), f)[0]
                if got < level - 1e-6:
                    level, best = got, best | {g: v}
    return best, vector(best), level


def main():
    f, team, a, lines = load()
    x, tuned = team.to_numpy(float), TUNED_ON
    t0, p0 = Fit(x, f), Fit(a, f)
    base_t, base_p = t0.predict(3000), p0.predict(1000)
    blend = lambda t, p: .453 * t + .638 * p
    preds, notes = {"as now": blend(base_t, base_p)}, {}
    points = lambda p: score(p[p.index.isin(f.game_id[f.season.isin(tuned)])], f)[0]

    # player stats with a guide
    n = len(RATES)
    worth = {s: on_court(lines, s) for s in SEASONS}
    print("worth on the court, points per 36 minutes:", dict(zip(RATES, worth[2026].round(2))))
    guides = {"Wins Produced": lambda s: np.array([WINS_PRODUCED.get(c, 0) for c in RATES]), "Game Score": lambda s: np.array([GAME_SCORE.get(c, 0) for c in RATES]),
              "worth on the court": worth.get}
    assert NODE[1:n + 1] == RATES
    every = {}
    for name, g in guides.items():
        fit = Fit(lambda s, g=g: np.column_stack([a, a[:, :n] @ g(s)]), f)
        tries = {(k, own): fit.predict(np.r_[np.full(n, k * 1000), np.full(a.shape[1] - n, 1000), own]) for k in (1, 3, 10, 100) for own in (1, 100, 1000)}
        best = min(tries, key=lambda k: points(blend(base_t, tries[k])))
        every[name] = tries[best]
        preds[f"player stats guided by {name}"] = blend(base_t, tries[best])
        notes[name] = best

    # team stats with weights from older seasons
    s = f.season.to_numpy()
    old = (s >= 2009) & (s < ERA)
    known = np.array([np.isfinite(v[old]).mean() > .9 for v in x.T])
    z = np.where(np.isnan(x), np.nanmean(x, 0), x)
    mu, sd = z[old].mean(0), z[old].std(0) + 1e-9
    q = ((z - mu) / sd)[:, known]
    b = np.linalg.solve(q[old].T @ q[old] + 1000 * np.eye(q.shape[1]), q[old].T @ (f.margin[old] - f.margin[old].mean()))
    fit = Fit(np.column_stack([x, q @ b]), f)
    tries = {(k, own): fit.predict(np.r_[np.where(known, k * 3000, 3000), own]) for k in (1, 3, 10, 100) for own in (1, 100, 1000, 3000)}
    best = min(tries, key=lambda k: points(blend(tries[k], base_p)))
    old_team, notes["older seasons"] = tries[best], best
    preds["team stats guided by 2009-2018"] = blend(old_team, base_p)
    tries = {since: Fit(x, f, since=since).predict(3000) for since in (2009, 2014)}
    for since, p in tries.items():
        preds[f"team stats trained since {since}"] = blend(p, base_p)

    # a penalty for each group
    side = {c: g for g, cs in GROUPS.items() for c in cs}
    names = [side.get(c, "other") for c in team]
    tg = {g: np.array([m == g for m in names]) for g in dict.fromkeys(names)}
    kinds = [*(["scoring"] * 5), *(["rebounds"] * 2), "passing", *(["defence"] * 2), "turnovers", "fouls", *(["shooting value"] * 2), *(["overall ratings"] * 4), *(["role and form"] * 3)]
    kinds += ["schedule"] * (a.shape[1] - len(kinds))
    pg = {g: np.array([k == g for k in kinds]) for g in dict.fromkeys(kinds)}
    m, vt, _ = search(lambda v: blend(t0.predict(v, tuned), base_p.reindex(f.game_id[f.season.isin(tuned)])), tg, np.full(x.shape[1], 3000.), f)
    notes["team groups"] = m
    m, vp, _ = search(lambda v: blend(t0.predict(vt, tuned), p0.predict(v, tuned)), pg, np.full(a.shape[1], 1000.), f)
    notes["player groups"] = m
    preds["groups, team stats"] = blend(t0.predict(vt), base_p)
    preds["groups, player stats"] = blend(base_t, p0.predict(vp))
    preds["groups, both"] = blend(t0.predict(vt), p0.predict(vp))

    # one regression for everything, with groups
    both = Fit(np.hstack([x, a]), f)
    bg = {**{f"team: {g}": np.r_[k, np.zeros(a.shape[1], bool)] for g, k in tg.items()}, **{f"players: {g}": np.r_[np.zeros(x.shape[1], bool), k] for g, k in pg.items()}}
    start = min((1000, 2000, 4000, 8000), key=lambda k: score(1.05 * both.predict(k, tuned), f)[0])
    preds["one regression"] = 1.05 * both.predict(start)
    m, v, _ = search(lambda v: 1.05 * both.predict(v, tuned), bg, np.full(x.shape[1] + a.shape[1], float(start)), f)
    notes["one regression, groups"] = m
    preds["one regression, groups"] = 1.05 * both.predict(v)

    guide = min(every, key=lambda k: points(blend(base_t, every[k])))
    preds["best guides together"] = blend(old_team, every[guide])
    for k, v in notes.items():
        print(k, v)
    print("score on the seasons used to choose:", {k: round(float(points(p)), 5) for k, p in preds.items()})
    seen = f.set_index("game_id")
    report({k: pd.DataFrame({"margin": p, "odds": p / 7.5}) for k, p in preds.items()}, seen, "as now")


if __name__ == "__main__":
    main()
