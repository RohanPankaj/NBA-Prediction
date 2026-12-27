"""Small improvements that were each too small to show alone, put together; and other ways to turn a margin into a win chance.

All of them are applied to the same linear models as the daily blend. Run after experiments.starters and experiments.travel_tenure.
"""
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from scipy.stats import t as student
from sklearn.linear_model import Ridge

from experiments.compare_players import load_players
from experiments.extra_factors import fit
from experiments.losses import squared, student_t, train
from experiments.starters import RULE, STARTERS, rebuilt, table
from experiments.travel_tenure import by_team, tenure
from nba_predictor.dataset import design
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW
from nba_predictor.minutes import ALL, predict
from nba_predictor.player_models import aggregates, season_weights

SEASONS = [2022, 2023, 2024, 2025, 2026]
TUNE = 2021
SHARES = ((3000, .48), (1000, .62))
UNTOUCHED = "2026-12-28"  # games from this day on were never used to choose anything; compare the first two of FINAL once enough are played


def build_inputs():
    """Player-model inputs with minutes from the model that is told the announced starters."""
    from nba_predictor import parse
    from nba_predictor.players import build_players
    a = table()
    a["m"] = predict(a, ALL + STARTERS)
    lookup = {k: dict(zip(g.player_id, g.m)) for k, g in a[a.season >= 2020].groupby(["game_id", "team"])}
    games, teams, players = parse.load()
    games = games[games.season >= 2019].reset_index(drop=True)
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    f, _, nodes, edges = build_players(games, teams, players, minutes=lookup)
    f.to_parquet(RAW / "player_games_started.parquet")
    np.savez(RAW / "player_graph_started.npz", nodes=nodes, edges=edges)


def extras(d):
    """Players traded in this season, and how much of a team's value sits in its best players."""
    x = by_team(tenure()).set_index(["game_id", "team"]).traded
    side = [x.reindex(pd.MultiIndex.from_arrays([d.f.game_id, d.f[c]])).fillna(0).to_numpy() for c in ("home", "away")]
    value = d.nodes[..., 14] * (d.nodes[..., 0] / 48)
    top = np.sort(value, -1)[..., ::-1][..., :2].sum(-1)
    return np.column_stack([side[0] - side[1], top[:, 0] - top[:, 1]])


def linear(d, seasons, extra=None, loss=squared, strength=1.0):
    """Both linear models of the daily blend; returns margins and log-odds."""
    f, out = d.f, []
    for s in seasons:
        tr, te, m, o = (f.season < s).to_numpy(), (f.season == s).to_numpy(), 0, 0
        for x, (alpha, share) in zip((design(f, "margin").to_numpy(), aggregates(d, False)[0].astype(float)), SHARES):
            x = x if extra is None else np.hstack([x, extra])
            x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
            a, b = train(x[tr], f.margin.to_numpy(float)[tr], season_weights(f, tr), x[te], loss, alpha * strength, loss is student_t)
            m, o = m + share * a, o + share * b
        out.append(pd.DataFrame({"margin": m, "odds": o}, index=f.game_id[te]))
    return pd.concat(out)


def joint(d, seasons, alpha=1000):
    """Each team's score from its own and its opponent's inputs, then the difference."""
    f = d.f
    names = [c[2:] for c in f if c.startswith("h_") and "a_" + c[2:] in f]
    players = (d.nodes[..., 1:-1] * d.nodes[..., :1] / 48).sum(2)
    h, a = (np.hstack([f[[p + c for c in names]].to_numpy(float), players[:, i]]) for i, p in enumerate(("h_", "a_")))
    both, one = f[["home_court", "league_ortg", "league_pace", "exp_pace", "rtg_total", "playoffs", "no_fans"]].to_numpy(float), np.ones((len(f), 1))
    lead = f[["rtg_margin"]].to_numpy()
    x, z, out = np.hstack([h, a, both, one, lead]), np.hstack([a, h, both, -one, -lead]), []
    for s in seasons:
        tr, te = (f.season < s).to_numpy(), (f.season == s).to_numpy()
        mu = np.nanmean(np.vstack([x[tr], z[tr]]), 0)
        clean = lambda v: np.where(np.isnan(v), mu, v)
        m = fit(clean(np.vstack([x[tr], z[tr]])), np.r_[f.home_pts[tr], f.away_pts[tr]], np.tile(season_weights(f, tr), 2), alpha, Ridge(alpha=alpha))
        out.append(pd.Series(m.predict(clean(x[te])) - m.predict(clean(z[te])), index=f.game_id[te]))
    return pd.concat(out)


def variant(name):
    old = load_players()
    if name == "no starters":
        return name, linear(old, [TUNE, *SEASONS])
    new = load_players("started")
    if name == "daily now (rule for starters)":
        m = rebuilt((RULE, None))[1]
        return name, pd.DataFrame({"margin": m, "odds": m / 7.4})
    x = extras(new)
    p = linear(new, SEASONS, x if "inputs" in name or "all" in name else None)
    if "spread" in name or "all" in name:
        p["odds"] = linear(new, SEASONS, x if "all" in name else None, student_t, .3).odds
    if "joint" in name or "all" in name:
        j = joint(new, SEASONS).loc[p.index]
        p = pd.DataFrame({"margin": .75 * p.margin + .25 * j, "odds": .75 * p.odds + .25 * j / 7.4})
    return name, p


NAMES = ["no starters", "daily now (rule for starters)", "minutes model told the starters", "+ spread for each game", "+ joint scores", "+ inputs: trades and stars", "all together"]


def report(preds, f, base):
    rng = np.random.default_rng(0)
    ref, early = None, f.season[preds[base].index] <= 2024
    for n in [base, *[k for k in preds if k != base]]:
        p = preds[n].loc[preds[base].index]
        y, win = f.margin[p.index].to_numpy(), f.margin[p.index].to_numpy() > 0
        k = early.to_numpy()
        q = expit(p.odds * 7.5 / fit_scale(p.odds[k].to_numpy() * 7.5, y[k])).clip(.001, .999).to_numpy()
        loss, miss = -np.log(np.where(win, q, 1 - q)), np.abs(y - p.margin.to_numpy())
        ref = (loss, miss) if ref is None else ref
        line = f"{n:36s}"
        for label, s in (("2022-23 to 2024-25", k), ("later", ~k)):
            boot = rng.integers(0, s.sum(), (3000, s.sum()))
            ci = lambda v: "{:+.4f}, {:+.4f} to {:+.4f}".format(v.mean(), *np.quantile(v[boot].mean(1), [.025, .975]))
            line += f" | {label}: winners {((p.odds > 0).to_numpy() == win)[s].mean():.4f} log loss {loss[s].mean():.4f} ({ci((loss - ref[0])[s])}) margin {miss[s].mean():.3f} ({ci((miss - ref[1])[s])})"
        print(line, flush=True)


FINAL = ["daily now (rule for starters)", "+ spread for each game"]


def untouched(preds, f):
    """The last word on whether the best version beats the daily one, on games nobody had seen when it was picked."""
    p, q = (preds[n].odds * 7.4 for n in FINAL)
    ids = p.index[(f.date[p.index] >= UNTOUCHED).to_numpy()]
    print(f"\nuntouched games so far: {len(ids)}")
    if len(ids) < 300:
        return
    early = p.index[(f.season[p.index] <= 2024).to_numpy()]
    win = (f.margin[ids] > 0).to_numpy()
    loss = [np.logaddexp(0, -np.where(win, 1, -1) * x[ids] / fit_scale(x[early].to_numpy(), f.margin[early].to_numpy())) for x in (p, q)]
    d = (loss[1] - loss[0]).to_numpy()
    ci = np.quantile(d[np.random.default_rng(0).integers(0, len(d), (3000, len(d)))].mean(1), [.025, .975])
    print(f"log loss {loss[0].mean():.4f} for {FINAL[0]}, {loss[1].mean():.4f} for {FINAL[1]} ({d.mean():+.4f}, {ci[0]:+.4f} to {ci[1]:+.4f})")


def links(p, f):
    """Log loss of different curves from margin to win chance, each fitted on the seasons before the one it is scored on."""
    f = f.loc[p.index]
    y, m, early = f.margin.to_numpy() > 0, p.margin.to_numpy(), np.minimum(f.season_day, 30).to_numpy() / 30
    x = np.column_stack([early - 1, f.playoffs, (f.rtg_total - 227) / 10, np.abs(m) / 10 - .6])
    curves = {"logistic, one scale (now)": (lambda b: expit(m / np.exp(b[0])), [2.]),
              "normal": (lambda b: norm.cdf(m / np.exp(b[0])), [2.5]),
              "Student-t": (lambda b: student.cdf(m / np.exp(b[0]), 2 + np.exp(b[1])), [2.5, 2.]),
              "logistic, scale from the game": (lambda b: expit(m / np.exp(b[0] + x @ b[1:])), [2., 0, 0, 0, 0]),
              "logistic with a home shift": (lambda b: expit((m + b[1]) / np.exp(b[0])), [2., 0])}
    base = None
    print("\nfrom margin to win chance, 2023-24 on")
    for n, (curve, start) in curves.items():
        out = np.full(len(y), np.nan)
        loss = lambda b: -np.log(np.clip(np.where(y, curve(b), 1 - curve(b)), 1e-6, 1))
        for s in SEASONS[1:]:
            tr = (f.season < s).to_numpy()
            b = minimize(lambda b: loss(b)[tr].mean() + 1e-3 * np.sum(np.square(b[1:])) * (len(b) > 2), start, method="Nelder-Mead", options={"maxiter": 2000}).x
            out[(f.season == s).to_numpy()] = loss(b)[(f.season == s).to_numpy()]
        out = out[~np.isnan(out)]
        base = out if base is None else base
        ci = np.quantile((out - base)[np.random.default_rng(0).integers(0, len(out), (3000, len(out)))].mean(1), [.025, .975])
        print(f"  {n:32s} log loss {out.mean():.4f} ({(out - base).mean():+.4f}, {ci[0]:+.4f} to {ci[1]:+.4f})")


def main():
    if "--rebuild" in sys.argv or not (RAW / "player_graph_started.npz").exists():
        build_inputs()
    with get_context("spawn").Pool(4) as pool:
        preds = dict(pool.imap_unordered(variant, NAMES))
    pd.concat(preds, axis=1).to_parquet(RAW / "predictions_combined.parquet")
    preds = {n: preds[n][preds[n].index.isin(preds[NAMES[1]].index)] for n in NAMES}
    f = load_players().f.set_index("game_id")
    report(preds, f, NAMES[1])
    links(preds[NAMES[1]], f)
    untouched(preds, f)


if __name__ == "__main__":
    main()
