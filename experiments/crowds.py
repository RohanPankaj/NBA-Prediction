"""Do crowds help the prediction? Ticket sales are not public, so attendance stands in for them.

Before a game only the arena's earlier crowds are known. The game's own crowd is tested as an upper bound,
and 2020-21, when most arenas had few or no fans, shows how much a crowd is worth to the home team.
"""
import gzip
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.compare_players import load_players
from experiments.extra_factors import fit
from nba_predictor import parse
from nba_predictor.dataset import design
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW
from nba_predictor.player_models import aggregates, season_weights

SEASONS = [2022, 2023, 2024, 2025, 2026]


def sellout(path):
    with gzip.open(path, "rt") as fh:
        g = json.load(fh)
    return g["gameId"], float(g.get("sellout") or 0)


def table():
    games, _, _ = parse.load()
    g = games[games.season >= 2019].sort_values(["date", "game_id"], ignore_index=True)
    with get_context("spawn").Pool(4) as pool:
        g["sellout"] = g.game_id.map(dict(pool.map(sellout, sorted((RAW / "box").glob("*.json.gz")), chunksize=200)))
    f = load_players().f.set_index("game_id")
    g["home_court"], g["no_fans"] = g.game_id.map(f.home_court), g.game_id.map(f.no_fans)
    g["crowd"] = g.attendance.where(g.home_court > 0)
    normal = g.crowd.where((g.crowd > 5000) & (g.season != 2020))
    # capacity: the largest usual crowd seen at the team's home games so far
    capacity = normal.groupby(g.home).transform(lambda s: s.shift().rolling(82, min_periods=5).quantile(.95).ffill())
    g["fill"] = (g.crowd / capacity).clip(upper=1.1)
    past = lambda col, by: g.groupby(by)[col].transform(lambda s: s.shift().ewm(halflife=8, ignore_na=True).mean())
    g["recent_fill"], g["recent_sellouts"], g["recent_crowd"] = past("fill", "home"), past("sellout", "home"), past("crowd", "home") / 1000
    g["visitor_draw"] = past("fill", "away")
    g["own_fill"], g["own_crowd"] = g.fill, g.crowd / 1000
    return g.set_index("game_id")


SETS = {
    "Daily ridges": [],
    "Earlier crowds at the arena": ["recent_fill", "recent_sellouts", "recent_crowd"],
    "Earlier crowds, and how the visitor draws": ["recent_fill", "recent_sellouts", "recent_crowd", "visitor_draw"],
    "The game's own crowd (upper bound)": ["own_fill", "own_crowd", "sellout"],
}


def home_edge(g):
    """Home margin beyond what the expected players predicted, by size of crowd in 2020-21 and in other seasons."""
    f = load_players().f.set_index("game_id")
    x = g.join(f[["margin", "h_lu_reg", "a_lu_reg"]])
    x = x[(x.home_court > 0) & x.h_lu_reg.notna() & (x.type == "regular") & x.crowd.notna()]
    x["edge"] = x.margin - (x.h_lu_reg - x.a_lu_reg)
    groups = {"2020-21, no fans": (x.season == 2020) & (x.crowd < 100), "2020-21, 100 to 2,999": (x.season == 2020) & x.crowd.between(100, 2999),
              "2020-21, 3,000 or more": (x.season == 2020) & (x.crowd >= 3000), "other seasons": x.season >= 2021}
    late = x[x.season >= 2021]
    groups |= {"since 2021-22, under 90% full": x.index.isin(late.index[late.fill < .9]), "since 2021-22, 90% to 98% full": x.index.isin(late.index[late.fill.between(.9, .98)]),
               "since 2021-22, over 98% full": x.index.isin(late.index[late.fill > .98])}
    for n, k in groups.items():
        v = x.edge[k]
        se = v.std() / len(v) ** .5
        print(f"{n:34s} {len(v):5d} games, home edge {v.mean():+.2f} points ({v.mean() - 1.96 * se:+.2f} to {v.mean() + 1.96 * se:+.2f}), home wins {(x.margin[k] > 0).mean():.3f}")


def main():
    g = table()
    home_edge(g)
    d = load_players()
    f, preds = d.f, {}
    for name, cols in SETS.items():
        extra, out = g.loc[f.game_id, cols].to_numpy(float), []
        for s in SEASONS:
            tr, te, total = (f.season < s).to_numpy(), (f.season == s).to_numpy(), 0
            for x, alpha, share in ((design(f, "margin").to_numpy(), 3000, .48), (aggregates(d, False)[0], 1000, .62)):
                x = np.hstack([x, extra])
                x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
                total = total + share * fit(x[tr], f.margin[tr], season_weights(f, tr), alpha).predict(x[te])
            out.append(pd.Series(total, f.game_id[te]))
        preds[name] = pd.concat(out)
    y, base, rng = f.set_index("game_id"), None, np.random.default_rng(0)
    for name, p in preds.items():
        r = y.loc[p.index]
        k, win = (r.season <= 2024).to_numpy(), (r.margin > 0).to_numpy()
        q = expit(p / fit_scale(p[k].to_numpy(), r.margin[k].to_numpy())).clip(.001, .999).to_numpy()
        loss = -np.log(np.where(win, q, 1 - q))
        base = loss if base is None else base
        line = f"{name:44s}"
        for label, s in (("2022-23 to 2024-25", k), ("later", ~k)):
            v = (loss - base)[s]
            lo, hi = np.quantile(v[rng.integers(0, len(v), (3000, len(v)))].mean(1), [.025, .975])
            line += f" | {label}: winners {((p > 0).to_numpy() == win)[s].mean():.4f} log loss {loss[s].mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {(r.margin - p).abs().to_numpy()[s].mean():.3f}"
        print(line)


if __name__ == "__main__":
    main()
