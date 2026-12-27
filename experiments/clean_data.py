"""Does cleaning the training games help? Later games are never dropped or changed when scoring.

Checks the box scores for errors, then leaves out, caps or down-weights unusual training games.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.compare_players import load_players
from experiments.extra_factors import fit
from nba_predictor import features, parse
from nba_predictor.dataset import design
from nba_predictor.evaluate import fit_scale
from nba_predictor.player_models import PlayerData, aggregates, season_weights
from nba_predictor.players import build_players

SEASONS = [2022, 2023, 2024, 2025, 2026]
_plain_add = features.PlayerRegression.add


def audit():
    """Box scores that do not add up."""
    games, teams, players = parse.load()
    p = players.groupby(["game_id", "team"]).agg(points=("pts", "sum"), minutes=("min", "sum"))
    t = teams.set_index(["game_id", "team"]).join(p, how="inner").reset_index().merge(games[["game_id", "periods", "home", "home_pts", "away_pts"]], on="game_id")
    score = np.where(t.team == t.home, t.home_pts, t.away_pts)
    print("team-games", len(t), "| player points differ from the score:", (t.points != score).sum(), "| team points differ:", (t.pts != score).sum(),
          "| minutes off by more than 2:", ((t.minutes - 240 - 25 * (t.periods - 4)).abs() > 2).sum(), "| repeated games:", games.game_id.duplicated().sum())


def capped_ratings(limit):
    """Lineup features rebuilt with player ratings learned from margins capped at the limit."""
    def add(self, date, lines, margin, total):
        _plain_add(self, date, lines, float(np.clip(margin, -limit, limit)), total)
    features.PlayerRegression.add = add
    games, teams, players = parse.load()
    games = games[games.season >= 2019].reset_index(drop=True)
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    f, _, nodes, edges = build_players(games, teams, players)
    features.PlayerRegression.add = _plain_add
    return PlayerData(f, nodes, edges)


def rules(f):
    """name -> (weights on the training games, training margins)."""
    m, one = f.margin.to_numpy(float), np.ones(len(f))
    odd = ((f.no_fans > 0) | (f.home_court == 0)).to_numpy()
    late = ((f.type == "regular") & (f.season_day >= 72)).to_numpy()
    close = np.where(f.periods > 4, np.clip(m, -3, 3), m)
    return {
        "Every game as it is": (one, m),
        "Without bubble, no-fan and neutral-site games": (np.where(odd, 0, 1), m),
        "Without blowouts of 30 or more": (np.where(abs(m) >= 30, 0, 1), m),
        "Blowouts of 20 or more count half": (np.where(abs(m) >= 20, 0.5, 1), m),
        "Margins capped at 25": (one, np.clip(m, -25, 25)),
        "Overtime margins capped at 3": (one, close),
        "Last 10 games of the season count half": (np.where(late, 0.5, 1), m),
        "First 10 games of the season count half": (np.where(f.season_day < 10, 0.5, 1), m),
        "Without playoff games": (np.where(f.type == "playoffs", 0, 1), m),
    }


def predict(d, w, y, robust=False):
    f, out = d.f, []
    for s in SEASONS:
        tr, te, total = (f.season < s).to_numpy(), (f.season == s).to_numpy(), 0
        for x, alpha, share in ((design(f, "margin").to_numpy(), 3000, .48), (aggregates(d, False)[0], 1000, .62)):
            x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
            ww = w[tr] * season_weights(f, tr)
            m = fit(x[tr], y[tr], ww, alpha)
            for _ in range(4 if robust else 0):  # Huber loss: errors past 15 points pull no harder than 15
                e = abs(y[tr] - m.predict(x[tr]))
                m = fit(x[tr], y[tr], ww * np.minimum(1, 15 / np.maximum(e, 1e-9)), alpha)
            total = total + share * m.predict(x[te])
        out.append(pd.Series(total, f.game_id[te]))
    return pd.concat(out)


def run(name):
    d = load_players()
    r = rules(d.f)
    if name.startswith("Ratings"):
        d = capped_ratings(int(name.split()[-1]))
        r = rules(d.f)
    w, y = r.get(name, r["Every game as it is"])
    return name, predict(d, w.astype(float), y, "large misses" in name)


def main():
    audit()
    f = load_players().f
    names = [*rules(f), "A loss less sensitive to large misses", "Ratings learned from margins capped at 20"]
    with get_context("spawn").Pool(3) as pool:
        preds = dict(pool.imap_unordered(run, names[::-1], chunksize=1))
    f, base, rng = f.set_index("game_id"), None, np.random.default_rng(0)
    for n in names:
        p = preds[n]
        g = f.loc[p.index]
        k, win = (g.season <= 2024).to_numpy(), (g.margin > 0).to_numpy()
        q = expit(p / fit_scale(p[k].to_numpy(), g.margin[k].to_numpy())).clip(.001, .999).to_numpy()
        loss, err = -np.log(np.where(win, q, 1 - q)), (g.margin - p).abs().to_numpy()
        base = loss if base is None else base
        line = f"{n:46s}"
        for label, s in (("2022-23 to 2024-25", k), ("later", ~k)):
            v = (loss - base)[s]
            lo, hi = np.quantile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [.025, .975])
            line += f" | {label}: winners {((p > 0).to_numpy() == win)[s].mean():.4f} log loss {loss[s].mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {err[s].mean():.3f}"
        print(line)


if __name__ == "__main__":
    main()
