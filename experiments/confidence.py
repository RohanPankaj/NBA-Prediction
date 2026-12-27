"""How often is the favorite right when the model is confident, and how does the betting line compare?

The confidence levels are chosen on 2022-23 to 2024-25 and scored on later games. A benchmark only: it scores
predictions and does not pick or size bets. Run after experiments.better_minutes; see betting_lines for the lines.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.betting_lines import load_lines
from experiments.common import load
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW


def interval(hit, seed=0):
    if len(hit) == 0:
        return np.nan, np.nan
    draw = np.random.default_rng(seed).integers(0, len(hit), (4000, len(hit)))
    return np.quantile(hit[draw].mean(1), [.025, .975])


def report(name, p, win, level):
    sure = np.maximum(p, 1 - p)
    k = sure >= level
    hit = ((p > 0.5) == win)[k]
    lo, hi = interval(hit)
    print(f"{name:34s} sure at least {level:.3f}: {k.mean():5.1%} of games ({k.sum()}), {hit.mean():.1%} right ({lo:.1%} to {hi:.1%}), promised {sure[k].mean():.1%}")


def main():
    pred = pd.read_parquet(RAW / "predictions_minutes.parquet")["current"]
    f = load().f.set_index("game_id").loc[pred.index]
    fit = (f.season <= 2024).to_numpy()
    p = expit(pred.margin_pred / fit_scale(pred.margin_pred[fit].to_numpy(), f.margin[fit].to_numpy())).to_numpy()
    win = (f.margin > 0).to_numpy()
    sure, hit = np.maximum(p, 1 - p), (p > 0.5) == win

    # the widest group of earlier games that reached each goal
    order = np.argsort(-sure[fit])
    running = np.cumsum(hit[fit][order]) / np.arange(1, fit.sum() + 1)
    levels = {goal: sure[fit][order][np.flatnonzero(running >= goal).max()] for goal in (0.70, 0.75, 0.80, 0.85)}

    lines = load_lines()
    x = f.assign(p=p).reset_index()
    x = x[x.season == 2025].merge(lines.drop(columns=["season_type", "season", "game_id"], errors="ignore"), on=["date", "home", "away"])
    q = x.close_home_win_prob.to_numpy(float)
    q = np.where(q > 1, q / 100, q)
    x, q = x[np.isfinite(q)], q[np.isfinite(q)]
    xwin, xp = (x.margin > 0).to_numpy(), x.p.to_numpy()

    for goal, level in levels.items():
        print(f"\ngoal {goal:.0%}")
        report("2022-23 to 2024-25", p[fit], win[fit], level)
        report("later games", p[~fit], win[~fit], level)
        report("  2025-26", p[(f.season == 2025).to_numpy()], win[(f.season == 2025).to_numpy()], level)
        report("  2026-27", p[(f.season == 2026).to_numpy()], win[(f.season == 2026).to_numpy()], level)
        report("  2025-26 with lines, model", xp, xwin, level)
        report("  2025-26 with lines, closing line", q, xwin, level)
        share = (np.maximum(xp, 1 - xp) >= level).mean()
        report("  closing line, as many games", q, xwin, np.quantile(np.maximum(q, 1 - q), 1 - share))

    print("\nshare of games covered, most confident first: model and closing line on the same games")
    for share in np.arange(0.1, 1.01, 0.1):
        n, out = round(share * len(x)), []
        for v in (xp, q):
            i = np.argsort(-np.maximum(v, 1 - v), kind="stable")[:n]
            h = ((v > 0.5) == xwin)[i]
            out.append((h.mean(), *interval(h)))
        m = np.argsort(-sure[~fit])[: round(share * (~fit).sum())]
        h = hit[~fit][m]
        lo, hi = interval(h)
        print(f"{share:.0%}: all later games {h.mean():.3f} ({lo:.3f} to {hi:.3f}) | 2025-26 model {out[0][0]:.3f} ({out[0][1]:.3f} to {out[0][2]:.3f}), line {out[1][0]:.3f} ({out[1][1]:.3f} to {out[1][2]:.3f})")

    print("\nif the stated chances are right, the favorite wins this often:")
    print(f"closing line {np.maximum(q, 1 - q).mean():.3f}, actual {((q > .5) == xwin).mean():.3f}; model {sure[~fit].mean():.3f}, actual {hit[~fit].mean():.3f}")


if __name__ == "__main__":
    main()
