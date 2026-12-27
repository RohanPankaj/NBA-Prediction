"""Walk-forward evaluation: each season is predicted by models trained only on earlier ones."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit


def fit_scale(margin_pred, margin):
    """Points per logit that best turns a predicted margin into a win probability."""
    win = margin > 0
    loss = lambda s: -np.log(np.where(win, expit(margin_pred / s), expit(-margin_pred / s)) + 1e-12).mean()
    return minimize_scalar(loss, bounds=(2, 30), method="bounded").x


def metrics(f, margin, total, scale=7.5):
    p = np.clip(expit(margin / scale), 0.001, 0.999)
    win = (f.margin > 0).to_numpy()
    home, away = (total + margin) / 2, (total - margin) / 2
    err = np.concatenate([home - f.home_pts, away - f.away_pts])
    return {
        "games": len(f),
        "accuracy": np.mean((margin > 0) == win),
        "log_loss": -np.log(np.where(win, p, 1 - p)).mean(),
        "brier": np.mean((p - win) ** 2),
        "margin_mae": np.abs(f.margin - margin).mean(),
        "total_mae": np.abs(f.total - total).mean(),
        "score_mae": np.abs(err).mean(),
    }


def walk_forward(d, model, seasons, first_season=2009, seed=0):
    """Out-of-sample predictions for each season, as a frame aligned with d.f."""
    parts = []
    for s in seasons:
        tr = ((d.f.season < s) & (d.f.season >= first_season) & d.f.margin.notna()).to_numpy()
        te = ((d.f.season == s) & d.f.margin.notna()).to_numpy()
        m, t = model(d, tr, te, seed)
        parts.append(pd.DataFrame({"margin_pred": m, "total_pred": t}, index=d.f.index[te]))
    return pd.concat(parts)


def score(d, pred, seasons, scale=7.5):
    f = d.f.loc[pred.index]
    k = f.season.isin(seasons)
    return metrics(f[k], pred.margin_pred[k].to_numpy(), pred.total_pred[k].to_numpy(), scale)


def scoring_shift(dates, error, half_life=50, prior=60):
    """How far league scoring is running above predictions, as known on the morning of each date.

    dates must be sorted; error is actual minus predicted total points, or NaN if not played yet.
    half_life and prior are in games; prior pulls the estimate toward no shift.
    """
    out = np.zeros(len(dates))
    s = n = 0.0
    x = pd.DataFrame({"date": np.asarray(dates), "e": np.asarray(error, float)})
    for _, idx in x.groupby("date", sort=True).indices.items():
        out[idx] = s / (n + prior)
        e = x.e.to_numpy()[idx]
        e = e[np.isfinite(e)]
        fade = 0.5 ** (len(e) / half_life)
        s, n = s * fade + e.sum(), n * fade + len(e)
    return out
