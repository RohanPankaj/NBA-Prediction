"""Does training on a different loss help? Same inputs, same linear models and the same games throughout.

Each loss picks its own penalty (and its own settings) on 2021-22, before the seasons it is scored on.
"""
import math
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.stats import t as student

from experiments.compare_players import load_players
from nba_predictor.dataset import design
from nba_predictor.evaluate import fit_scale
from nba_predictor.models import _lgbm
from nba_predictor.player_models import aggregates, season_weights

SEASONS = [2022, 2023, 2024, 2025, 2026]
SPREAD, PER_LOGIT = 12.5, 7.4  # typical miss in points, and points of margin per logit
BASE = ((3000, .48), (1000, .62))


def squared(mu, y, s, nu):
    return (y - mu) ** 2 / (2 * SPREAD ** 2)


def absolute(mu, y, s, nu):
    return torch.sqrt((y - mu) ** 2 + 0.25) / (SPREAD / 2 ** .5)


def huber(delta):
    def loss(mu, y, s, nu):
        e = (y - mu).abs()
        return torch.where(e < delta, e ** 2 / 2, delta * (e - delta / 2)) / SPREAD ** 2
    return loss


def winner(mu, y, s, nu):
    return torch.nn.functional.softplus(-mu * torch.sign(y) / PER_LOGIT)


def both(share):
    return lambda mu, y, s, nu: (1 - share) * squared(mu, y, s, nu) + share * winner(mu, y, s, nu)


def student_t(mu, y, s, nu):
    z = (y - mu) / s
    return torch.log(s) - torch.lgamma((nu + 1) / 2) + torch.lgamma(nu / 2) + torch.log(nu * math.pi) / 2 + (nu + 1) / 2 * torch.log1p(z ** 2 / nu)


def crps(mu, y, s, nu):
    """How far the whole predicted spread (a normal curve) is from what happened."""
    z = (y - mu) / s
    cdf, pdf = (1 + torch.erf(z / 2 ** .5)) / 2, torch.exp(-z ** 2 / 2) / (2 * math.pi) ** .5
    return s * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.pi ** .5) * 2 / SPREAD


LOSSES = {  # name -> (choices of loss, does it learn a spread for each game)
    "Squared error on the margin (now)": ([squared], False),
    "Absolute error on the margin": ([absolute], False),
    "Huber on the margin": ([huber(8), huber(15)], False),
    "Log loss on the winner": ([winner], False),
    "Winner and margin together": ([both(.25), both(.5), both(.75)], False),
    "Student-t, with a spread for each game": ([student_t], True),
    "Normal curve scored by CRPS, spread for each game": ([crps], True),
}


def train(x, y, w, z, loss, alpha, spread):
    """Fit a penalised linear model; returns margins and log-odds for z."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    x, z = (torch.tensor(np.hstack([(v - mu) / sd, np.ones((len(v), 1))])) for v in (x, z))
    y, w = torch.tensor(y), torch.tensor(w.astype(float))
    b = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    c = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    k = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([b, c, k] if spread else [b], max_iter=300, history_size=20, line_search_fn="strong_wolfe", tolerance_change=1e-10)
    scale = lambda v: SPREAD * torch.exp((v @ c).clamp(-1, 1)) if spread else torch.tensor(SPREAD)
    dof = lambda: 2.5 + torch.exp(k)

    def closure():
        opt.zero_grad()
        total = (w * loss(x @ b, y, scale(x), dof())).sum() + alpha * (b[:-1] ** 2).sum() / (2 * SPREAD ** 2)
        if spread:
            total = total + 300 * (c[:-1] ** 2).sum() + 0.5 * (k - 2) ** 2
        total.backward()
        return total
    opt.step(closure)
    with torch.no_grad():
        m, s, nu = (z @ b).numpy(), np.broadcast_to(scale(z).numpy(), len(z)), float(dof())
    if not spread:
        return m, m / PER_LOGIT
    p = student.cdf(m / s, nu) if loss is student_t else student.cdf(m / s, 1e6)
    return m, logit(np.clip(p, 1e-4, 1 - 1e-4))


def blend(d, season, loss, spread, strength):
    f, tr, te = d.f, (d.f.season < season).to_numpy(), (d.f.season == season).to_numpy()
    y, margin, odds = f.margin.to_numpy(float), 0, 0
    for x, (alpha, share) in zip((design(f, "margin").to_numpy(), aggregates(d, False)[0].astype(float)), BASE):
        x = np.where(np.isnan(x), np.nanmean(x[tr], 0), x)
        m, o = train(x[tr], y[tr], season_weights(f, tr), x[te], loss, alpha * strength, spread)
        margin, odds = margin + share * m, odds + share * o
    return pd.DataFrame({"margin": margin, "odds": odds}, index=f.game_id[te])


def linear(name):
    torch.set_num_threads(1)
    d, (choices, spread) = load_players(), LOSSES[name]
    win = d.f.set_index("game_id").margin > 0
    tried = []
    for i, loss in enumerate(choices):
        for strength in (0.01, 0.03, 0.1, 0.3, 1, 3):
            p = blend(d, 2021, loss, spread, strength)
            y = win[p.index].to_numpy()
            tried.append((np.logaddexp(0, -np.where(y, 1, -1) * p.odds).mean(), i, strength))
    _, i, strength = min(tried)
    return name, f"choice {i + 1} of {len(choices)}, penalty x{strength}", pd.concat([blend(d, s, choices[i], spread, strength) for s in SEASONS])


def trees(name):
    warnings.filterwarnings("ignore")
    from lightgbm import LGBMClassifier
    d, out = load_players(), []
    x, f = design(d.f, "margin").to_numpy(), d.f
    for s in SEASONS:
        tr, te, w = (f.season < s).to_numpy(), (f.season == s).to_numpy(), None
        w = season_weights(f, tr)
        m = _lgbm(0)
        if "winner" in name:
            m = LGBMClassifier(**{**m.get_params(), "objective": "binary"}).fit(x[tr], f.margin[tr] > 0, sample_weight=w)
            o = logit(m.predict_proba(x[te])[:, 1])
        else:
            m.set_params(objective="l1" if "absolute" in name else "huber" if "Huber" in name else "l2", **({"alpha": 15} if "Huber" in name else {}))
            o = m.fit(x[tr], f.margin[tr], sample_weight=w).predict(x[te]) / PER_LOGIT
        out.append(pd.DataFrame({"margin": o * PER_LOGIT, "odds": o}, index=f.game_id[te]))
    return name, "fixed settings", pd.concat(out)


TREES = ["LightGBM, squared error", "LightGBM, absolute error", "LightGBM, Huber", "LightGBM, log loss on the winner"]


def job(name):
    return linear(name) if name in LOSSES else trees(name)


def main():
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(job, [*LOSSES, *TREES], chunksize=1)
    f, base, rng = load_players().f.set_index("game_id"), None, np.random.default_rng(0)
    for name, note, p in res:
        g = f.loc[p.index]
        k, win = (g.season <= 2024).to_numpy(), (g.margin > 0).to_numpy()
        q = expit(p.odds / fit_scale(p.odds[k].to_numpy() * 7.5, g.margin[k].to_numpy()) * 7.5).clip(.001, .999).to_numpy()
        loss = -np.log(np.where(win, q, 1 - q))
        base = loss if name in ("Squared error on the margin (now)", TREES[0]) else base
        line = f"{name:50s} [{note}]"
        for label, s in (("2022-23 to 2024-25", k), ("later", ~k)):
            v = (loss - base)[s]
            lo, hi = np.quantile(v[rng.integers(0, len(v), (3000, len(v)))].mean(1), [.025, .975])
            line += f" | {label}: winners {((p.odds > 0).to_numpy() == win)[s].mean():.4f} log loss {loss[s].mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {(g.margin - p.margin).abs().to_numpy()[s].mean():.3f}"
        print(line)


if __name__ == "__main__":
    main()
