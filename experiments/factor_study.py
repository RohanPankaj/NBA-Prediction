"""How much does each group of NBA stats matter?

alone:   accuracy using only that group (plus home court)
dropped: how much worse the full model gets without it, with a 95% bootstrap interval
Ridge regression, walk-forward over 2022-23 to 2024-25. The test seasons are not used.
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.common import load
from nba_predictor.dataset import GROUPS
from nba_predictor.evaluate import metrics, walk_forward
from nba_predictor.models import ridge

SEASONS = [2022, 2023, 2024]
D = load()


def run(job):
    kind, group = job
    d = D
    if kind != "full":
        cols = set(GROUPS[group])
        keep = (lambda x: [c for c in x if c in cols or c == "home_court"]) if kind == "alone" else (lambda x: [c for c in x if c not in cols])
        d = replace(D, xm=D.xm[keep(D.xm)], xt=D.xt[keep(D.xt)])
    return job, walk_forward(d, ridge, SEASONS)


def main():
    jobs = [("full", "")] + [(k, g) for g in GROUPS for k in ("alone", "dropped")]
    with Pool(4) as pool:
        preds = dict(pool.map(run, jobs, chunksize=1))
    full = preds["full", ""]
    f = D.f.loc[full.index]
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(f), (2000, len(f)))

    def losses(p):
        s = np.logaddexp(0, -np.where(f.margin > 0, 1, -1) * p.margin_pred / 7.5)
        return s.to_numpy() * 1000, (f.margin - p.margin_pred).abs().to_numpy(), (f.total - p.total_pred).abs().to_numpy()

    base = losses(full)
    rows = [{"group": "All factors", **metrics(f, full.margin_pred.to_numpy(), full.total_pred.to_numpy())}]
    for g in GROUPS:
        a, d = preds["alone", g], preds["dropped", g]
        r = {"group": g, **metrics(f, a.margin_pred.to_numpy(), a.total_pred.to_numpy())}
        for name, x, y in zip(("log_loss_x1000", "margin_mae", "total_mae"), losses(d), base):
            b = (x - y)[boot].mean(1)
            r |= {f"drop_{name}": (x - y).mean(), f"drop_{name}_lo": np.quantile(b, 0.025), f"drop_{name}_hi": np.quantile(b, 0.975)}
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("results/factor_study.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
