"""Accuracy of the model against opening and closing betting lines, on the same games.

A benchmark only: it scores predictions and does not pick or size bets. Lines are
"NBA 2025-26 Closing Lines and ATS Results" by minmaxxxer (CC BY 4.0),
https://huggingface.co/datasets/minmaxxxer/nba-closing-lines-ats-2025-26, saved as raw/lines/2025.csv.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from nba_api.stats.static import teams
from scipy.special import expit, logit

from experiments.common import VALID, load
from experiments.compare_models import blend
from experiments.compare_players import DAILY
from nba_predictor.evaluate import fit_scale
from nba_predictor.fetch import RAW
from nba_predictor.parse import ROOT

CODES = {t["full_name"]: t["abbreviation"] for t in teams.get_teams()} | {"LA Clippers": "LAC"}


def load_lines():
    b = pd.read_csv(RAW / "lines" / "2025.csv")
    b["home"], b["away"] = b.home_team.map(CODES), b.away_team.map(CODES)
    assert b.home.notna().all() and b.away.notna().all(), set(b.home_team[b.home.isna()])
    b["date"] = pd.to_datetime(b.date_et)
    return b


def model_predictions():
    d = load()
    team = pd.read_parquet(RAW / "predictions_known.parquet")
    f = d.f.loc[team.index]
    mine = pd.read_parquet(RAW / "predictions_players.parquet").loc[f.game_id].set_index(team.index)
    both = pd.concat([team, mine], axis=1)
    fit = [2022, *VALID]
    k = f.season.isin(fit).to_numpy()
    p, _ = blend(d, both, DAILY, fit)
    scale = fit_scale(p.margin_pred[k].to_numpy(), f.margin[k].to_numpy())
    return pd.concat([f, p], axis=1).assign(p_model=expit(p.margin_pred / scale))


def morning_predictions(season):
    """The same blend without the official inactive list, closer to what an opening line could know."""
    from experiments.availability import morning_players, run
    w = json.loads((ROOT / "nba_predictor" / "blend.json").read_text())
    ids = load().f.game_id
    parts = {n: run((n, season))[1] for n in ("Ridge regression", "LightGBM")}
    parts = {n: p.set_index(ids[p.index]) for n, p in parts.items()} | {"Player stats, ridge": morning_players(season)}
    margin = sum(w["margin"][n] * p.margin_pred for n, p in parts.items())
    total = w["total_mean"] + sum(w["total"][n] * (p.total_pred - w["total_mean"]) for n, p in parts.items())
    return pd.DataFrame({"m_am": margin, "t_am": total, "p_am": expit(margin / w["scale"])})


def main():
    f, b = model_predictions(), load_lines()
    x = f[f.season == 2025].merge(b.drop(columns=["season_type", "season", "game_id"], errors="ignore"), on=["date", "home", "away"], how="inner")
    print("games matched:", len(x), "of", (f.season == 2025).sum(), "| scores agree:", ((x.home_pts == x.home_score) & (x.away_pts == x.away_score)).mean())
    x = x.join(morning_predictions(2025), on="game_id")
    win = (x.margin > 0).to_numpy()
    src = {
        "model": (x.p_model, x.margin_pred, x.total_pred),
        "model, morning": (x.p_am, x.m_am, x.t_am),
        "opening line": (x.open_home_win_prob, -x.open_spread_home, x.open_total),
        "closing line": (x.close_home_win_prob, -x.close_spread_home, x.close_total),
    }
    ok = np.logical_and.reduce([np.isfinite(v.to_numpy(float)) for t in src.values() for v in t])
    print("with every line present:", ok.sum())
    x, win = x[ok], win[ok]
    loss, merr, terr, hit = {}, {}, {}, {}
    for n, (p, m, t) in src.items():
        p, m, t = (v[ok].to_numpy(float) for v in (p, m, t))
        p = np.clip(p if p.max() <= 1 else p / 100, 0.001, 0.999)
        hit[n] = (p > 0.5) == win
        loss[n], merr[n], terr[n] = -np.log(np.where(win, p, 1 - p)), np.abs(x.margin - m).to_numpy(), np.abs(x.total - t).to_numpy()
        print(f"{n:13s} winners {hit[n].mean():.3f}  log loss {loss[n].mean():.4f}  margin {merr[n].mean():.2f}  total {terr[n].mean():.2f}")
    boot = np.random.default_rng(0).integers(0, len(x), (4000, len(x)))
    for mine, line in (("model, morning", "opening line"), ("model", "closing line")):
        for label, e in (("winners", hit), ("log loss", loss), ("margin", merr), ("total", terr)):
            v = e[mine].astype(float) - e[line].astype(float)
            print(f"{mine} minus {line}, {label}: {v.mean():+.4f} ({np.quantile(v[boot].mean(1), .025):+.4f} to {np.quantile(v[boot].mean(1), .975):+.4f})")
    # does the model add anything to the line?
    for line, m, p, mm, pp in (("opening", -x.open_spread_home, x.open_home_win_prob, x.m_am, x.p_am),
                               ("closing", -x.close_spread_home, x.close_home_win_prob, x.margin_pred, x.p_model)):
        r = sm.OLS(x.margin.astype(float), sm.add_constant(np.column_stack([m, mm - m]))).fit()
        g = sm.Logit(win.astype(float), sm.add_constant(np.column_stack([logit(p.clip(.01, .99)), logit(pp.clip(.01, .99)) - logit(p.clip(.01, .99))]))).fit(disp=0)
        print(f"{line}: weight on (model - line) for margin {r.params.iloc[2] if hasattr(r.params, 'iloc') else r.params[2]:+.2f} p={np.asarray(r.pvalues)[2]:.3f}; for win probability {np.asarray(g.params)[2]:+.2f} p={np.asarray(g.pvalues)[2]:.3f}")
        # split-half check: learn the weight on one half of the season, score the other
        half = np.arange(len(x)) % 2 == 0
        out = np.zeros(len(x))
        for tr in (half, ~half):
            gap = (mm - m).to_numpy()
            w = (gap[tr] @ (x.margin - m).to_numpy()[tr]) / (gap[tr] @ gap[tr])
            out[~tr] = np.abs((x.margin - m).to_numpy() - w * gap)[~tr]
        v = out - np.abs(x.margin - m).to_numpy()
        print(f"   combined minus {line} line alone, margin error: {v.mean():+.3f} ({np.quantile(v[boot].mean(1), .025):+.3f} to {np.quantile(v[boot].mean(1), .975):+.3f})")
    # where: by stage of season, size of disagreement, absences
    gap = (x.margin_pred + x.close_spread_home).abs()
    for label, cut in (("month", x.date.dt.strftime("%Y-%m")), ("gap to closing line", pd.cut(gap, [-1, 1, 2, 3, 5, 50])), ("playoffs", x.playoffs), ("stars out", pd.cut(x.h_out_box.fillna(0) + x.a_out_box.fillna(0), [-1, 2, 5, 9, 99]))):
        t = pd.DataFrame({"cut": cut.to_numpy(), "model": merr["model"], "open": merr["opening line"], "close": merr["closing line"]}).groupby("cut", observed=True).agg(n=("model", "size"), model=("model", "mean"), open=("open", "mean"), close=("close", "mean"))
        print(label, "\n", t.round(2))


if __name__ == "__main__":
    main()
