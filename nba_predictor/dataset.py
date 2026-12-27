"""Model inputs: difference features for the margin, average features for the total."""
import numpy as np
import pandas as pd

from .features import BALL, HALF_LIVES, SHOOT, STATS, STYLE, game_rates

GAME_MARGIN = ["rtg_margin", "elo_p", "h2h_margin", "h2h_season_margin", "h2h_n", "home_court", "ref_home"]
GAME_TOTAL = ["rtg_total", "exp_pace", "league_ortg", "league_pace", "ref_total", "ref_fta", "home_court"]
GAME_BOTH = ["playoffs", "season_day", "no_fans", "month"]
SEQ_LEN = 16
SEQ_STATS = ["ortg", "efg", "fg3_rate", "tov", "oreb", "ft_rate"]


def _names(stats, hl="ml"):
    return [f"{s}{side}_{h}" for s in stats for side in ("", "_a") for h in hl]


# Factor groups, named by side-level feature (without the h_/a_ prefix) or game-level feature
GROUPS = {
    "Team strength ratings": ["elo", "off", "dfn", "rtg_margin", "rtg_total", "elo_p"],
    "Scoring efficiency and form": [f"net_{h}" for h in HALF_LIVES] + _names(["ortg"], "sml") + ["win10", "margin5"],
    "Pace": ["pace", "exp_pace", "league_pace", "league_ortg"],
    "Shooting": _names(SHOOT),
    "Ball control, rebounding, defence": _names(BALL),
    "Playing style": _names(STYLE),
    "Player quality available": ["lu_box", "lu_pm", "lu_rapm", "lu_reg", "lu_reg_total", "lu_top1", "lu_top3", "lu_rotation_min"],
    "Injuries and absences": ["out_min", "out_box", "out_rapm", "out_reg", "out_star"],
    "Rest and schedule": ["rest", "b2b", "g4", "g7"],
    "Travel, time zone, altitude": ["travel", "tz_shift", "altitude"],
    "Home court and season context": ["home_court", "playoffs", "season_day", "no_fans", "month", "season_games", "vol"],
    "Head-to-head history": ["h2h_margin", "h2h_season_margin", "h2h_n"],
    "Referees": ["ref_home", "ref_total", "ref_fta"],
}


def design(f, target):
    """Feature matrix for "margin" or "total"."""
    sides = [c[2:] for c in f.columns if c.startswith("h_") and "a_" + c[2:] in f.columns]
    h, a = f[["h_" + s for s in sides]].to_numpy(float), f[["a_" + s for s in sides]].to_numpy(float)
    v = h - a if target == "margin" else (h + a) / 2
    x = pd.DataFrame(v, columns=sides, index=f.index)
    for c in (GAME_MARGIN if target == "margin" else GAME_TOTAL) + GAME_BOTH:
        x[c] = f[c].astype(float)
    return x


def columns_in(group, x):
    return [c for c in GROUPS[group] if c in x.columns]


def sequences(f, teams):
    """Each side's previous SEQ_LEN games, oldest first: (games, 2, SEQ_LEN, features)."""
    ts = {(r["game_id"], r["team"]): r for r in teams.to_dict("records")}
    hist, out = {}, []
    dim = 2 * len(SEQ_STATS) + 7
    for _, day in f.groupby("date", sort=True):
        recs = day.to_dict("records")
        for g in recs:
            pair = np.zeros((2, SEQ_LEN, dim), np.float32)
            for i, side in enumerate(("home", "away")):
                past = hist.get(g[side], [])[-SEQ_LEN:]
                if past:
                    pair[i, -len(past):] = [v for _, v in past]
                    pair[i, -len(past):, -2] = [min((g["date"] - d).days, 60) / 30 for d, _ in past]
            out.append(pair)
        for g in recs:
            if (g["game_id"], g["home"]) not in ts:
                continue
            h, a = ts[g["game_id"], g["home"]], ts[g["game_id"], g["away"]]
            mins = 48 + 5 * max(g["periods"] - 4, 0)
            (rh, pace), (ra, _) = game_rates(h, a, mins), game_rates(a, h, mins)
            xh, xa = [rh[s] for s in SEQ_STATS], [ra[s] for s in SEQ_STATS]
            for team, own, opp, m, home, opp_elo, exp in (
                (g["home"], xh, xa, g["margin"], 1, g["a_elo"], g["rtg_margin"]),
                (g["away"], xa, xh, -g["margin"], 0, g["h_elo"], -g["rtg_margin"]),
            ):
                exp = 0.0 if np.isnan(exp) else exp
                vec = own + opp + [m / 13, (m - exp) / 13, pace, home, (opp_elo - 1500) / 100, 0.0, 1.0]
                hist.setdefault(team, []).append((g["date"], vec))
    seq = np.stack(out)
    mask = seq[..., -1] > 0
    for j in list(range(2 * len(SEQ_STATS))) + [2 * len(SEQ_STATS) + 2]:  # standardise rates and pace
        v = seq[..., j][mask]
        seq[..., j][mask] = (v - v.mean()) / v.std()
    return seq
