"""Who comes off the bench? Learned from every substitution in the play-by-play available.

At each substitution the model scores every rested player and picks the one coming in. Trained on
games before 2026-27 and tested on 2026-27.
"""
import warnings
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from nba_predictor import parse
from nba_predictor.chemistry import stints
from nba_predictor.fetch import RAW

warnings.filterwarnings("ignore")
BASE = ["expected", "rank"]
CLOCK = [*BASE, "minute", "margin", "abs_margin", "minutes_so_far", "rested", "stint_out", "pace_gap", "out_expected"]
HABIT = [*CLOCK, "usual_now", "usual_state", "habit_games", "enters_now", "for_player", "similar_role"]


def bucket(sec):
    return min(int(sec // 180), 16)


def state(margin, sec):
    late = sec > 2160
    return ("late" if late else "early") + ("_lopsided" if abs(margin) >= 15 else "_close" if abs(margin) <= 6 else "_mid")


def main():
    games, _, players = parse.load()
    m = pd.read_parquet(RAW / "minutes_predicted.parquet")
    expected = {k: dict(zip(g.player_id, g["role + situation + coach"])) for k, g in m.groupby(["game_id", "team"])}
    have = [g for g in games.sort_values(["date", "game_id"]).to_dict("records") if g["season"] >= 2024 and stints(g["game_id"])]
    style = players[players["min"] > 0].groupby("player_id")[["oreb", "dreb", "ast", "fg3a", "blk", "min"]].sum()
    style = style.div(style["min"], axis=0)[["oreb", "dreb", "ast", "fg3a", "blk"]]
    style = (style - style.mean()) / style.std()
    vec = dict(zip(style.index, style.to_numpy()))
    # history before each game: per player, share of time on the floor by clock bucket and by game state
    floor = defaultdict(lambda: deque(maxlen=20))
    pairs, rows, eid = defaultdict(float), [], 0
    for g in have:
        clocked = []
        for side, team in ((1, g["home"]), (2, g["away"])):
            exp = expected.get((g["game_id"], team), {})
            rank = {p: i for i, p in enumerate(sorted(exp, key=exp.get, reverse=True))}
            hist = {}
            for p in exp:
                h = floor[p]
                tot, sts, ent = np.zeros(17), defaultdict(lambda: [0.0, 0.0]), np.zeros(17)
                for b, s, e in h:
                    tot += b
                    ent += e
                    for k, (on, al) in s.items():
                        sts[k][0] += on
                        sts[k][1] += al
                hist[p] = (tot / max(len(h), 1), {k: on / al for k, (on, al) in sts.items() if al > 0}, ent / max(len(h), 1), len(h))
            on, played, left = None, defaultdict(float), {}
            sec, margin = 0.0, 0
            now = {p: (np.zeros(17), defaultdict(lambda: [0.0, 0.0]), np.zeros(17)) for p in exp}
            for s in stints(g["game_id"]):
                line = set(s[side])
                if on is not None and line != on:
                    outs, ins = on - line, line - on
                    bench = [p for p in exp if p not in on]
                    if len(ins) and ins <= set(bench):
                        out_exp = np.mean([exp.get(o, 5) for o in outs])
                        style_out = np.mean([vec.get(o, np.zeros(5)) for o in outs], axis=0)
                        b, st = bucket(sec), state(margin, sec)
                        for p in bench:
                            usual, by_state, enters, n = hist[p]
                            rows.append((g["season"], eid, len(ins), p in ins, exp[p], rank[p], sec / 60, margin, abs(margin), played[p] / 60,
                                         (sec - left[p]) / 60 if p in left else sec / 60, float(p in left), exp[p] * sec / 2880 - played[p] / 60, out_exp,
                                         usual[b], by_state.get(st, np.nan), n, enters[b], sum(pairs[o, p] for o in outs),
                                         -np.abs(vec.get(p, np.zeros(5)) - style_out).sum()))
                        eid += 1
                    for o in outs:
                        left[o] = sec
                        for p in ins:
                            clocked.append((o, p))
                    for p in ins:
                        if p in now:
                            now[p][2][bucket(sec)] += 1
                on = line
                for p in now:
                    t = now[p]
                    if p in line:
                        t[0][bucket(sec + s[0] / 2)] += s[0] / 180
                        played[p] += s[0]
                    c = t[1][state(margin, sec)]
                    c[0] += s[0] * (p in line)
                    c[1] += s[0]
                sec += s[0]
                margin += (s[3] - s[4]) * (1 if side == 1 else -1)
            for p, t in now.items():
                if played[p]:
                    floor[p].append((t[0], dict(t[1]), t[2]))
        for o, p in clocked:
            pairs[o, p] = pairs[o, p] * 0.97 + 1
    d = pd.DataFrame(rows, columns=["season", "event", "k", "came_in", *CLOCK, *HABIT[len(CLOCK):]])
    tr, te = d[d.season < 2026], d[d.season == 2026].copy()
    print(f"substitutions: {tr.event.nunique()} to train, {te.event.nunique()} to test; players on the bench per choice: {te.groupby('event').size().mean():.1f}")
    te["expected minutes only"] = te.expected
    for name, cols in (("clock and score", CLOCK), ("clock, score and rotation habits", HABIT)):
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1)
        te[name] = clf.fit(tr[cols], tr.came_in).predict_proba(te[cols])[:, 1]
    print("top drivers:", pd.Series(clf.booster_.feature_importance("gain"), HABIT).sort_values(ascending=False).head(6).round(0).to_dict())
    single = te[te.k == 1]
    for n in ("expected minutes only", "clock and score", "clock, score and rotation habits"):
        r = te.groupby("event")[n].rank(ascending=False, method="first")
        print(f"{n:34s} right player: {te.came_in[(r <= te.k)].mean():.3f}; single subs: {single.came_in[r[single.index] == 1].mean():.3f}; in top 3: {single.groupby('event').apply(lambda x: x.came_in[x[n].rank(ascending=False) <= 3].any()).mean():.3f}")


if __name__ == "__main__":
    main()
