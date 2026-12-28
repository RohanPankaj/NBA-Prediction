"""That morning, before the inactive list: who will sit out?

The predictor assumes whoever missed the last game misses this one too. This learns each player's chance of being available from
earlier games, his age and the schedule, and puts those chances into the lineups. Trained on earlier seasons only.
Not used in the daily predictor. Run after experiments.ages and experiments.minutes.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from experiments.ages import birthdays
from experiments.combined import report
from experiments.extra_factors import blend_like_daily
from experiments.player_stats import compare as change
from experiments.tune import tables
from nba_predictor import availability, features, players
from nba_predictor.fetch import RAW
from nba_predictor.minutes import ALL, predict
from nba_predictor.player_models import PlayerData

SEASONS = [2022, 2023, 2024, 2025, 2026]
SCHEDULE = ["b2b", "played_yesterday", "g7", "load", "home", "next_b2b", "age", "old_tired"]
BASIC = [c for c in availability.HISTORY if c not in SCHEDULE]


def table():
    """The daily predictor's table with ages and tomorrow's game added."""
    games, _, p = tables()
    t = availability.table(games, p)
    t["age"] = (t.date - t.player_id.map(birthdays())).dt.days / 365.25
    t["old_tired"] = (t.age - 27).clip(lower=0) * t.played_yesterday
    days = pd.concat([games[["date", side]].set_axis(["date", "team"], axis=1) for side in ("home", "away")])
    before = pd.MultiIndex.from_frame(days.assign(date=days.date - pd.Timedelta(days=1)))
    t["next_b2b"] = pd.MultiIndex.from_frame(t[["date", "team"]]).isin(before)
    return t


def chance(job):
    season, cols = job
    t = pd.read_parquet(RAW / "sitting_out.parquet")
    tr, te = t.season < season, t.season == season
    m = LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.6, reg_lambda=10, n_jobs=1, verbose=-1)
    m.fit(t.loc[tr, cols].astype(float), t.available[tr])
    return len(cols), pd.Series(m.predict_proba(t.loc[te, cols].astype(float))[:, 1], index=t.index[te])


class Guess(players.PlayerReplay):
    """Morning lineups from each player's chance of being available."""
    chances, cut, soft = {}, .5, True

    def lineup(self, code, date, listing):
        given = self.chances.get((self.game_id, code))
        if given is None:
            return super().lineup(code, date, listing)
        t = self.teams[code]
        kept, minutes = t.roster, self.minutes
        s = features.RECENT_MINUTES_SHARE
        t.roster = {q: given.get(q, 0.0 if out else 1.0) < self.cut for q, out in kept.items()}
        if self.soft:
            usual = {q: (1 - s) * self.players[q].min + s * self.players[q].recent_min for q in kept if q in self.players and self.players[q].games}
            self.minutes = {(self.game_id, code): {q: v * given.get(q, 1.0) for q, v in usual.items()}}
        out = super().lineup(code, date, listing)
        t.roster, self.minutes = kept, minutes
        return out


def build(job):
    name, chances, cut, soft = job
    Guess.chances, Guess.cut, Guess.soft = chances or {}, cut, soft
    f, _ = features.build(*tables(), availability="known" if name == "known" else "last", replay=Guess)
    r = features.build.replay
    return name, PlayerData(f, np.stack(r.nodes), np.stack(r.edges))


def score(q, y):
    q = np.clip(q, .005, .995)
    return -np.where(y, np.log(q), np.log(1 - q))


def main():
    t = table()
    t.to_parquet(RAW / "sitting_out.parquet")
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(chance, [(s, c) for c in (BASIC, BASIC + SCHEDULE) for s in SEASONS], chunksize=1)
        t["basic"], t["full"] = (pd.concat([p for n, p in res if n == k]) for k in (len(BASIC), len(BASIC + SCHEDULE)))
        t = t[t.season >= 2022]
        k = t.minutes >= 15
        repeat = np.where(t.out_last.astype(bool), t.available[t.out_last.astype(bool)].mean(), t.available[~t.out_last.astype(bool)].mean())
        rng = np.random.default_rng(0)
        for split, j in (("2022-23 to 2024-25", k & (t.season <= 2024)), ("later", k & (t.season > 2024))):
            y = t.available[j] > 0
            print(f"{split}: {j.sum()} players usually playing 15+ minutes, {1 - y.mean():.1%} sat out")
            for n, q in (("same as last game", repeat), ("model, absences only", t.basic), ("model, with age and schedule", t.full)):
                q = pd.Series(np.asarray(q), index=t.index)[j]
                print(f"  {n:30s} right {((q >= .5) == y).mean():.4f} log loss {score(q, y).mean():.4f}")
            print("   ", change("age and schedule against absences only", pd.Series(score(t.full[j], y), t.index[j]), pd.Series(score(t.basic[j], y), t.index[j]), t.date[j], rng))
        chances = {key: dict(zip(g.player_id, g.full)) for key, g in t.groupby(["game_id", "team"])}
        d = dict(pool.map(build, [("known", None, .5, False), ("last game's absences", None, .5, False), ("most likely lineup", chances, .5, False), ("weighted by chance", chances, .1, True)], chunksize=1))
    f = d["known"].f.set_index("game_id")
    frames = {}
    for n in ("last game's absences", "most likely lineup", "weighted by chance", "known"):
        m = blend_like_daily(d["known"], d[n], SEASONS)
        frames[n] = pd.DataFrame({"margin": m, "odds": m / 7.5})
    report(frames, f, "last game's absences")

    # age in the minutes model
    m = pd.read_parquet(RAW / "minutes.parquet")
    m["age"] = (m.date - m.player_id.map(birthdays())).dt.days / 365.25
    m["old_b2b"] = (m.age - 27).clip(lower=0) * m.b2b
    now, new = (predict(m, c) for c in (ALL, [*ALL, "age", "old_b2b"]))
    for split, j in (("2022-23 to 2024-25", m.season.between(2022, 2024)), ("later", m.season > 2024)):
        j &= m.expected >= 12
        a, b = ((v - m.actual).abs()[j] for v in (now, new))
        print(f"minutes, {split}: miss {a.mean():.3f},", change("with age", b, a, m.date[j], rng))


if __name__ == "__main__":
    main()
