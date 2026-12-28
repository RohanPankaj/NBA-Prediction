"""Sharper predictions that morning: the 11 a.m. injury report, each player's chance of playing, and who picks up the minutes.

``download`` slowly saves one official report per game day, published at 11 a.m. ET. The rest compares ways of using it:
as the daily predictor does, with a learned chance for each player, and averaged over lineups drawn from those chances.
``train`` saves the model of the chances for the daily predictor.
Run after experiments.heights and experiments.sitting_out.
"""
import re
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import requests

from experiments.combined import report
from experiments.extra_factors import blend_like_daily
from experiments.heights import heights
from experiments.tune import tables
from nba_predictor import availability, features, players
from nba_predictor.fetch import RAW
from nba_predictor.injuries import CODES, STATUSES, URL, read_rows
from nba_predictor.player_models import PlayerData
from nba_predictor.predict import plain

DIR = RAW / "injury_reports_morning"
SEASONS = [2026, 2025, 2024, 2023, 2022]
UNTOUCHED = pd.Timestamp("2026-12-28")
SCORED = [2023, 2024, 2025, 2026]  # 2022-23 only teaches what each status means
KNOWN = RAW / "morning_known.pkl"
DRAWS = 12
PAUSE = 2.0


def download():
    DIR.mkdir(exist_ok=True)
    games, _, _ = tables()
    refused = 0
    for season in SEASONS:
        for day in games.date[(games.season == season) & (games.date < UNTOUCHED)].drop_duplicates().sort_values():
            path = DIR / f"{day:%Y-%m-%d}.pdf"
            if path.exists():
                continue
            for stamp in (("11AM", "11_00AM") if day < pd.Timestamp("2025-12-20") else ("11_00AM", "11AM")):
                r = requests.get(URL.format(f"{day:%Y-%m-%d}_{stamp}"), timeout=30)
                time.sleep(PAUSE)
                if r.ok and r.content[:4] == b"%PDF":
                    path.write_bytes(r.content)
                    refused = 0
                    break
            else:
                refused += 1
                print("no report", day.date(), r.status_code, flush=True)
                if refused >= 6:
                    sys.exit("six days in a row without a report, stopping")


def read(path):
    """Rows (date, team, player, status) for that day's games. A team that has reported also gets a row without a player."""
    want, out, on_day, team, seen = pd.Timestamp(path.stem).strftime("%m/%d/%Y"), [], False, None, set()
    for game_date, _, _, name, player, status, reason in read_rows(path.read_bytes()):
        if re.fullmatch(r"\d\d/\d\d/\d{4}", game_date):
            on_day = game_date == want
        team = CODES.get(name, team)
        if not on_day or team is None or "NOTYETSUBMITTED" in (player + status + reason).replace(" ", ""):
            continue
        if team not in seen:
            seen.add(team)
            out.append((path.stem, team, "", ""))
        if status in STATUSES and "," in player:
            last, first = player.split(",", 1)
            out.append((path.stem, team, plain(f"{first} {last}"), status))
    return out


def statuses():
    path = RAW / "injury_statuses_morning.parquet"
    files = sorted(DIR.glob("*.pdf"))
    if not path.exists() or pd.read_parquet(path).date.nunique() < len(files) - 5:
        with get_context("spawn").Pool(4) as pool:
            rows = [r for part in pool.imap_unordered(read, files, chunksize=4) for r in part]
        pd.DataFrame(rows, columns=["date", "team", "player", "status"]).drop_duplicates(["date", "team", "player"]).to_parquet(path)
    s = pd.read_parquet(path)
    return s.assign(date=pd.to_datetime(s.date))


def listed():
    """The sitting-out table with what the morning report said: a status, "Not listed", "Not in" (team yet to report) or "No report"."""
    t = pd.read_parquet(RAW / "sitting_out.parquet")
    names = tables()[2].drop_duplicates("player_id", keep="last").set_index("player_id").name
    s = statuses()
    t["player"] = t.player_id.map(names).map(plain)
    t = t.merge(s[s.player != ""], on=["date", "team", "player"], how="left")
    in_ = pd.MultiIndex.from_frame(t[["date", "team"]]).isin(pd.MultiIndex.from_frame(s[s.player == ""][["date", "team"]]))
    t["status"] = np.where(in_, t.status.fillna("Not listed"), np.where(t.date.isin(s.date), "Not in", "No report"))
    return t


def chance(job):
    season, use_report = job
    t = pd.read_parquet(RAW / "morning.parquet")
    if not use_report:
        t["status"] = "No report"
    te = t.season == season
    return use_report, pd.Series(availability.fit(t[t.season < season]).predict_proba(availability.inputs(t[te]))[:, 1], index=t.index[te])


def train():
    """The model the daily predictor uses, from every game before the untouched ones."""
    t = listed()
    availability.fit(t[t.date < UNTOUCHED]).booster_.save_model(str(availability.MODEL))


def pickup_inputs(own, total, vacated, alike):
    return np.column_stack([np.ones(len(own)), own, own ** 2, own * total, total, vacated, own * vacated, alike, own * alike])


class Morning(players.PlayerReplay):
    """Lineups from ``given``: {(game_id, team): {player_id: 1 plays, 0 sits}}; ``rule`` shares out absent players' minutes."""
    given, rule, size, log = {}, None, {}, None

    def lineup(self, code, date, listing):
        key = self.game_id, code
        g = self.given.get(key)
        t = self.teams[code]
        kept, mode = t.roster, self.availability
        if g is not None:
            t.roster, self.availability = {q: g.get(q, float(not o)) < .5 for q, o in kept.items()}, "last"
        if self.availability == "last" or listing is None:
            pool = [(q, not o) for q, o in t.roster.items()]
        else:
            pool = [(p["player_id"], p["active"]) for p in listing]
        s, known = features.RECENT_MINUTES_SHARE, {}
        for q, on in pool:
            p = self.players.get(q)
            if p and p.games:
                known[q] = (1 - s) * p.min + s * p.recent_min, on, (date - p.last).days
        out = [(q, v[0]) for q, v in known.items() if not v[1] and v[2] <= 45]
        ids = [q for q, v in known.items() if v[1]]
        if ids and (self.rule is not None or self.log is not None):
            own = np.array([known[q][0] for q in ids])
            place = np.array([self.size.get(q, 2.) for q in ids])
            alike = np.array([sum(v * max(0, 1 - abs(self.size.get(q, 2.) - z) / 1.5) for q, v in out) for z in place])
            x = pickup_inputs(own, np.full(len(own), np.sort(own)[-13:].sum()), np.full(len(own), sum(v for _, v in out)), alike)
            if self.log is not None:
                self.log += [(*key, q, *r) for q, r in zip(ids, x)]
            if self.rule is not None:
                self.minutes = {key: dict(zip(ids, np.maximum(x @ self.rule, 0)))}
        result = super().lineup(code, date, listing)
        t.roster, self.availability, self.minutes = kept, mode, {}
        return result


def build(job):
    name, given, rule, log = job
    Morning.given, Morning.rule, Morning.log = given or {}, rule, [] if log else None
    Morning.size = heights().place.dropna().to_dict()
    f, _ = features.build(*tables(), replay=Morning)
    r = features.build.replay
    return name, PlayerData(f, np.stack(r.nodes), np.stack(r.edges)), Morning.log


def pickup_rule(log):
    """How many minutes each available player gets, given who is out. Fitted on seasons before 2022-23, scored after."""
    x = pd.DataFrame(log).rename(columns={0: "game_id", 1: "team", 2: "player_id"})
    g, _, p = tables()
    x = x.merge(p[["game_id", "team", "player_id", "min"]], on=["game_id", "team", "player_id"]).merge(g[["game_id", "season", "date"]], on="game_id")
    side = [x.game_id, x.team]
    x["actual"] = x["min"] * 240 / x["min"].groupby(side).transform("sum")
    a, tr = x[list(range(3, 12))].to_numpy(float), (x.season < 2022).to_numpy()
    rule = np.linalg.lstsq(a[tr], x.actual[tr], rcond=None)[0]

    def shared(v):
        v = pd.Series(np.maximum(v, 0), x.index)
        v = v.where(v.groupby(side).rank(ascending=False, method="first") <= 13, 0)
        for _ in range(4):
            v = (v * 240 / v.groupby(side).transform("sum")).clip(upper=38)
        return v

    now, new = shared(a[:, 1]), shared(a @ rule)
    k = (x.season >= 2022) & (a[:, 1] >= 12)
    for n, j in (("all", k), ("30+ usual minutes missing", k & (a[:, 5] >= 30)), ("60+ missing", k & (a[:, 5] >= 60))):
        print(f"minutes, {n:26s} miss now {(now - x.actual)[j].abs().mean():.3f} with the pick-up rule {(new - x.actual)[j].abs().mean():.3f} ({j.sum()} player games)")
    return rule


def margins(job):
    """Blend margins with these lineups: trained on games with the real absences, as the daily predictor is."""
    name, given = job
    _, new, _ = build((name, given, None, False))
    return name, blend_like_daily(pd.read_pickle(KNOWN), new, SCORED)


def lineups(t, plays):
    return {k: dict(zip(g.player_id, g.plays)) for k, g in t.assign(plays=np.asarray(plays, float)).groupby(["game_id", "team"])}


def main():
    t = listed()
    t.to_parquet(RAW / "morning.parquet")
    covered = t[t.status != "No report"]
    print("game days with a report", covered.groupby("season").date.nunique().to_dict())
    usual = covered[covered.minutes >= 12]
    print(usual.groupby(["status", "season"]).available.agg(["mean", "size"]).unstack().round(2).to_string())
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(chance, [(s, r) for r in (False, True) for s in SCORED], chunksize=1)
        t["guess"], t["chance"] = (pd.concat([p for r, p in res if r == use]) for use in (False, True))
        t = t[t.season.isin(SCORED) & (t.status != "No report")]
        # what the daily predictor does: out and doubtful sit, everyone else plays, and a team not in yet repeats its last game
        rule = np.where(t.status == "Not in", 1. - t.out_last, ~t.status.isin(["Out", "Doubtful"]))
        for n, j in (("2023-24 and 2024-25", t.season <= 2024), ("later", t.season > 2024)):
            j &= t.minutes >= 15
            y = t.available[j] > 0
            right = {"last game's absences": 1 - t.out_last, "as the daily predictor": rule, "chance without the report": t.guess >= .5, "chance with the report": t.chance >= .5}
            loss = lambda q: -np.log(np.where(y, q, 1 - q).clip(.005)).mean()
            print(n, {k: round(float((np.asarray(v, float)[j] == y).mean()), 4) for k, v in right.items()}, "log loss of the chances", round(loss(t.guess[j]), 4), round(loss(t.chance[j]), 4))
        jobs = {"as the daily predictor": rule, "last game's absences": 1. - t.out_last,
                "report, guesses for teams not in": np.where(t.status == "Not in", t.guess >= .5, rule),
                "chance with the report, likeliest": t.chance >= .5} | {f"draw {k}": v for k, v in enumerate(availability.drawn(t.chance, DRAWS))}
        pd.to_pickle(build(("known", None, None, False))[1], KNOWN)
        preds = dict(pool.imap_unordered(margins, [("actual absences", None), *((n, lineups(t, v)) for n, v in jobs.items())]))
    f = pd.read_pickle(KNOWN).f.set_index("game_id")
    preds["average over drawn lineups"] = sum(preds.pop(f"draw {k}") for k in range(DRAWS)) / DRAWS
    m = pd.DataFrame(preds)
    m.join(f[["date", "season", "margin"]].rename(columns={"margin": "real"})).to_parquet(RAW / "predictions_morning.parquet")
    m = m[m.index.isin(t.game_id) & (f.date.reindex(m.index) < UNTOUCHED)]
    report({n: pd.DataFrame({"margin": m[n], "odds": m[n] / 7.5}) for n in m}, f, "as the daily predictor")


if __name__ == "__main__":
    {"download": download, "train": train}.get("".join(sys.argv[1:]), main)()
