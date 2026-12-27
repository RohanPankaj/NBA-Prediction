"""How often do players listed as questionable play, and does using that chance help?

Reads one official injury report per game day, published at 5:30 p.m. ET (5 p.m. before the file names changed),
and rebuilds the expected lineups from it in several ways. Run ``download`` first; it goes slowly on purpose.
"""
import re
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import requests
from scipy.special import expit

from experiments.compare_players import load_players
from experiments.extra_factors import blend_like_daily
from nba_predictor import parse
from nba_predictor.fetch import RAW
from nba_predictor.injuries import CODES, STATUSES, URL, read_rows
from nba_predictor.player_models import PlayerData
from nba_predictor.players import PlayerReplay, build
from nba_predictor.predict import plain

DIR = RAW / "injury_reports"
SEASONS = (2025, 2026)
PAUSE = 2.0  # seconds between files


def game_days():
    games, _, _ = parse.load()
    return games[games.season.isin(SEASONS)].date.drop_duplicates().sort_values()


def download():
    DIR.mkdir(exist_ok=True)
    refused = 0
    for day in game_days():
        path = DIR / f"{day:%Y-%m-%d}.pdf"
        if path.exists():
            continue
        for stamp in (("05PM", "05_30PM") if day < pd.Timestamp("2025-12-20") else ("05_30PM", "05PM")):
            r = requests.get(URL.format(f"{day:%Y-%m-%d}_{stamp}"), timeout=30)
            time.sleep(PAUSE)
            if r.ok and r.content[:4] == b"%PDF":
                path.write_bytes(r.content)
                refused = 0
                break
        else:
            refused += 1
            print("no report", day.date(), r.status_code, flush=True)
            if refused >= 5:
                sys.exit("five days in a row without a report, stopping")


def read(path):
    """Rows (date, team, player, status) for the evening games of the report's own day."""
    day, out, on_day, late, team, seen = path.stem, [], False, False, None, set()
    want = pd.Timestamp(day).strftime("%m/%d/%Y")
    for game_date, clock, _, name, player, status, _ in read_rows(path.read_bytes()):
        if re.fullmatch(r"\d\d/\d\d/\d{4}", game_date):
            on_day = game_date == want
        t = re.match(r"(\d\d):(\d\d)", clock)
        if t:
            late = 6 <= int(t[1]) <= 11
        if name in CODES:
            team = CODES[name]
        if on_day and late and team:
            if "NOTYETSUBMITTED" in (player + status).replace(" ", ""):
                continue
            if team not in seen:
                seen.add(team)
                out.append((day, team, "", ""))
            if status in STATUSES and "," in player:
                last, first = player.split(",", 1)
                out.append((day, team, plain(f"{first} {last}"), status))
    return out


def statuses():
    path = RAW / "injury_statuses.parquet"
    if not path.exists():
        with get_context("spawn").Pool(4) as pool:
            rows = [r for part in pool.imap_unordered(read, sorted(DIR.glob("*.pdf")), chunksize=4) for r in part]
        pd.DataFrame(rows, columns=["date", "team", "player", "status"]).drop_duplicates(["date", "team", "player"]).to_parquet(path)
    s = pd.read_parquet(path)
    return s.assign(date=pd.to_datetime(s.date))


def outcomes():
    """Everyone on a covered team's list, with status and what then happened."""
    games, _, players = parse.load()
    p = players.merge(games[["game_id", "date", "season"]], on="game_id")
    s = statuses()
    p = p.merge(s[s.player == ""][["date", "team"]], on=["date", "team"])
    p["player"] = p.name.map(plain)
    p = p.merge(s[s.player != ""], on=["date", "team", "player"], how="left")
    return p.assign(status=p.status.fillna("Not listed"))


class ReportReplay(PlayerReplay):
    """Expected lineups as the report showed them, for the games it covers."""
    given = {}  # (game_id, team) -> {player_id: share of usual minutes, 0 if ruled out}

    def lineup(self, code, date, listing):
        g = self.given.get((self.game_id, code))
        if g is None or listing is None:
            return super().lineup(code, date, listing)
        share = {p["player_id"]: g.get(p["player_id"], 1.0) for p in listing}
        men = {i: self.players[i] for i in share if i in self.players and self.players[i].games}
        self.minutes = {(self.game_id, code): {i: share[i] * (m.min + m.recent_min) / 2 for i, m in men.items()}}
        out = super().lineup(code, date, [{**p, "active": share[p["player_id"]] > 0} for p in listing])
        self.minutes = {}
        return out


def rebuilt(job):
    name, table = job
    ReportReplay.given = table
    games, teams, players = parse.load()
    k = games.season >= 2019
    games = games[k].reset_index(drop=True)
    teams, players = teams[teams.game_id.isin(games.game_id)], players[players.game_id.isin(games.game_id)]
    f, _ = build(games, teams, players, replay=ReportReplay)
    new = PlayerData(f, np.stack(build.replay.nodes), np.stack(build.replay.edges))
    return name, blend_like_daily(load_players(), new, SEASONS)


def main():
    o = outcomes()
    o["played"] = o["min"] > 0
    usual = o.sort_values("date").groupby("player_id")["min"]
    o["usual"] = usual.transform(lambda s: s.where(s > 0).shift().ffill().rolling(10, min_periods=3).mean())
    r = o[(o.usual >= 12)]
    first = r.season == 2025  # chances are learned on 2025-26, so 2026-27 checks them
    t = r.groupby(["season", "status"]).agg(players=("played", "size"), played=("played", "mean"))
    t["minutes_if_played"] = r[r.played].groupby(["season", "status"]).apply(lambda x: x["min"].sum() / x.usual.sum())
    print(t.round(3))
    chance = r[first].groupby("status").played.mean()
    held = (r[first & r.played].groupby("status")["min"].sum() / r[first & r.played].groupby("status").usual.sum()).reindex(chance.index).fillna(1.0)
    norm = chance["Not listed"] * held["Not listed"]
    print("share of usual minutes to expect:", (chance * held / norm).round(3).to_dict())

    def table(fn):
        return {k: {i: fn(s, a) for i, s, a in zip(g.player_id, g.status, g.active)} for k, g in o.groupby(["game_id", "team"])}

    out = {"Out", "Doubtful"}
    modes = {
        "Questionable players all play": lambda s, a: float(s not in out),
        "Questionable players all sit": lambda s, a: float(s not in out | {"Questionable"}),
        "Questionable players weighted by their chance": lambda s, a: 0.0 if s in out else float(min(chance.get(s, 1) * held.get(s, 1) / norm, 1)) if s == "Questionable" else 1.0,
        "Actual inactive list": lambda s, a: float(a),
    }
    with get_context("spawn").Pool(4) as pool:
        preds = dict(pool.map(rebuilt, [(n, table(fn)) for n, fn in modes.items()], chunksize=1))
    f = load_players().f.set_index("game_id")
    both = o.groupby("game_id").team.nunique()
    some = o[(o.status == "Questionable") & (o.usual >= 12)].game_id.unique()
    ids = both.index[both == 2]
    rng = np.random.default_rng(0)
    for label, k in (("all covered games", ids), ("games with a questionable rotation player", ids[ids.isin(some)])):
        g, base = f.loc[k], None
        print(f"\n{label}: {len(k)}")
        for n, p in preds.items():
            p = p.loc[k]
            q, win = expit(p / 7.4).clip(.001, .999), g.margin > 0
            loss = -np.log(np.where(win, q, 1 - q))
            base = loss if base is None else base
            v = loss - base
            lo, hi = np.quantile(v[rng.integers(0, len(v), (3000, len(v)))].mean(1), [.025, .975])
            print(f"{n:46s} winners {((p > 0) == win).mean():.4f} log loss {loss.mean():.4f} ({v.mean():+.4f}, {lo:+.4f} to {hi:+.4f}) margin {(g.margin - p).abs().mean():.3f}")


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else main()
