"""Do player ages add accuracy? Young players improve and older ones decline, and past seasons do not show it yet.

Birth dates come from Wikidata (public domain, CC0) and are kept in raw/birthdays.csv. Run after experiments.travel_tenure.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
import requests

from experiments.extra_factors import compare
from experiments.player_stats import SEASONS
from experiments.player_stats import compare as change
from nba_predictor.fetch import RAW
from nba_predictor.player_stats import STATS, inputs, predict

QUERY = "SELECT ?id ?dob ?prec WHERE { ?p wdt:P3647 ?id; p:P569/psv:P569 [wikibase:timeValue ?dob; wikibase:timePrecision ?prec]. }"
AGENT = "one-off-stats-research-script/1.0 (single query, no crawling)"


def birthdays():
    path = RAW / "birthdays.csv"
    if not path.exists():
        r = requests.get("https://query.wikidata.org/sparql", params={"query": QUERY}, headers={"Accept": "text/csv", "User-Agent": AGENT}, timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)
    b = pd.read_csv(path)
    b = b[b.prec >= 11].assign(id=lambda t: pd.to_numeric(t.id, errors="coerce"), dob=lambda t: pd.to_datetime(t.dob.str[:10], errors="coerce")).dropna()
    b = b[b.groupby("id").dob.transform("nunique") == 1]  # conflicting dates are left blank
    return b.drop_duplicates("id").set_index(b.drop_duplicates("id").id.astype(int)).dob


def by_team(m):
    """Weighted by expected minutes. The early versions fade over the season, as results take over from last year's."""
    n = m.groupby(["season", "team"]).date.transform("min")
    early = 0.5 ** ((m.date - n).dt.days / 45)
    v = {"age": m.age, "age_sq": (m.age - 27) ** 2, "young": (m.age < 23).astype(float).mask(m.age.isna()), "old": (m.age >= 33).astype(float).mask(m.age.isna())}
    v |= {f"{c}_early": x * early for c, x in {"rise": 27 - m.age, "young": v["young"], "old": v["old"]}.items()}
    v |= {"old_b2b": v["old"] * m.b2b}
    key = [m.game_id, m.team]
    return pd.DataFrame({c: (x * m.expected).groupby(key).sum(min_count=1) / m.expected.where(x.notna()).groupby(key).sum(min_count=1) for c, x in v.items()})


GROUPS = {"Average age": ["age", "age_sq"], "Shares of young and older players": ["young", "old"],
          "Age early in the season": ["rise_early", "young_early", "old_early"], "Older players on back-to-backs": ["old", "old_b2b"]}


def fit(job):
    s, season, cols = job
    t = pd.read_parquet(RAW / "player_stats_age.parquet")
    return s, len(cols), predict(t, s, season, columns=inputs(s) + cols)


def main():
    dob = birthdays()
    m = pd.read_parquet(RAW / "minutes.parquet", columns=["game_id", "team", "player_id", "date", "season", "expected", "b2b"])
    m["age"] = (m.date - m.player_id.map(dob)).dt.days / 365.25
    known = m.expected.where(m.age.notna(), 0).groupby(m.season).sum() / m.groupby("season").expected.sum()
    print("share of expected minutes with a known age", known.round(3).to_dict())
    f = pd.read_parquet(RAW / "features_known.parquet", columns=["game_id", "home", "away"])
    x = by_team(m)
    h, a = (x.reindex(pd.MultiIndex.from_arrays([f.game_id, f[c]])).set_index(pd.Index(f.game_id)) for c in ("home", "away"))
    compare(h - a, {"Daily blend": ([], "margin")} | {n: (c, "margin") for n, c in GROUPS.items()} | {"All ages": (list(dict.fromkeys(sum(GROUPS.values(), []))), "margin")})

    t = pd.read_parquet(RAW / "player_stats.parquet").merge(m[["game_id", "team", "player_id", "age"]], on=["game_id", "team", "player_id"], how="left")
    t.to_parquet(RAW / "player_stats_age.parquet")
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(fit, [(s, y, c) for y in reversed(SEASONS) for s in STATS for c in ([], ["age"])], chunksize=1)
    rng = np.random.default_rng(0)
    for s, label in STATS.items():
        now, new = (pd.concat([v for q, n, v in res if q == s and n == k]) for k in (0, 1))
        r = t.loc[now.index]
        k = r.expected >= 12
        young = k & (r.age < 23) & (r.season_games < 25)
        for split, j in (("2022-23 to 2024-25", k & (r.season <= 2024)), ("later", k & (r.season > 2024)), ("under 23, first 25 games", young)):
            e, ref = ((p - r[s]).abs()[j] for p in (new, now))
            print(f"{label}, {split}: {j.sum()} player-games, error {ref.mean():.3f} now,", change("change", e, ref, r.date[j], rng))


if __name__ == "__main__":
    main()
