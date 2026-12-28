"""Does height add accuracy: against others in the same position, and as a size matchup between the two teams?

Heights and positions come from Wikidata (CC0) and are kept in raw/heights.csv. Run after experiments.player_stats.
"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
import requests

from experiments.ages import AGENT
from experiments.extra_factors import compare
from experiments.player_stats import SEASONS
from experiments.player_stats import compare as change
from nba_predictor.fetch import RAW
from nba_predictor.player_stats import STATS, inputs, predict

QUERY = """SELECT ?id ?h ?pos WHERE { ?p wdt:P3647 ?id. OPTIONAL{?p p:P2048/psn:P2048/wikibase:quantityAmount ?h}
OPTIONAL{?p wdt:P413/rdfs:label ?pos. FILTER(LANG(?pos)="en")} }"""
PLACES = ["point guard", "shooting guard", "small forward", "power forward", "center"]
GROUPS = {"Average height": ["tall"], "Height against others in the position": ["relative"], "Tallest two in the rotation": ["top"],
          "Height, by role": ["tall_guard", "tall_wing", "tall_big"]}
OWN = ["height", "relative", "opp_tall", "opp_top", "over_opponent"]


def heights():
    path = RAW / "heights.csv"
    if not path.exists():
        r = requests.get("https://query.wikidata.org/sparql", params={"query": QUERY}, headers={"Accept": "text/csv", "User-Agent": AGENT}, timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)
    t = pd.read_csv(path)
    t["id"] = pd.to_numeric(t.id, errors="coerce")
    t = t.dropna(subset=["id"]).assign(place=lambda t: t.pos.map({p: i for i, p in enumerate(PLACES)}))
    return t.groupby(t.id.astype(int)).agg(height=("h", "median"), place=("place", "mean"))  # several positions: the average place


def main():
    m = pd.read_parquet(RAW / "minutes.parquet", columns=["game_id", "team", "player_id", "date", "season", "expected"]).join(heights(), on="player_id")
    m["height"] = m.height * 100
    # the usual height for the position, from players of earlier seasons and this one, never from results
    known = m.drop_duplicates("player_id").dropna(subset=["height", "place"])
    slope = np.polyfit(known.place, known.height, 2)
    m["relative"] = m.height - np.polyval(slope, m.place)
    print("share of expected minutes with a height", round(m.expected[m.height.notna()].sum() / m.expected.sum(), 3), "and a position",
          round(m.expected[m.place.notna()].sum() / m.expected.sum(), 3), "| usual height by position, cm", np.polyval(slope, range(5)).round(1))
    key = [m.game_id, m.team]
    mean = lambda v, w: (v * w).groupby(key).sum(min_count=1) / w.where(v.notna()).groupby(key).sum(min_count=1)
    core = m.expected.where(m.expected >= 12)
    team = pd.DataFrame({"tall": mean(m.height, m.expected), "relative": mean(m.relative, m.expected),
                         "top": m.height.where(core.notna()).groupby(key).apply(lambda v: v.nlargest(2).mean())}
                        | {f"tall_{n}": mean(m.height.where(m.place.between(a, b)), m.expected) for n, a, b in (("guard", 0, 1), ("wing", 1.01, 2.99), ("big", 3, 4))})
    f = pd.read_parquet(RAW / "features_known.parquet", columns=["game_id", "home", "away"])
    h, a = (team.reindex(pd.MultiIndex.from_arrays([f.game_id, f[c]])).set_index(pd.Index(f.game_id)) for c in ("home", "away"))
    compare(h - a, {"Daily blend": ([], "margin")} | {n: (c, "margin") for n, c in GROUPS.items()} | {"All heights": (sum(GROUPS.values(), []), "margin")})

    t = pd.read_parquet(RAW / "player_stats.parquet").merge(m[["game_id", "team", "player_id", "height", "relative"]], on=["game_id", "team", "player_id"], how="left")
    t = t.merge(team[["tall", "top"]].add_prefix("opp_").reset_index(names=["game_id", "opp"]), on=["game_id", "opp"], how="left")
    t["over_opponent"] = t.height - t.opp_tall
    t.to_parquet(RAW / "player_stats_height.parquet")
    with get_context("spawn").Pool(4) as pool:
        res = pool.map(fit, [(s, y, c) for y in reversed(SEASONS) for s in STATS for c in ([], OWN)], chunksize=1)
    rng = np.random.default_rng(0)
    for s, label in STATS.items():
        now, new = (pd.concat([v for q, n, v in res if q == s and n == k]) for k in (0, len(OWN)))
        r = t.loc[now.index]
        for split, j in (("2022-23 to 2024-25", r.season <= 2024), ("later", r.season > 2024)):
            j = j & (r.expected >= 12)
            e, ref = ((p - r[s]).abs()[j] for p in (new, now))
            print(f"{label}, {split}: {j.sum()} player-games, error {ref.mean():.3f} now,", change("change", e, ref, r.date[j], rng))


def fit(job):
    s, season, cols = job
    t = pd.read_parquet(RAW / "player_stats_height.parquet")
    return s, len(cols), predict(t, s, season, columns=inputs(s) + cols)


if __name__ == "__main__":
    main()
