"""Does a pair of teammates' record together repeat? If chemistry is real, it should.

Splits the games with play-by-play in two, rates players in each half separately, and compares every
pair's margin beyond those ratings between the halves.
"""
import numpy as np
import pandas as pd

from nba_predictor import parse
from nba_predictor.chemistry import RIDGE, stints


def half(ids):
    slot, rows = {}, []
    for g in ids:
        for sec, h, a, ph, pa in stints(g):
            idx = [slot.setdefault(p, len(slot)) for p in h + a]
            rows.append((idx, sec / 2880, ph - pa))
    n = len(slot)
    a, b = RIDGE * np.eye(n), np.zeros(n)
    sign = np.array([1.0] * 5 + [-1.0] * 5)
    for idx, t, m in rows:
        a[np.ix_(idx, idx)] += t * np.outer(sign, sign)
        b[idx] += sign * (m - 2.3 * t)
    r = np.linalg.solve(a, b)
    names, pair = {v: k for k, v in slot.items()}, {}
    for idx, t, m in rows:
        e = m - 2.3 * t - t * (r[idx] @ sign)
        for side, s in ((idx[:5], 1), (idx[5:], -1)):
            for i in range(5):
                for j in range(i):
                    k = tuple(sorted((names[side[i]], names[side[j]])))
                    v = pair.setdefault(k, [0.0, 0.0])
                    v[0] += t * 48
                    v[1] += s * e
    return without_individuals(pair), {names[i]: r[i] for i in range(n)}


def without_individuals(pair):
    """Remove what each player brings to all his pairs, so only the pairing itself is left."""
    ids = {p: i for i, p in enumerate({p for k in pair for p in k})}
    i, j = (np.array([ids[k[s]] for k in pair]) for s in (0, 1))
    w = np.array([v[0] for v in pair.values()])
    y = np.array([v[1] for v in pair.values()]) / w
    n = len(ids)
    a = np.zeros((n, n))
    np.add.at(a, (i, i), w), np.add.at(a, (j, j), w), np.add.at(a, (i, j), w), np.add.at(a, (j, i), w)
    b = np.zeros(n)
    np.add.at(b, i, w * y), np.add.at(b, j, w * y)
    e = np.linalg.solve(a + 1e-3 * np.eye(n), b)
    return {k: [ww, ww * (yy - e[p] - e[q])] for k, ww, yy, p, q in zip(pair, w, y, i, j)}


def compare(a, b, label, rng):
    (pa, ra), (pb, rb) = a, b
    for need in (100, 200, 400):
        k = [p for p in pa if p in pb and min(pa[p][0], pb[p][0]) >= need]
        if len(k) < 40:
            continue
        x, y = (np.array([d[p][1] / d[p][0] * 48 for p in k]) for d in (pa, pb))
        c = np.corrcoef(x, y)[0, 1]
        bs = [np.corrcoef(x[i], y[i])[0, 1] for i in rng.integers(0, len(k), (2000, len(k)))]
        print(f"{label}: pairs with {need}+ shared minutes in both halves: {len(k)}, correlation {c:+.3f} ({np.quantile(bs, .025):+.3f} to {np.quantile(bs, .975):+.3f}), typical size {x.std():.1f} points per 48")
    k = [p for p in ra if p in rb]
    print(f"{label}: for comparison, single-player ratings correlate {np.corrcoef([ra[p] for p in k], [rb[p] for p in k])[0, 1]:+.3f}")


if __name__ == "__main__":
    games, _, _ = parse.load()
    rng = np.random.default_rng(0)
    s = games[games.season == 2025].game_id.tolist()
    s = [g for g in s if stints(g)]
    compare(half(s[::2]), half(s[1::2]), "2025-26 odd against even games", rng)
    now = [g for g in games[games.season == 2026].game_id if stints(g)]
    compare(half(s), half(now), "2025-26 against 2026-27", rng)
