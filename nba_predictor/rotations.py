"""Expected minutes for everyone available, worked out for the whole team at once.

Two models are averaged. A small attention network reads all of a team's available and missing players together and splits 240
minutes between them. LightGBM predicts each player alone. Both see the inputs of minutes.py plus the ones made here, of which
the most useful is what each player did in past games when much the same teammates were available.

The network's weights are in rotations.npz, made by ``python -m experiments.rotations train``.
"""
import numpy as np
import pandas as pd
from scipy.special import erf, softmax

from . import minutes
from .parse import ROOT

MODEL = ROOT / "nba_predictor" / "rotations.npz"
SIDE, KEY = ["game_id", "team"], ["game_id", "team", "player_id"]
MEN, MISSING = 17, 8  # available and missing players read per team
NET_SHARE, MOST = 0.7, 48  # weight of the network against LightGBM; nobody is given more minutes than MOST
POSITION = {"PG": 1, "SG": 2, "SF": 3, "PF": 4, "C": 5}
# guesses a position from assists, blocks, threes tried, steals, rebounds and offensive rebounds per 36 minutes, then their
# square roots, for players who rarely start. Fitted on starters before 2022-23.
POSITION_RULE = (2.2208, -.1821, -.1611, -.1165, .1169, .1607, -.2922, -.3037, .9335, .1603, -.9905, .4594, .6416)
SIMILAR = (12, 25, 12, .9)  # games at which the past counts half, minutes of different teammates at which it counts 1/e (overall and near his position), width of a position
TEAMMATES = ["sim", "sim_n", "simpos", "vac", "vac_d", "vacpos", "vacpos_d", "comp", "comp_d", "better_pos", "same_pos_n", "av_sum", "share10"]
FORM = ["e1", "e3", "e6", "e25", "raw_last", "med5", "med10", "max10", "min5", "seas_mean", "seas_n", "prev_seas", "last_st", "last_mg", "last_pf", "last_injx",
        "last_dnpinj", "st3", "as_st", "as_bn", "missed", "since_ret", "ret_len", "prev_inj", "prev_gl", "load7", "load3", "pos", "gs36", "gs36f", "pm36", "u4", "u10"]
NEW = [*FORM, *TEAMMATES, "gs36_rk", "u10_rk"]
COLUMNS = [*minutes.ALL, *NEW]
GONE = ["u4", "u10", "gs36", "pm36", "missed", "pos"]  # what is known of a missing player


def past(s, who, half_life, keep=False):
    """Decayed average of the values before each row. ``keep`` carries it over rows without a value instead of fading them."""
    return s.groupby(who).transform(lambda v: v.ewm(halflife=half_life, ignore_na=keep).mean().shift())


def form(p):
    """Inputs from each player's own past, for every listed player. ``p`` is in date order."""
    who, on = p.player_id, p["min"] >= 1
    p["u4"], p["u10"] = past(p.actual.where(on), who, 4, True), past(p.actual.where(on), who, 10, True)
    rate = lambda s, h=20, prior=3: 36 * past(s.where(on), who, h, True) / (past(p["min"].where(on), who, h, True) + prior)
    r = pd.DataFrame({"ast": rate(p.ast), "blk": rate(p.blk), "fg3a": rate(p.fg3a), "stl": rate(p.stl), "reb": rate(p.oreb + p.dreb), "oreb": rate(p.oreb)}).fillna(0)
    guess = np.clip(np.column_stack([np.ones(len(r)), r, np.sqrt(r)]) @ POSITION_RULE, 1, 5)
    spot = p.position.map(POSITION).astype(float)
    seen = spot.notna().astype(float).groupby(who).transform(lambda s: s.shift().cumsum()).fillna(0)
    p["pos"] = (past(spot, who, 15, True).fillna(0) * seen + guess * 4) / (seen + 4)
    score = p.pts + .4 * p.fgm - .7 * p.fga - .4 * (p.fta - p.ftm) + .7 * p.oreb + .3 * p.dreb + p.stl + .7 * p.ast + .7 * p.blk - .4 * p.pf - p.tov
    p["gs36"], p["gs36f"], p["pm36"] = rate(score, 25, 6), rate(score, 5, 6), rate(p.pm, 25, 20)
    reason = p.reason.fillna("")
    p["hurt"] = (reason.eq("DNP_INJURY") & (p["min"] > 0)).astype(float)  # left a game hurt
    p["dnp_hurt"] = (reason.eq("DNP_INJURY") & (p["min"] == 0) & p.active).astype(float)
    p["out_row"] = p.groupby(["player_id", p.groupby("player_id").active.cumsum()]).cumcount()  # games missed in a row, this one included
    missed = p.groupby("player_id").out_row.shift()
    was = reason.groupby(who).shift().fillna("")

    a = p[p.active].copy()
    who, g = a.player_id, a.groupby("player_id")
    for h in (1, 3, 6, 25):
        a[f"e{h}"] = g.actual.transform(lambda s, h=h: s.shift().ewm(halflife=h).mean())
    roll = lambda n, how: g.actual.transform(lambda s: getattr(s.shift().rolling(n, min_periods=1), how)())
    a["med5"], a["med10"], a["max10"], a["min5"] = roll(5, "median"), roll(10, "median"), roll(10, "max"), roll(5, "min")
    a["seas_mean"] = a.groupby(["player_id", "season"]).actual.transform(lambda s: s.shift().expanding().mean())
    a["seas_n"] = a.groupby(["player_id", "season"]).cumcount()
    a["prev_seas"] = pd.MultiIndex.from_arrays([who, a.season - 1]).map(a[a.actual > 0].groupby(["player_id", "season"]).actual.mean().to_dict())
    a["raw_last"], a["last_mg"], a["last_pf"], a["last_injx"], a["last_dnpinj"] = g["min"].shift(), g.margin.shift().abs(), g.pf.shift(), g.hurt.shift(), g.dnp_hurt.shift()
    a["last_st"] = g.starter.shift()
    a["st3"] = g.starter.transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    for c, k in (("as_st", a.starter == 1), ("as_bn", a.starter == 0)):
        a[c] = a.actual.where(k).groupby(who).transform(lambda s: s.shift().ewm(halflife=6, ignore_na=True).mean())
    a["missed"] = missed.reindex(a.index).fillna(0).clip(upper=60)
    n, back = a.groupby("player_id").cumcount(), a.missed.where(a.missed >= 4)
    a["since_ret"] = (n - n.where(back.notna()).groupby(who).ffill()).clip(upper=15).fillna(15)  # games since missing four or more
    a["ret_len"] = back.groupby(who).ffill().where(a.since_ret < 15, 0)
    was = was.reindex(a.index)
    a["prev_inj"], a["prev_gl"] = was.str.contains("INJURY").astype(float), was.str.contains("GLEAGUE").astype(float)
    a = a.sort_values(["player_id", "date"], kind="stable")
    for c, days in (("load7", "7D"), ("load3", "3D")):
        a[c] = a.set_index("date").groupby("player_id")["min"].rolling(days, closed="left").sum().to_numpy()
    return a.sort_index()


def teammates(p):
    """Inputs from who else is available tonight, against who was in the team's earlier games this season. Aligned with ``p``."""
    out = np.full((len(p), len(TEAMMATES)), np.nan)
    fade, all_scale, near_scale, width = SIMILAR
    p = p.assign(_row=np.arange(len(p)))
    for _, q in p[["game_id", "team", "season", "player_id", "actual", "u10", "pos", "active", "_row"]].groupby(["team", "season"], sort=False):
        i, k = pd.factorize(q.game_id)[0], pd.factorize(q.player_id)[0]
        shape = n, m = i.max() + 1, k.max() + 1
        played, on, usual, pos, listed = np.zeros(shape), np.zeros(shape), np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape)
        played[i, k], on[i, k], usual[i, k], pos[i, k], listed[i, k] = q.actual.fillna(0), q.active, q.u10, q.pos, 1
        usual, pos = pd.DataFrame(usual).ffill().fillna(0).to_numpy(), pd.DataFrame(pos).ffill().fillna(3).to_numpy()
        near = np.exp(-(pos[:, :, None] - pos[:, None]) ** 2 / (2 * width ** 2))
        ago = np.arange(n)[:, None] - np.arange(n)
        recent = np.where(ago > 0, .5 ** (ago / fade), 0)
        same, count, same_near = np.full(shape, np.nan), np.zeros(shape), np.full(shape, np.nan)
        for j in range(1, n):
            differ = np.abs(on[j] - on[:j]) * usual[j]
            w = (recent[j, :j] * np.exp(-differ.sum(1) / all_scale))[:, None] * on[:j]
            count[j] = w.sum(0)
            same[j] = np.where(count[j] > 1e-9, (w * played[:j]).sum(0) / np.maximum(count[j], 1e-9), np.nan)
            w = recent[j, :j, None] * np.exp(-(differ @ near[j]) / near_scale) * on[:j]
            same_near[j] = np.where(w.sum(0) > 1e-9, (w * played[:j]).sum(0) / np.maximum(w.sum(0), 1e-9), np.nan)
        gone, here = usual * (1 - on) * listed, usual * on
        around = lambda v: np.einsum("nkm,nm->nk", near, v)
        seen = recent @ on
        change = lambda v: v - np.where(seen > 1e-9, recent @ (v * on) / np.maximum(seen, 1e-9), np.nan)  # against the games he played in
        lost, lost_near, rivals = np.repeat(gone.sum(1, keepdims=True), m, 1), around(gone), around(here) - here
        total = np.repeat(here.sum(1, keepdims=True), m, 1)
        ahead = np.einsum("nkm,nkm->nk", near, (usual[:, None] > usual[:, :, None]) * on[:, None])
        cols = [same, count, same_near, lost, change(lost), lost_near, change(lost_near), rivals, change(rivals), ahead, around(on), total, here * 240 / np.maximum(total, 60)]
        out[q._row] = np.column_stack([c[i, k] for c in cols])
    return pd.DataFrame(out, columns=TEAMMATES, index=p.index)


def table(games, teams, players, report=None, starters=None):
    """Return (available players, missing players, game features). Games without a score are upcoming.

    starters: {team: ids} of the lineups announced for upcoming games. ``starting`` is missing for the other upcoming games.
    """
    a, f = minutes.table(games, teams, players, report)
    todo = games[games.home_pts.isna()]
    if len(todo):
        players = pd.concat([players, tonight(games, players, a, todo, report or {})], ignore_index=True)
    p = players.merge(games[["game_id", "date", "season", "home", "home_pts", "away_pts"]], on="game_id").sort_values(["date", "game_id"], kind="stable", ignore_index=True)
    p["active"], p["starter"] = p.active.astype(bool), p.starter.astype(float)
    for c in ("position", "reason"):
        p[c] = p[c].astype(object) if c in p else np.nan
    p["actual"] = p["min"] * 240 / p.groupby(SIDE)["min"].transform("sum").where(lambda s: s > 0)
    p["margin"] = np.where(p.team == p.home, 1, -1) * (p.home_pts - p.away_pts)
    own = form(p)
    own = own.join(teammates(p))
    out = a.merge(own[[*KEY, *FORM, *TEAMMATES, "hurt"]], on=KEY, how="left", validate="1:1")
    for c in ("gs36", "u10"):
        out[f"{c}_rk"] = out.groupby(SIDE)[c].rank(ascending=False)
    out["starting"] = out.starter.astype(float)
    for (_, team), g in out[out.game_id.isin(todo.game_id)].groupby(SIDE):
        out.loc[g.index, "starting"] = g.player_id.isin((starters or {})[team]).astype(float) if team in (starters or {}) else np.nan
    p["missed"] = p.out_row
    missing = p.loc[~p.active & (p.u10 >= 6) & (p.out_row <= 60), [*SIDE, *GONE]]
    return out.copy(), missing, f


def tonight(games, players, a, todo, report):
    """Rows for the players of upcoming games: those expected, and the rest of each team's last list, marked out or available."""
    order = games.sort_values(["date", "game_id"]).game_id.reset_index(drop=True)
    last = players.assign(_o=players.game_id.map(dict(zip(order, order.index))))
    rows = [a.loc[a.game_id.isin(todo.game_id), [*KEY, "name"]].assign(active=True)]
    for g in todo.itertuples():
        for team in (g.home, g.away):
            q = last[last.team == team]
            q = q[q._o == q._o.max()]
            ruled = report.get((g.game_id, team), report.get(team))
            active = q.active if ruled is None else ~q.player_id.isin([i for i, chance in ruled.items() if chance > .5])
            rows.append(q[["team", "player_id", "name"]].assign(game_id=g.game_id, active=active))
    return pd.concat(rows).drop_duplicates(KEY)


# ---------- the network ----------
def pack(a, missing, scale=None):
    """Arrays for the network, one row per team and game. ``scale`` is made from ``a`` when not given."""
    a = a.reset_index(drop=True)
    x = a[COLUMNS].to_numpy(np.float32)
    if scale is None:
        low, mid, high = np.nanquantile(x, [.01, .5, .99], axis=0)
        scale = {"low": low, "mid": mid, "high": high, "sd": np.nanstd(np.clip(x, low, high), axis=0) + 1e-3, "flag": np.isnan(x).mean(0) > .02}
    none = np.isnan(x)
    x = np.hstack([np.nan_to_num((np.clip(x, scale["low"], scale["high"]) - scale["mid"]) / scale["sd"]), none[:, scale["flag"]],
                   a.starting.notna().to_numpy(np.float32)[:, None], a.starting.fillna(0).to_numpy(np.float32)[:, None]]).astype(np.float32)
    group = pd.MultiIndex.from_frame(a[SIDE])
    code, sides = pd.factorize(group)
    slot = (a["rank"] - 1).to_numpy(int)
    k = slot < MEN
    n = len(sides)

    def fill(v, width, i, j, dtype=np.float32):
        out = np.zeros((n, width, *v.shape[1:]), dtype)
        out[i, j] = v
        return out

    at = lambda v, dtype=np.float32: fill(np.asarray(v)[k], MEN, code[k], slot[k], dtype)
    prior = np.log(np.maximum(.5 * a.fast.fillna(a.expected) + .5 * a.sim.fillna(a.expected), .5))
    b = missing.assign(_g=sides.get_indexer(pd.MultiIndex.from_frame(missing[SIDE])))
    b = b[b._g >= 0].sort_values(["_g", "u10"], ascending=[True, False], kind="stable")
    j = b.groupby("_g").cumcount().to_numpy()
    b, j = b[j < MISSING], j[j < MISSING]
    g = b._g.to_numpy()
    gone = np.column_stack([b.u4 / 10, b.u10 / 10, b.gs36.fillna(0) / 8, b.pm36.fillna(0) / 8, np.log1p(b.missed.astype(float)), b.missed == 1, b.pos - 3]).astype(np.float32)
    d = {"x": at(x), "on": at(np.ones(len(a), bool), bool), "pos": at(a.pos), "prior": at(prior), "gone": fill(gone, MISSING, g, j),
         "gone_on": fill(np.ones(len(b), bool), MISSING, g, j, bool), "gone_pos": fill(b.pos.to_numpy(), MISSING, g, j), "actual": at(a.actual),
         "row": at(np.arange(len(a)) + 1, int) - 1, "weight": at(np.where(a.hurt > 0, .3, 1))}
    return d, scale


def forward(w, d, heads=4):
    """The network of experiments/rotations.py, in numpy. ``w``: its weights by name."""
    gelu = lambda v: v * (1 + erf(v / np.sqrt(2))) / 2
    linear = lambda v, name: v @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    def norm(v, name):
        v = v - v.mean(-1, keepdims=True)
        return v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-5) * w[f"{name}.weight"] + w[f"{name}.bias"]

    v = np.concatenate([linear(gelu(linear(d["x"], "own.1")), "own.4"), linear(gelu(linear(d["gone"], "gone.0")), "gone.2")], 1)
    on, pos = np.concatenate([d["on"], d["gone_on"]], 1), np.concatenate([d["pos"], d["gone_pos"]], 1)
    n, men, width = v.shape
    apart = np.abs(pos[:, :, None] - pos[:, None])
    here = np.concatenate([d["on"], np.zeros_like(d["gone_on"])], 1)[:, None].repeat(men, 1)
    pair = np.stack([apart, apart ** 2 / 4, here], -1)
    for i in range(len(w["pair"])):
        q, k, u = (z.reshape(n, men, heads, -1).transpose(0, 2, 1, 3) for z in np.split(linear(norm(v, f"norm1.{i}"), f"qkv.{i}"), 3, -1))
        score = q @ k.transpose(0, 1, 3, 2) / np.sqrt(width // heads) + (pair @ w["pair"][i].T).transpose(0, 3, 1, 2)
        v = v + (softmax(np.where(on[:, None, None], score, -1e9), -1) @ u).transpose(0, 2, 1, 3).reshape(n, men, width)
        v = v + linear(gelu(linear(norm(v, f"norm2.{i}"), f"mlp.{i}.0")), f"mlp.{i}.3")
    score = w["gain"] * d["prior"] + linear(norm(v, "last"), "out")[..., 0][:, :d["x"].shape[1]]
    return 240 * softmax(np.where(d["on"], score, -1e9), -1)


def unpack(d, made, index):
    """The network's minutes, one per row of the table it was packed from."""
    out = np.zeros(len(index))
    out[d["row"][d["on"]]] = made[d["on"]]
    return pd.Series(out, index)


def network(a, missing):
    z = np.load(MODEL)
    d, _ = pack(a, missing, {k: z[k] for k in ("low", "mid", "high", "sd", "flag")})
    nets = [{k.split("/", 1)[1]: z[k].astype(np.float32) for k in z.files if k.startswith(f"{i}/")} for i in range(int(z["nets"]))]
    return unpack(d, np.mean([forward(w, d) for w in nets], 0), a.index)


# ---------- LightGBM ----------
TREE_COLUMNS = [c for c in COLUMNS if not c.startswith("opp_")] + ["starting"]


def trees(a, season, threads=0):
    """A season's minutes from trees trained on earlier seasons. Half the training rows hide who started."""
    from lightgbm import LGBMRegressor
    tr = a[(a.season < season) & a.actual.notna()]
    tr = pd.concat([tr, tr.assign(starting=np.nan)])
    te = a[a.season == season]
    usual = lambda t: t.sim.fillna(t.expected)
    weight = .5 ** ((season - 1 - tr.season) / 7.5) * np.where(tr.hurt > 0, .58, 1) * np.where(tr.seas_n < 5, .58, 1)
    m = LGBMRegressor(n_estimators=600, learning_rate=.05, num_leaves=28, min_child_samples=228, colsample_bytree=.78, reg_lambda=110, path_smooth=300,
                      extra_trees=True, max_bin=63, n_jobs=threads, verbose=-1, random_state=0)
    m.fit(tr[TREE_COLUMNS], tr.actual - usual(tr), sample_weight=weight)
    return scaled(pd.Series(m.predict(te[TREE_COLUMNS]), te.index) + usual(te), te)


def scaled(made, a):
    made = made.clip(0)
    return (made * 240 / made.groupby([a.game_id, a.team]).transform("sum")).clip(upper=MOST)


def predict(a, missing, season):
    """Expected minutes this season: the network and the trees together. ``rotations.npz`` must be trained on earlier seasons only."""
    now = a[a.season == season]
    return scaled(NET_SHARE * network(now, missing) + (1 - NET_SHARE) * trees(a, season), now)
