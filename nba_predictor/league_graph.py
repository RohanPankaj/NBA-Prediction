"""A graph of the whole league on each game day.

Players link to the team they are expected to play for, and teams link to every recent
opponent through the games between them. Messages pass along those links, so a result
also says something about opponents of opponents. Like the player graph, it learns a
correction to the player ridge.
"""
import numpy as np
import torch
from torch import nn

from .player_models import player_ridge, season_weights

GAMES = 20  # past games per team
EDGE = 5


def snapshots(d):
    """For each game day: every team's latest expected lineup and its last GAMES results."""
    f = d.f
    teams = sorted(set(f.home) | set(f.away))
    code = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    home, away = f.home.map(code).to_numpy(), f.away.map(code).to_numpy()
    expected = (f.h_lu_reg - f.a_lu_reg).fillna(0).to_numpy() + 2.3 * f.home_court.to_numpy()
    margin, total, hc = f.margin.to_numpy(float), f.total.to_numpy(float), f.home_court.to_numpy()
    total = (total - f.league_ortg * f.league_pace / 50) / 20
    state = np.full((n, 2), -1)  # row and side of the latest lineup
    past = [[] for _ in range(n)]
    day_of, states, opp, edge = np.zeros(len(f), int), [], [], []
    for k, (day, idx) in enumerate(f.groupby("date", sort=True).indices.items()):
        for i in idx:
            state[home[i]], state[away[i]] = (i, 0), (i, 1)
        o, e = np.full((n, GAMES), -1), np.zeros((n, GAMES, EDGE), np.float32)
        for t in range(n):
            for j, (dt, op, m, s, tot, h) in enumerate(past[t][-GAMES:]):
                o[t, j] = op
                e[t, j] = m / 13, s / 13, tot, h, min((day - dt).days, 240) / 60
        states.append(state.copy()), opp.append(o), edge.append(e)
        day_of[idx] = k
        for i in idx:
            if np.isfinite(margin[i]):
                s = margin[i] - expected[i]
                past[home[i]].append((day, away[i], margin[i], s, total[i], hc[i]))
                past[away[i]].append((day, home[i], -margin[i], -s, total[i], -hc[i]))
    return home, away, day_of, np.stack(states), np.stack(opp), np.stack(edge)


class LeagueNet(nn.Module):
    def __init__(self, n_in, layers, width=32, drop=0.2):
        super().__init__()
        self.player = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, width))
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * width + EDGE, width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, width + 1)) for _ in range(layers)])
        self.up = nn.ModuleList([nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, width)) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers + 1)])
        self.margin, self.total = nn.Linear(width, 1, bias=False), nn.Linear(width, 1)
        for m in (self.margin, self.total):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.total.bias)

    def forward(self, players, share, opp, edge, day, home, away):
        """players: days, teams, players, stats; opp: days, teams, past games."""
        h = (self.player(players) * share[..., None]).sum(2) / 5
        b, n, g = opp.shape
        mask = opp < 0
        at = opp.clamp(min=0).reshape(b, n * g, 1).expand(-1, -1, h.shape[-1])
        for norm, msg, up in zip(self.norm, self.msg, self.up):
            z = norm(h)
            other = z.gather(1, at).reshape(b, n, g, -1)
            m = msg(torch.cat([z[:, :, None].expand(-1, -1, g, -1), other, edge], -1))
            a = m[..., -1].masked_fill(mask, -1e4).softmax(-1) * ~mask
            h = h + up(torch.cat([z, (a[..., None] * m[..., :-1]).sum(2)], -1))
        h = self.norm[-1](h)
        x, y = h[day, home], h[day, away]
        return torch.stack([self.margin(x - y)[:, 0], self.total(x + y)[:, 0]], 1)


def league_graph(layers, epochs=8, lr=5e-4, wd=0.1, members=3):
    def run(d, tr, te, seed=0):
        if not hasattr(d, "snap"):
            d.snap = snapshots(d)
        home, away, day_of, states, opp, edge = d.snap
        base = np.stack(player_ridge(False)(d, tr, tr | te), 1)
        full = np.zeros((len(d.f), 2))
        full[tr | te] = base
        mask = d.nodes[..., -1] > 0
        flat = d.nodes[tr][mask[tr]][:, :-1]
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        node = (np.clip((d.nodes[..., :-1] - mu) / sd, -5, 5) * mask[..., None]).astype(np.float32)
        share = (d.nodes[..., 0] / 48).astype(np.float32)
        y = d.f[["margin", "total"]].to_numpy(float)
        scale = np.nanstd(y[tr], 0)
        target = ((y - full) / scale).astype(np.float32)
        w = np.zeros(len(d.f), np.float32)
        w[tr] = season_weights(d.f, tr)

        def batch(days, rows):
            s = states[days]
            missing = s[..., 0] < 0
            pl, sh = node[s[..., 0], s[..., 1]], share[s[..., 0], s[..., 1]] * ~missing[..., None]
            where = np.searchsorted(days, day_of[rows])
            return [torch.from_numpy(np.ascontiguousarray(v)) for v in (pl, sh, opp[days], edge[days], where, home[rows], away[rows])]

        def rows_by_day(sel):
            out = {}
            for i in np.flatnonzero(sel):
                out.setdefault(day_of[i], []).append(i)
            return out

        trd, ted = rows_by_day(tr), rows_by_day(te)
        days = np.array(sorted(trd))
        result = np.zeros((len(d.f), 2))
        for m in range(members):
            torch.manual_seed(100 * seed + m)
            rng = np.random.default_rng(100 * seed + m)
            net = LeagueNet(node.shape[-1], layers)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            size = 12
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * lr, total_steps=epochs * (len(days) // size + 1))
            for _ in range(epochs):
                net.train()
                order = rng.permutation(days)
                for i in range(0, len(order), size):
                    ds = np.sort(order[i:i + size])
                    rows = np.concatenate([trd[x] for x in ds])
                    ww = torch.from_numpy(w[rows])
                    loss = (((net(*batch(ds, rows)) - torch.from_numpy(target[rows])) ** 2).mean(1) * ww).sum() / ww.sum()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                td = np.array(sorted(ted))
                for i in range(0, len(td), 40):
                    ds = td[i:i + 40]
                    rows = np.concatenate([ted[x] for x in ds])
                    result[rows] += net(*batch(ds, rows)).numpy() / members
        p = (result * scale + full)[te]
        return p[:, 0], p[:, 1]
    return run
