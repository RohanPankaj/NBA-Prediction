"""Models that see only the expected players, never team statistics."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .players import CONTEXT, EDGE, NODE


@dataclass
class PlayerData:
    f: pd.DataFrame
    nodes: np.ndarray  # games, 2 sides, players, stats
    edges: np.ndarray  # games, 2 sides, players, players, pair stats

    def context(self):
        c = self.f.reindex(columns=CONTEXT).fillna(0).to_numpy(np.float32)
        d = c[:, 3::2] - c[:, 4::2]  # home minus away for the schedule columns
        return np.hstack([c[:, :3], d]), np.hstack([c[:, :3], c[:, 3::2] + c[:, 4::2]])


def season_weights(f, mask):
    s = f.season[mask]
    return (0.5 ** ((s.max() - s) / 4)).to_numpy(np.float32)


def aggregates(d, synergy):
    """Minutes-weighted player stats per side, and optionally the pairs' record together."""
    m = d.nodes[..., :1] / 48
    x = (d.nodes[..., 1:-1] * m).sum(2)
    if synergy:
        pair = m * m.swapaxes(2, 3)
        x = np.concatenate([x, (d.edges * pair[..., None]).sum((2, 3)) / 2], -1)
    cm, ct = d.context()
    return np.hstack([x[:, 0] - x[:, 1], cm]), np.hstack([x[:, 0] + x[:, 1], ct, d.f[["league_ortg", "league_pace"]].to_numpy()])


def player_ridge(synergy, alpha=1000):
    def run(d, tr, te, seed=0):
        out = []
        for x, y in zip(aggregates(d, synergy), (d.f.margin, d.f.total)):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            m.fit(x[tr], y[tr], ridge__sample_weight=season_weights(d.f, tr))
            out.append(m.predict(x[te]))
        return tuple(out)
    return run


class GraphLayer(nn.Module):
    """Attention over teammates (biased and fed by edge features) and over opponents."""

    def __init__(self, width, use_edges, heads=4, drop=0.2):
        super().__init__()
        self.h, self.use_edges = heads, use_edges
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mate, self.opp = nn.Linear(width, 3 * width), nn.Linear(width, 3 * width)
        self.bias = nn.Sequential(nn.Linear(len(EDGE), 16), nn.SiLU(), nn.Linear(16, heads))
        self.edge_value = nn.Linear(len(EDGE), width)
        self.out = nn.Linear(2 * width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(drop), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(drop)

    def attend(self, proj, x, y, mask, e=None):
        b, k, w = x.shape
        q = proj(x)[..., :w].view(b, k, self.h, -1)
        _, key, val = proj(y).chunk(3, -1)
        key, val = key.view(b, k, self.h, -1), val.view(b, k, self.h, -1)
        a = torch.einsum("bihd,bjhd->bijh", q, key) / q.shape[-1] ** 0.5
        if e is not None:
            a = a + self.bias(e)
        a = a.masked_fill(~mask[:, None, :, None], -1e4).softmax(2)
        out = torch.einsum("bijh,bjhd->bihd", a, val).reshape(b, k, w)
        if e is not None:
            out = out + torch.einsum("bij,bijw->biw", a.mean(-1), self.edge_value(e))
        return out

    def forward(self, x, mask, e):
        """x: games * 2 sides, players, width. Sides alternate, so opponents are one row away."""
        z = self.n1(x)
        flip = torch.arange(len(x)) ^ 1
        m = self.attend(self.mate, z, z, mask, e if self.use_edges else None)
        o = self.attend(self.opp, z, z[flip], mask[flip])
        x = x + self.drop(self.out(torch.cat([m, o], -1)))
        return x + self.drop(self.ff(self.n2(x)))


class PlayerGraph(nn.Module):
    """Learns what the player ridge misses, as offence and defence points per player.

    Corrections are averages over minutes played, so swapping the teams flips the
    predicted margin. They start at zero and so have to earn their place.
    """

    def __init__(self, kind, width=32, layers=2):
        super().__init__()
        self.kind, n = kind, len(NODE) - 1
        self.embed = nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Dropout(0.2), nn.Linear(width, width))
        self.layers = nn.ModuleList([GraphLayer(width, kind == "graph") for _ in range(layers if kind != "set" else 0)])
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        self.pair = nn.Sequential(nn.Linear(len(EDGE), 16), nn.SiLU(), nn.Linear(16, 1))
        self.cm, self.ct = nn.Linear(8 - 1, 1), nn.Linear(8 - 1 + 2, 1)
        for m in (self.value[1], self.pair[2], self.cm, self.ct):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, node, minutes, mask, edge, cm, ct):
        b, _, k, n = node.shape
        x, mk = node.reshape(2 * b, k, n), mask.reshape(2 * b, k)
        e = edge.reshape(2 * b, k, k, -1)
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, mk, e)
        share = minutes.reshape(2 * b, k, 1)
        v = (self.value(h) * share).sum(1) / 5
        if self.kind == "graph":
            chem = (self.pair(e)[..., 0] * share * share.transpose(1, 2)).sum((1, 2)) / 25
            v = torch.stack([v[:, 0] + chem, v[:, 1]], 1)
        v = v.view(b, 2, 2)  # game, side, (offence, defence)
        margin = v[:, 0].sum(1) - v[:, 1].sum(1) + self.cm(cm)[:, 0]
        total = v[:, :, 0].sum(1) - v[:, :, 1].sum(1) + self.ct(ct)[:, 0]
        return torch.stack([margin, total], 1)


def player_graph(kind, epochs=8, lr=5e-4, wd=0.1, members=3):
    """kind: "set" (players independent), "attention" (links without pair history) or "graph"."""
    def run(d, tr, te, seed=0):
        tri, tei = np.flatnonzero(tr), np.flatnonzero(te)
        base = np.stack(player_ridge(False)(d, tr, tr | te), 1)
        base_tr, base_te = base[tr[tr | te]], base[te[tr | te]]
        mask = d.nodes[..., -1] > 0
        flat = d.nodes[tri][mask[tri]][:, :-1]
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        node = np.clip((d.nodes[..., :-1] - mu) / sd, -5, 5) * mask[..., None]
        cm, ct = d.context()
        ct = np.hstack([ct, d.f[["league_ortg", "league_pace"]].to_numpy(np.float32)])
        cm, ct = ((c - c[tri].mean(0)) / (c[tri].std(0) + 1e-6) for c in (cm, ct))
        es = np.array([4, 4, 1], np.float32)
        parts = [node, d.nodes[..., 0] / 48, mask, d.edges / es, cm, ct]

        def tensors(i):
            return [torch.tensor(p[i]) if p.dtype == bool else torch.tensor(p[i].astype(np.float32)) for p in parts]

        xtr, xte = tensors(tri), tensors(tei)
        y = d.f[["margin", "total"]].to_numpy(np.float32)[tri]
        scale = y.std(0)
        ty, w = torch.tensor(((y - base_tr) / scale).astype(np.float32)), torch.tensor(season_weights(d.f, tr))
        total = 0
        for m in range(members):
            torch.manual_seed(100 * seed + m)
            net = PlayerGraph(kind)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * lr, total_steps=epochs * (len(tri) // 128 + 1))
            for _ in range(epochs):
                net.train()
                for b in torch.randperm(len(tri)).split(128):
                    loss = (((net(*(t[b] for t in xtr)) - ty[b]) ** 2).mean(1) * w[b]).sum() / w[b].sum()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                total = total + torch.cat([net(*(t[b] for t in xte)) for b in torch.arange(len(tei)).split(1024)])
        p = (total / members).numpy() * scale + base_te
        return p[:, 0], p[:, 1]
    return run


PLAYER_MODELS = {
    "Player stats, ridge": player_ridge(False),
    "Player stats + pair history, ridge": player_ridge(True),
    "Players independent (network)": player_graph("set"),
    "Player attention, no pair history": player_graph("attention"),
    "Player graph with pair history": player_graph("graph"),
}
