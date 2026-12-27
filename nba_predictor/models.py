"""Every model architecture in the comparison, behind one interface.

A model is a function (data, train_mask, pred_mask, seed) -> (margin, total) for the
predicted rows. ``data`` holds the design matrices, sequences and lineups.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .dataset import design, sequences


@dataclass
class Data:
    f: pd.DataFrame
    xm: pd.DataFrame
    xt: pd.DataFrame
    seq: np.ndarray
    lineup: np.ndarray

    @classmethod
    def make(cls, f, teams, lineup):
        return cls(f, design(f, "margin"), design(f, "total"), sequences(f, teams), lineup)


def weights(d, mask):
    """Down-weight old seasons: half as much every four years."""
    s = d.f.season[mask]
    return (0.5 ** ((s.max() - s) / 4)).to_numpy()


PLAYER_ERA = 2019  # player data starts here; margins train on this era only


# ---------- linear and trees ----------
def _per_target(make):
    def run(d, tr, te, seed=0):
        out, all_seasons = [], tr
        for x, y, since in ((d.xm, d.f.margin, PLAYER_ERA), (d.xt, d.f.total, 0)):
            tr = all_seasons & (d.f.season >= since).to_numpy()
            keep = x.columns[x[tr].notna().any()]
            m = make(seed)
            w = weights(d, tr)
            kw = {f"{m.steps[-1][0]}__sample_weight": w} if hasattr(m, "steps") else {"sample_weight": w}
            m.fit(x.loc[tr, keep], y[tr], **kw)
            out.append(m.predict(x.loc[te, keep]))
        return tuple(out)
    return run


def _imputed(model, scale=False):
    steps = [SimpleImputer()] + ([StandardScaler()] if scale else []) + [model]
    return make_pipeline(*steps)


ridge = _per_target(lambda s: _imputed(Ridge(alpha=3000), scale=True))
extra_trees = _per_target(lambda s: _imputed(ExtraTreesRegressor(
    300, min_samples_leaf=20, max_features=0.3, n_jobs=1, random_state=s)))


def _lgbm(s):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=350, learning_rate=0.02, num_leaves=8, min_child_samples=150, subsample=0.7,
                         subsample_freq=1, colsample_bytree=0.25, reg_lambda=30, n_jobs=1, random_state=s, verbose=-1)


def _xgb(s):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=350, learning_rate=0.02, max_depth=3, min_child_weight=100, subsample=0.7,
                        colsample_bytree=0.25, reg_lambda=30, n_jobs=1, random_state=s)


def _cat(s):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=500, learning_rate=0.03, depth=5, l2_leaf_reg=30, rsm=0.3, thread_count=1,
                             random_seed=s, verbose=0, allow_writing_files=False)


lightgbm, xgboost, catboost = _per_target(_lgbm), _per_target(_xgb), _per_target(_cat)


# ---------- neural networks ----------
class Norm:
    """Median impute, standardise, clip."""

    def __init__(self, x):
        self.keep = x.columns[x.notna().any()]
        x = x[self.keep]
        self.med, self.mu, self.sd = x.median(), x.mean(), x.std().replace(0, 1)

    def __call__(self, x):
        x = (x[self.keep].fillna(self.med) - self.mu) / self.sd
        return torch.tensor(x.clip(-4, 4).to_numpy(np.float32))


def mlp(n_in, n_out, width=128, depth=2, drop=0.3):
    layers = []
    for i in range(depth):
        layers += [nn.Linear(n_in if i == 0 else width, width), nn.SiLU(), nn.Dropout(drop)]
    return nn.Sequential(*layers, nn.Linear(width, n_out))


class TabNet(nn.Module):
    """Plain MLP, or an MLP ensemble with shared weights when TabM is used."""

    def __init__(self, n, kind):
        super().__init__()
        self.kind = kind
        if kind == "tabm":
            from tabm import TabM
            self.net = TabM.make(n_num_features=n, cat_cardinalities=[], d_out=2, k=16, n_blocks=2, d_block=128, dropout=0.3)
        else:
            self.net = mlp(n, 2)

    def forward(self, x, seq, lu):
        return self.net(x) if self.kind == "tabm" else self.net(x)[:, None]


class SeqNet(nn.Module):
    """Encodes each team's recent games with an LSTM or a transformer."""

    def __init__(self, n, dim, length, kind, width=48):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(dim, width)
        if kind == "lstm":
            self.enc = nn.LSTM(width, width, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.zeros(length + 1, width))
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
            layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.2, "gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.drop = nn.Dropout(0.3)
        self.head = mlp(n + 2 * width, 2)

    def encode(self, s):
        h = self.inp(s)
        if self.kind == "lstm":
            return self.enc(h)[0][:, -1]
        h = torch.cat([h, self.cls.expand(len(h), -1, -1)], 1) + self.pos
        pad = torch.cat([s[..., -1] == 0, torch.zeros(len(s), 1, dtype=torch.bool)], 1)
        return self.enc(h, src_key_padding_mask=pad)[:, -1]

    def forward(self, x, seq, lu):
        h, a = self.encode(seq[:, 0]), self.encode(seq[:, 1])
        return self.head(torch.cat([x, self.drop(h - a), self.drop(h + a)], 1))[:, None]


class LineupNet(nn.Module):
    """Attention across all players expected to appear, both teams at once."""

    def __init__(self, n, dim, width=48):
        super().__init__()
        self.inp = nn.Linear(dim, width)
        self.side = nn.Parameter(torch.randn(2, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.2, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.drop = nn.Dropout(0.3)
        self.head = mlp(n + 2 * width, 2)

    def forward(self, x, seq, lu):
        b, _, k, d = lu.shape
        mask = lu[..., 0] == 0
        z = (self.inp(lu) + self.side).reshape(b, 2 * k, -1)
        pad = mask.reshape(b, 2 * k).clone()
        pad[pad.all(1)] = False
        z = self.enc(z, src_key_padding_mask=pad).reshape(b, 2, k, -1)
        w = lu[..., :1]
        pooled = (z * w).sum(2) / w.sum(2).clamp(min=1e-3)
        h, a = pooled[:, 0], pooled[:, 1]
        return self.head(torch.cat([x, self.drop(h - a), self.drop(h + a)], 1))[:, None]


LINEUP_SCALE = np.array([38, 10, 10, 3, 1, 1, 4, 10], np.float32)


def neural(kind, epochs=10, lr=5e-4, wd=0.05, members=3):
    def run(d, tr, te, seed=0):
        tr = tr & (d.f.season >= PLAYER_ERA).to_numpy()
        nm, nt = Norm(d.xm[tr]), Norm(d.xt[tr])
        tri, tei = np.flatnonzero(tr), np.flatnonzero(te)

        def tensors(i):
            x = torch.cat([nm(d.xm.iloc[i]), nt(d.xt.iloc[i])], 1)
            return x, torch.tensor(d.seq[i]), torch.tensor(d.lineup[i] / LINEUP_SCALE)

        xtr, xte = tensors(tri), tensors(tei)
        y = d.f[["margin", "total"]].to_numpy(np.float32)[tri]
        mu, sd = y.mean(0), y.std(0)
        ty, w = torch.tensor((y - mu) / sd), torch.tensor(weights(d, tr), dtype=torch.float32)
        total = 0
        for m in range(members):
            torch.manual_seed(100 * seed + m)
            n = xtr[0].shape[1]
            if kind in ("mlp", "tabm"):
                net = TabNet(n, kind)
            elif kind == "lineup":
                net = LineupNet(n, d.lineup.shape[-1])
            else:
                net = SeqNet(n, d.seq.shape[-1], d.seq.shape[2], kind)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            steps = epochs * (len(tri) // 256 + 1)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 2, total_steps=steps)
            for _ in range(epochs):
                net.train()
                for b in torch.randperm(len(tri)).split(256):
                    out = net(*(t[b] for t in xtr))
                    loss = (((out - ty[b][:, None]) ** 2).mean((1, 2)) * w[b]).sum() / w[b].sum()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.no_grad():
                total = total + torch.cat([net(*(t[b] for t in xte)).mean(1) for b in torch.arange(len(tei)).split(2048)])
        p = (total / members).numpy() * sd + mu
        return p[:, 0], p[:, 1]
    return run


# ---------- reference points ----------
def home_average(d, tr, te, seed=0):
    recent = d.f[tr].tail(1230)
    n = int(te.sum())
    return np.full(n, recent.margin.mean()), np.full(n, recent.total.mean())


def ratings_only(d, tr, te, seed=0):
    return d.f.rtg_margin[te].to_numpy(), d.f.rtg_total[te].to_numpy()


MODELS = {
    "Always pick the home team": home_average,
    "Team ratings only": ratings_only,
    "Ridge regression": ridge,
    "Extra Trees": extra_trees,
    "LightGBM": lightgbm,
    "XGBoost": xgboost,
    "CatBoost": catboost,
    "MLP": neural("mlp"),
    "TabM": neural("tabm", members=2),
    "LSTM on recent games": neural("lstm"),
    "Transformer on recent games": neural("transformer"),
    "Lineup attention": neural("lineup"),
}
