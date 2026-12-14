"""Shared window selection and masked losses for OD baselines."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def select_key_pairs(processed_dir: Path | str, train_key: str, train_dates: list[str], k: int = 1000):
    from isa_od.data.tensors import load_month

    mt = load_month(Path(processed_dir), train_key)
    date_index = {d: i for i, d in enumerate(mt.dates)}
    allowed = np.zeros(mt.T, dtype=bool)
    for d in train_dates:
        if d in date_index:
            allowed[date_index[d] * 24 : (date_index[d] + 1) * 24] = True
    x = mt.x_obs[allowed]
    m = mt.m_obs[allowed]
    counts = np.where(m, x.astype(np.int64), 0).sum(axis=0)
    flat = counts.ravel()
    idx = np.argsort(flat)[-k:][::-1]
    pairs = [(int(i // mt.N), int(i % mt.N)) for i in idx if flat[i] > 0]
    return pairs


class KeyPairWindows:
    """Gather each selected pair as a node in the input and target sequences."""

    def __init__(self, sydney_ds, pairs: list[tuple[int, int]]):
        self.pairs = pairs
        self.K_sel = len(pairs)
        self.H, self.K = sydney_ds.H, sydney_ds.K
        self.valid_starts = sydney_ds.valid_starts
        self.sydney = sydney_ds
        oi = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=sydney_ds.x.device)
        di = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=sydney_ds.x.device)
        self.oi, self.di = oi, di

    def collate(self, starts: list[int]) -> dict:
        sydney = self.sydney
        oi, di = self.oi, self.di
        xs, ms, ys, mo, mc = [], [], [], [], []
        for s in starts:
            xh = sydney.x[s : s + self.H]
            yh = sydney.x[s + self.H : s + self.H + self.K]
            moh = sydney.m_obs[s + self.H : s + self.H + self.K]
            mch = sydney.m_cens[s + self.H : s + self.H + self.K]
            xs.append(xh[torch.arange(self.H)[:, None], oi, di])
            ys.append(yh[torch.arange(self.K)[:, None], oi, di])
            mo.append(moh[torch.arange(self.K)[:, None], oi, di])
            mc.append(mch[torch.arange(self.K)[:, None], oi, di])
        return {
            "x_hist": torch.stack(xs),
            "y": torch.stack(ys),
            "m_obs": torch.stack(mo),
            "m_cens": torch.stack(mc),
        }


def masked_mse(pred: torch.Tensor, y: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
    sel = m_obs.bool()
    if not sel.any():
        return pred.sum() * 0.0
    return ((pred[sel] - y[sel].float()) ** 2).mean()


def masked_mae(pred: torch.Tensor, y: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
    sel = m_obs.bool()
    if not sel.any():
        return pred.sum() * 0.0
    return (pred[sel] - y[sel].float()).abs().mean()
