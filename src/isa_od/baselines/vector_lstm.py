"""Vector-LSTM full-matrix baseline: shared LSTM per OD pair, no spatial graph."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorLSTM(nn.Module):
    def __init__(self, hidden: int = 32, num_layers: int = 1, K: int = 6):
        super().__init__()
        self.K = K
        self.lstm = nn.LSTM(1, hidden, num_layers=num_layers, batch_first=True)
        self.horizon_proj = nn.Linear(hidden, K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, N, _ = x.shape
        chunk = 4096
        K = self.K
        out = torch.empty(B, K, N, N, device=x.device, dtype=x.dtype)
        npairs = N * N
        for s in range(0, npairs, chunk):
            e = min(s + chunk, npairs)
            flat_hist = x.reshape(B, H, npairs)[:, :, s:e].permute(0, 2, 1).reshape(B * (e - s), H, 1)
            _, (h_n, _) = self.lstm(flat_hist)
            pred = self.horizon_proj(h_n[-1]).view(B, e - s, K).permute(0, 2, 1)
            for k in range(K):
                out[:, k].view(B, npairs)[:, s:e] = pred[:, k, :]
        return F.softplus(out)
