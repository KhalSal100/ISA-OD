"""Encode hourly OD matrices with a 2D CNN and model their sequence with a GRU."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN2D_OD(nn.Module):
    def __init__(self, N: int = 324, K: int = 6, hidden: int = 64):
        super().__init__()
        self.N, self.K = N, K
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        s = N
        for _ in range(3):
            s = (s + 1) // 2
        self.spatial_dim = s * s * 64
        self.temporal = nn.GRU(self.spatial_dim, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, self.spatial_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
        )
        self._dec_target = N

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, N, _ = x.shape
        feats = []
        for h in range(H):
            f = self.enc(x[:, h].unsqueeze(1))
            feats.append(f.flatten(1))
        feats = torch.stack(feats, dim=1)
        _, h_n = self.temporal(feats)
        h = h_n.squeeze(0)
        outs = []
        for _ in range(self.K):
            p = self.proj(h)
            s = int((p.shape[1] // 64) ** 0.5)
            p = p.view(B, 64, s, s)
            o = self.dec(p)
            if o.shape[-1] != self.N:
                o = F.interpolate(o, size=(self.N, self.N), mode="bilinear", align_corners=False)
            outs.append(o.squeeze(1))
            # Reuse the GRU hidden state with shape [1, batch, hidden].
            _, h_n = self.temporal(p.flatten(1).unsqueeze(1), h.unsqueeze(0))
            h = h_n.squeeze(0)
        # Softplus keeps gradients nonzero for negative inputs.
        return F.softplus(torch.stack(outs, dim=1))
