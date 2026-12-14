"""ODformer for full-matrix forecasting (Huang et al., 2023).

This implementation factorises OD attention into origin and destination
summaries and applies the spatial encoder only at the selected lags.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PeriodicityExtractor:
    """Select periodic lags from epoch-level mean flows, retaining the latest step."""

    def __init__(self, H: int, p: int = 6):
        self.H = H
        self.p = min(p, H)
        self._buf: list[np.ndarray] = []
        # Use the most recent steps until the first epoch ends.
        self.period_idx = torch.arange(H - self.p, H, dtype=torch.long)

    def observe(self, x_hist: torch.Tensor) -> None:
        """x_hist: [B, H, N, N] -> accumulate the per-offset mean flow."""
        with torch.no_grad():
            self._buf.append(x_hist.mean(dim=(0, 2, 3)).detach().cpu().numpy())

    def refresh(self) -> torch.Tensor:
        if not self._buf:
            return self.period_idx
        series = np.stack(self._buf).mean(0)  # [H]
        series = series - series.mean()
        denom = float((series**2).sum())
        if denom <= 0:
            self._buf.clear()
            return self.period_idx
        score = np.abs(series * series[-1]) / denom
        score[-1] = np.inf
        self.period_idx = torch.from_numpy(
            np.sort(np.argsort(score)[-self.p :]).astype(np.int64)
        )
        self._buf.clear()
        return self.period_idx


class TwoDGCN(nn.Module):
    """Apply each station graph along both the origin and destination axes."""

    def __init__(self, c_in: int, c_out: int, n_supports: int = 2):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(n_supports, c_in, c_out) * (1.0 / c_in) ** 0.5)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C, N, N], supports: [S, N, N] -> [B, T, C_out, N, N]."""
        out = 0.0
        for k in range(supports.shape[0]):
            a = supports[k]
            z = torch.einsum("mn,btcnp->btcmp", a, x)
            z = torch.einsum("btcmp,qp->btcmq", z, a)
            out = out + torch.einsum("btcmq,co->btomq", z, self.theta[k])
        return out


class ODAttention(nn.Module):
    """Factorised attention over origin and destination summaries."""

    def __init__(self, c: int, n_heads: int = 2):
        super().__init__()
        self.row_attn = nn.MultiheadAttention(c, n_heads, batch_first=True)
        self.col_attn = nn.MultiheadAttention(c, n_heads, batch_first=True)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C, N, N] -> [B, T, C, N, N]."""
        B, T, C, N, _ = x.shape
        r = x.mean(-1).permute(0, 1, 3, 2).reshape(B * T, N, C)  # origin summaries
        s = x.mean(-2).permute(0, 1, 3, 2).reshape(B * T, N, C)  # destination summaries
        r, _ = self.row_attn(r, r, r, need_weights=False)
        s, _ = self.col_attn(s, s, s, need_weights=False)
        r = r.reshape(B, T, N, C).permute(0, 1, 3, 2)  # [B, T, C, N]
        s = s.reshape(B, T, N, C).permute(0, 1, 3, 2)
        return self.scale * r.unsqueeze(-1) * s.unsqueeze(-2)


class SpatialDependency(nn.Module):
    """Learn the mixing weight between OD attention and graph propagation."""

    def __init__(self, c: int, n_supports: int = 2, n_heads: int = 2):
        super().__init__()
        self.gnn = TwoDGCN(c, c, n_supports)
        self.attn = ODAttention(c, n_heads)
        self.alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5
        self.norm = nn.LayerNorm(c)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.alpha)
        h = a * self.attn(x) + (1.0 - a) * self.gnn(x, supports)
        h = h + x
        return self.norm(h.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)


class PeriodSparseAttention(nn.Module):
    """Attend to the selected lags independently for each OD pair."""

    # Chunk the pair axis to stay within the fused attention kernel's batch limit.
    CHUNK = 32768

    def __init__(self, c: int, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(c, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(c)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """q: [B, Q, C, N, N], kv: [B, P, C, N, N] -> [B, Q, C, N, N]."""
        B, Q, C, N, _ = q.shape
        P = kv.shape[1]
        qf = q.permute(0, 3, 4, 1, 2).reshape(B * N * N, Q, C)
        kf = kv.permute(0, 3, 4, 1, 2).reshape(B * N * N, P, C)
        chunks = []
        for i in range(0, qf.shape[0], self.CHUNK):
            qc, kc = qf[i : i + self.CHUNK], kf[i : i + self.CHUNK]
            oc, _ = self.attn(qc, kc, kc, need_weights=False)
            chunks.append(self.norm(oc + qc))
        out = torch.cat(chunks, dim=0)
        return out.reshape(B, N, N, Q, C).permute(0, 3, 4, 1, 2)


class FeedForward(nn.Module):
    def __init__(self, c: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c, c * mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(c * mult, c)
        )
        self.norm = nn.LayerNorm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C, N, N] -> same."""
        h = x.permute(0, 1, 3, 4, 2)
        h = self.norm(h + self.net(h))
        return h.permute(0, 1, 4, 2, 3)


class ODformer(nn.Module):
    """Full-matrix OD forecaster: [B, H, N, N] -> [B, K, N, N]."""

    def __init__(
        self,
        n_stations: int,
        supports: np.ndarray,
        H: int = 24,
        K: int = 6,
        channels: int = 8,
        n_heads: int = 2,
        period_p: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.N = n_stations
        self.H, self.K, self.C = H, K, channels
        self.register_buffer("supports", torch.as_tensor(supports, dtype=torch.float32))
        self.extractor = PeriodicityExtractor(H, period_p)
        # Store the selected lags in the checkpoint for inference.
        self.register_buffer("period_buf", self.extractor.period_idx.clone())

        self.lift = nn.Conv2d(1, channels, kernel_size=1)
        self.enc_spatial = SpatialDependency(channels, supports.shape[0], n_heads)
        self.enc_attn = PeriodSparseAttention(channels, n_heads, dropout)
        self.enc_ffn = FeedForward(channels, dropout=dropout)

        self.dec_query = nn.Parameter(torch.randn(K, channels) * 0.02)
        self.dec_spatial = SpatialDependency(channels, supports.shape[0], n_heads)
        self.dec_self = PeriodSparseAttention(channels, n_heads, dropout)
        self.dec_ffn1 = FeedForward(channels, dropout=dropout)
        self.dec_cross = PeriodSparseAttention(channels, n_heads, dropout)
        self.dec_ffn2 = FeedForward(channels, dropout=dropout)
        self.out = nn.Conv2d(channels, 1, kernel_size=1)

    def _lift(self, x: torch.Tensor) -> torch.Tensor:
        """Project log-transformed counts from [B, T, N, N] to [B, T, C, N, N]."""
        B, T, N, _ = x.shape
        z = torch.log1p(x.clamp_min(0).float())
        return self.lift(z.reshape(B * T, 1, N, N)).reshape(B, T, self.C, N, N)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        """Map [B, H, N, N] counts to [B, K, N, N] forecasts."""
        B, H, N, _ = x_hist.shape
        if self.training:
            self.period_buf = self.extractor.period_idx.to(self.period_buf.device)
        else:
            self.extractor.period_idx = self.period_buf.cpu()
        idx = self.extractor.period_idx.to(x_hist.device)
        mem = self._lift(x_hist.index_select(1, idx))
        mem = self.enc_ffn(self.enc_attn(self.enc_spatial(mem, self.supports), mem))

        last = x_hist[:, -1:].expand(B, self.K, N, N)
        dec = self._lift(last) + self.dec_query[None, :, :, None, None]
        dec = self.dec_spatial(dec, self.supports)
        dec = self.dec_ffn1(self.dec_self(dec, dec))
        dec = self.dec_ffn2(self.dec_cross(dec, mem))
        pred = self.out(dec.reshape(B * self.K, self.C, N, N)).reshape(B, self.K, N, N)
        return F.softplus(pred)
