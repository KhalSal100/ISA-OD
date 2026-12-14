"""DCRNN for selected OD pairs (Li et al., ICLR 2018)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn


def _scaled_laplacian(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    adj = adj + np.eye(n)
    d = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(d, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat = np.diag(d_inv_sqrt)
    lap = np.eye(n) - d_mat @ adj @ d_mat
    lmax = 2.0
    return (2 / lmax) * lap - np.eye(n)


def _build_supports(adj: np.ndarray, max_step: int = 2):
    lap = _scaled_laplacian(adj)
    supports = [sp.coo_matrix(np.eye(adj.shape[0])), sp.coo_matrix(lap)]
    for _ in range(2, max_step):
        supports.append(2 * sp.coo_matrix(lap) @ supports[-1] - supports[-2])
    out = []
    for s in supports[:max_step]:
        coo = s.tocoo()
        idx = torch.LongTensor(np.vstack([coo.row, coo.col]))
        val = torch.FloatTensor(coo.data)
        out.append(torch.sparse_coo_tensor(idx, val, torch.Size(coo.shape)).coalesce())
    return out


class DCGRUCell(nn.Module):
    def __init__(self, num_units: int, num_nodes: int, input_dim: int, supports, cheb_k: int = 2):
        super().__init__()
        self.num_units = num_units
        self.num_nodes = num_nodes
        self.supports = supports
        self.input_dim = input_dim
        self.cheb_k = cheb_k
        self.gconv_gate = nn.Linear((cheb_k * (input_dim + num_units)), 2 * num_units, bias=True)
        self.gconv_update = nn.Linear((cheb_k * (input_dim + num_units)), num_units, bias=True)

    def _gconv(self, x: torch.Tensor, supports, linear: nn.Linear) -> torch.Tensor:
        B, N, C = x.shape
        out = []
        for sup in supports:
            out.append(torch.einsum("ij,bjc->bic", sup.to(x.device).to_dense(), x))
        xg = torch.cat(out, dim=-1)
        return linear(xg)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, h], dim=-1)
        z_r = torch.sigmoid(self._gconv(inp, self.supports, self.gconv_gate))
        z, r = z_r.chunk(2, dim=-1)
        cand = torch.cat([x, r * h], dim=-1)
        hc = torch.tanh(self._gconv(cand, self.supports, self.gconv_update))
        return z * h + (1 - z) * hc


class DCRNN(nn.Module):
    def __init__(self, num_nodes: int, input_dim: int = 1, rnn_units: int = 64, num_layers: int = 2, horizon: int = 6, max_diffusion_step: int = 2, adj_mx: np.ndarray | None = None):
        super().__init__()
        self.num_nodes = num_nodes
        self.horizon = horizon
        if adj_mx is None:
            adj_mx = np.eye(num_nodes)
        supports = _build_supports(adj_mx, max_diffusion_step)
        self.register_buffer("supports_0", supports[0].to_dense() if supports else torch.eye(num_nodes))
        self.supports = supports
        self.cells = nn.ModuleList([DCGRUCell(rnn_units, num_nodes, input_dim if i == 0 else rnn_units, supports) for i in range(num_layers)])
        self.proj = nn.Linear(rnn_units, 1)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        B, T, N, _ = source.shape if source.dim() == 4 else (*source.shape[:2], self.num_nodes, 1)
        if source.dim() == 3:
            source = source.unsqueeze(-1)
        h = [torch.zeros(B, N, self.cells[0].num_units, device=source.device) for _ in self.cells]
        for t in range(T):
            x = source[:, t, :, :]
            for i, cell in enumerate(self.cells):
                h[i] = cell(x, h[i])
                x = h[i]
        outs = []
        x = torch.zeros(B, N, 1, device=source.device)
        for _ in range(self.horizon):
            for i, cell in enumerate(self.cells):
                h[i] = cell(x, h[i])
                x = h[i]
            outs.append(self.proj(x).squeeze(-1))
            x = outs[-1].unsqueeze(-1)
        return torch.stack(outs, dim=1)
