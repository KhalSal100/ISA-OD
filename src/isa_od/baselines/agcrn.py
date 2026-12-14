"""AGCRN for selected OD pairs (Bai et al., NeurIPS 2020).

Node embeddings define the adaptive adjacency between station pairs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AVWGCN(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, cheb_k: int, embed_dim: int):
        super().__init__()
        self.cheb_k = cheb_k
        self.weights_pool = nn.Parameter(torch.empty(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.empty(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.zeros_(self.bias_pool)

    def forward(self, x: torch.Tensor, node_embeddings: torch.Tensor) -> torch.Tensor:
        n = node_embeddings.shape[0]
        supports = F.softmax(F.relu(node_embeddings @ node_embeddings.t()), dim=1)
        support_set = [torch.eye(n, device=supports.device), supports]
        for _ in range(2, self.cheb_k):
            support_set.append(2 * supports @ support_set[-1] - support_set[-2])
        supports = torch.stack(support_set, dim=0)
        weights = torch.einsum("nd,dkio->nkio", node_embeddings, self.weights_pool)
        bias = node_embeddings @ self.bias_pool
        x_g = torch.einsum("knm,bmc->bknc", supports, x).permute(0, 2, 1, 3)
        return torch.einsum("bnki,nkio->bno", x_g, weights) + bias


class AGCRNCell(nn.Module):
    def __init__(self, node_num: int, dim_in: int, dim_out: int, cheb_k: int, embed_dim: int):
        super().__init__()
        self.node_num = node_num
        self.hidden_dim = dim_out
        self.gate = AVWGCN(dim_in + dim_out, 2 * dim_out, cheb_k, embed_dim)
        self.update = AVWGCN(dim_in + dim_out, dim_out, cheb_k, embed_dim)

    def forward(self, x: torch.Tensor, state: torch.Tensor, node_embeddings: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x, state], dim=-1)
        z_r = torch.sigmoid(self.gate(inp, node_embeddings))
        z, r = torch.split(z_r, self.hidden_dim, dim=-1)
        hc = torch.tanh(self.update(torch.cat([x, z * state], dim=-1), node_embeddings))
        return r * state + (1 - r) * hc

    def init_hidden(self, b: int) -> torch.Tensor:
        return torch.zeros(b, self.node_num, self.hidden_dim)


class AVWDCRNN(nn.Module):
    def __init__(self, node_num: int, dim_in: int, dim_out: int, cheb_k: int, embed_dim: int, num_layers: int = 1):
        super().__init__()
        self.num_layers = num_layers
        self.cells = nn.ModuleList([AGCRNCell(node_num, dim_in if i == 0 else dim_out, dim_out, cheb_k, embed_dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor, init_state: torch.Tensor, node_embeddings: torch.Tensor):
        cur = x
        out_hidden = []
        for i, cell in enumerate(self.cells):
            state = init_state[i]
            inner = []
            for t in range(cur.shape[1]):
                state = cell(cur[:, t], state, node_embeddings)
                inner.append(state)
            out_hidden.append(state)
            cur = torch.stack(inner, dim=1)
        return cur, out_hidden

    def init_hidden(self, b: int) -> torch.Tensor:
        return torch.stack([c.init_hidden(b) for c in self.cells], dim=0)


class AGCRN(nn.Module):
    def __init__(self, num_nodes: int, input_dim: int = 1, rnn_units: int = 64, embed_dim: int = 10, cheb_k: int = 2, horizon: int = 6, num_layers: int = 2, output_dim: int = 1):
        super().__init__()
        self.num_node = num_nodes
        self.horizon = horizon
        self.output_dim = output_dim
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)
        self.encoder = AVWDCRNN(num_nodes, input_dim, rnn_units, cheb_k, embed_dim, num_layers)
        self.end_conv = nn.Conv2d(1, horizon * output_dim, kernel_size=(1, rnn_units), bias=True)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        init_state = self.encoder.init_hidden(source.shape[0]).to(source.device)
        out, _ = self.encoder(source, init_state, self.node_embeddings)
        out = out[:, -1:, :, :]
        out = self.end_conv(out).squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_node).permute(0, 1, 3, 2)
        return out.squeeze(-1) if self.output_dim == 1 else out
