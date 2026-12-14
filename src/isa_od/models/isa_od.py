"""Inter-station-aware transformer for hourly origin-destination forecasting.

The encoder combines station histories with three station graphs. Horizon
queries decode origin and destination states, whose low-rank interactions
produce negative-binomial means and dispersions for each station pair.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from isa_od.losses.censored import CENSOR_MAX

CENSOR_MIDPOINT = CENSOR_MAX / 2.0  # Midpoint of the suppressed interval [0, 39].


class ISAOD(nn.Module):
    def __init__(
        self,
        n_stations: int,
        graphs: torch.Tensor,
        d_model: int = 128,
        n_heads: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 2,
        dim_feedforward: int = 256,
        H: int = 24,
        K_max: int = 32,
        n_feat: int = 6,
        n_time: int = 4,
        dropout: float = 0.1,
        use_pair_alpha: bool = False,
        head_mode: str = "softplus",
        drift_kappa: float = 100.0,
    ):
        super().__init__()
        if head_mode not in ("softplus", "logmu", "blend", "adaptive", "residual"):
            raise ValueError(f"unknown head_mode {head_mode!r}")
        self.head_mode = head_mode
        # Larger kappa gives more weight to network-wide drift for sparse pairs.
        self.drift_kappa = float(drift_kappa)
        self.dropout_p = dropout
        self.N = n_stations
        self.d_model = d_model
        self.H = H
        self.use_pair_alpha = use_pair_alpha
        self.register_buffer("graphs", torch.as_tensor(graphs, dtype=torch.float32))  # [3, N, N]

        self.input_proj = nn.Linear(n_feat + n_time, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, activation="relu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        self.graph_linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.fusion_ffn = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fusion_norm = nn.LayerNorm(d_model)
        self.memory_fuse_proj = nn.Linear(d_model, d_model)

        self.query_embed = nn.Parameter(torch.randn(K_max, d_model) * 0.02)
        self.query_time_proj = nn.Linear(n_time, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, activation="relu"
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)

        self.origin_proj = nn.Linear(d_model, d_model)
        self.dest_proj = nn.Linear(d_model, d_model)
        self.w_mu = nn.Parameter(torch.randn(d_model) * 0.02)
        self.b_mu = nn.Parameter(torch.tensor(0.0 if head_mode == "logmu" else 2.0))
        self.a_hm = nn.Parameter(torch.tensor(1.0))
        self.w_alpha = nn.Parameter(torch.randn(d_model) * 0.02)
        self.b_alpha = nn.Parameter(torch.tensor(0.0))

        self.pair_mlp = nn.Sequential(
            nn.Linear(H * 5 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        self.pair_out = nn.Linear(32, 1)
        self.pair_alpha_mlp = nn.Sequential(
            nn.Linear(H * 5 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        self.pair_alpha_out = nn.Linear(32, 1)
        self.pair_scale_proj = nn.Linear(n_time, 1)

        # Initialise the level correction to the geometric mean of the two station ratios.
        self.lvl_out = nn.Parameter(torch.tensor(0.5))
        self.lvl_in = nn.Parameter(torch.tensor(0.5))
        # Centre deviations on their running training means.
        self.lvl_rate = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("rate_ref", torch.tensor(0.0))
        self.register_buffer("dev_ref_out", torch.tensor(0.0))
        self.register_buffer("dev_ref_in", torch.tensor(0.0))
        self.register_buffer("dev_ref_seen", torch.tensor(0.0))
        self.dev_momentum = 0.05
        self.freeze_dev_ref = False
        # An additive floor allows positive predictions for pairs with no published history.
        self.w_floor = nn.Parameter(torch.zeros(d_model))
        self.b_floor = nn.Parameter(torch.tensor(-10.0))
        # Start from the historical mean and learn the weight on recent activity.
        self.w_hist = nn.Parameter(torch.tensor(1.0))
        self.w_recent = nn.Parameter(torch.tensor(0.0))

        self.gate_hm_w = nn.Parameter(torch.tensor(0.5))
        self.gate_hm_b = nn.Parameter(torch.tensor(-2.0))
        self.rho_stale = nn.Parameter(torch.tensor(1.0))
        # Track typical drift to calibrate the adaptive head.
        self.register_buffer("stale_ref", torch.tensor(0.0))
        self.register_buffer("stale_ref_seen", torch.tensor(0.0))
        self.stale_momentum = 0.05
        # Freeze the training reference during fine-tuning.
        self.freeze_stale_ref = False
        self.gate_stale = nn.Parameter(torch.tensor(0.0))
        self.gate_obs = nn.Parameter(torch.tensor(0.0))
        self.pair_gate_out = nn.Linear(32, 1)
        nn.init.zeros_(self.pair_gate_out.weight)
        nn.init.zeros_(self.pair_gate_out.bias)

        if head_mode == "residual":
            # A zero residual leaves the initial anchor unchanged.
            nn.init.zeros_(self.w_mu)
            nn.init.zeros_(self.pair_out.weight)
            nn.init.zeros_(self.pair_out.bias)
            with torch.no_grad():
                self.b_mu.fill_(0.0)
        if head_mode == "logmu":
            # Initialise the log-mean head at 1 + the historical mean.
            nn.init.zeros_(self.w_mu)
            nn.init.zeros_(self.pair_out.weight)
            nn.init.zeros_(self.pair_out.bias)

    def station_states(self, station_feats: torch.Tensor, tf_hist: torch.Tensor):
        """[B, H, N, F], [B, H, 4] -> temporal states [B, N, H, d]."""
        B, H, N, _ = station_feats.shape
        tfh = tf_hist[:, :, None, :].expand(B, H, N, tf_hist.shape[-1])
        inp = torch.cat([station_feats, tfh], dim=-1)
        h = self.input_proj(inp).permute(0, 2, 1, 3).reshape(B * N, H, self.d_model)
        enc = self.encoder(h)
        return enc.reshape(B, N, H, self.d_model)

    def fuse(self, states: torch.Tensor) -> torch.Tensor:
        """Graph-propagate station states. states: [B, N, d] -> [B, N, d]."""
        props = []
        for g, lin in zip(self.graphs, self.graph_linears):
            props.append(torch.einsum("ij,bjd->bid", g, lin(states)))
        fused = self.fusion_ffn(torch.cat([states] + props, dim=-1))
        return self.fusion_norm(fused + states)

    def forward(
        self,
        station_feats: torch.Tensor,
        pair_hist: torch.Tensor,
        tf_hist: torch.Tensor,
        tf_tgt: torch.Tensor,
        hm_tgt: torch.Tensor,
        dev_out: torch.Tensor | None = None,
        dev_in: torch.Tensor | None = None,
        recent_pair: torch.Tensor | None = None,
        rate_drop: torch.Tensor | None = None,
    ):
        """Return mean and dispersion tensors of shape [B, K, N, N].

        The residual head uses optional [B, N] log deviations for departures
        and arrivals to rescale the historical mean.
        """
        B, H, N, _ = station_feats.shape
        K = tf_tgt.shape[1]
        states = self.station_states(station_feats, tf_hist)  # [B, N, H, d]
        fused = self.fuse(states[:, :, -1])  # [B, N, d]

        enc_flat = states.reshape(B * N, H, self.d_model)
        fused_tok = self.memory_fuse_proj(fused).reshape(B * N, 1, self.d_model)
        memory = torch.cat([enc_flat, fused_tok], dim=1)  # [B*N, H+1, d]

        q = self.query_embed[:K].unsqueeze(0) + self.query_time_proj(tf_tgt)  # [B, K, d]
        q = q[:, None, :, :].expand(B, N, K, self.d_model).reshape(B * N, K, self.d_model)
        z = self.decoder(q, memory).reshape(B, N, K, self.d_model)

        o = self.origin_proj(z)
        dd = self.dest_proj(z)

        mu_pre = torch.einsum("bikd,bjkd->bkij", o * self.w_mu, dd)
        alpha_pre = torch.einsum("bikd,bjkd->bkij", o * self.w_alpha, dd)

        pf = pair_hist.permute(0, 2, 3, 1, 4).reshape(B, N * N, H * pair_hist.shape[-1])
        pair_bias = []
        pair_alpha = []
        pair_gate = []
        for k in range(K):
            feats = torch.cat([pf, hm_tgt[:, k].reshape(B, N * N, 1)], dim=-1)
            hidden = self.pair_mlp(feats)
            pair_bias.append(self.pair_out(hidden).reshape(B, N, N))
            if self.head_mode in ("blend", "adaptive"):
                pair_gate.append(self.pair_gate_out(hidden).reshape(B, N, N))
            if self.use_pair_alpha:
                pair_alpha.append(
                    self.pair_alpha_out(self.pair_alpha_mlp(feats)).reshape(B, N, N)
                )
        pair_bias = torch.stack(pair_bias, dim=1)  # [B, K, N, N]
        pair_scale = F.softplus(self.pair_scale_proj(tf_tgt)).squeeze(-1)  # [B, K]

        hm_raw = torch.expm1(hm_tgt.clamp_min(0.0))  # invert log1p from the dataset

        if self.head_mode == "adaptive":
            obs_h = pair_hist[..., 1]                          # [B, H, N, N]
            cens_h = pair_hist[..., 2]
            x_h = torch.expm1(pair_hist[..., 0].clamp_min(0.0))
            hm_h = torch.expm1(pair_hist[..., 3].clamp_min(0.0))

            # Only compare hours with a historical reference.
            has_mem = (hm_h > 0).float()

            # Estimate drift from the mean level, using midpoints for suppressed hours.
            seen_h = (obs_h + cens_h) * has_mem
            n_seen_h = seen_h.sum(dim=1).clamp_min(1.0)
            level = (x_h * obs_h + CENSOR_MIDPOINT * cens_h) * has_mem
            recent = level.sum(dim=1) / n_seen_h
            hm_win = (hm_h * seen_h).sum(dim=1) / n_seen_h
            stale_pair = torch.log1p(recent) - torch.log1p(hm_win)

            # Pool across station pairs within each window.
            tot = seen_h.sum(dim=(1, 2, 3)).clamp_min(1.0)             # [B]
            recent_net = level.sum(dim=(1, 2, 3)) / tot
            hm_net = (hm_h * seen_h).sum(dim=(1, 2, 3)) / tot
            stale_net = (torch.log1p(recent_net) - torch.log1p(hm_net))[:, None, None]

            # Pairs with fewer observations borrow more of the network estimate.
            if self.drift_kappa > 0:
                n_seen = seen_h.sum(dim=1)                              # [B, N, N]
                lam = n_seen / (n_seen + self.drift_kappa)
                stale = lam * stale_pair + (1.0 - lam) * stale_net
            else:
                stale = stale_pair
            obs_rate = obs_h.mean(dim=1)
            if self.training and not self.freeze_stale_ref:
                with torch.no_grad():
                    # Exclude pairs without history from the running reference.
                    w_mem = (seen_h.sum(dim=1) > 0).float()
                    batch_ref = (stale * w_mem).sum() / w_mem.sum().clamp_min(1.0)
                    if float(self.stale_ref_seen) == 0.0:
                        self.stale_ref.copy_(batch_ref)
                        self.stale_ref_seen.fill_(1.0)
                    else:
                        self.stale_ref.mul_(1 - self.stale_momentum).add_(
                            self.stale_momentum * batch_ref
                        )
            scale = torch.exp(torch.clamp(self.rho_stale * (stale - self.stale_ref), -5.0, 2.0))
            hm_raw = hm_raw * scale.unsqueeze(1)
            stale_k = stale.unsqueeze(1)
            obs_k = obs_rate.unsqueeze(1)
        else:
            stale_k = obs_k = None

        log_hm = torch.log1p(hm_raw)
        base_logit = mu_pre + pair_scale[:, :, None, None] * pair_bias + self.b_mu
        if self.head_mode == "residual":
            # Bound the residual before exponentiation.
            delta = torch.clamp(base_logit, -4.0, 4.0)
            floor = F.softplus(
                torch.einsum("bikd,bjkd->bkij", o * self.w_floor, dd) + self.b_floor
            )
            anchor = hm_raw
            if dev_out is not None and dev_in is not None:
                if self.training and not self.freeze_dev_ref:
                    with torch.no_grad():
                        mo, mi = dev_out.mean(), dev_in.mean()
                        if float(self.dev_ref_seen) == 0.0:
                            self.dev_ref_out.copy_(mo)
                            self.dev_ref_in.copy_(mi)
                            self.dev_ref_seen.fill_(1.0)
                        else:
                            self.dev_ref_out.mul_(1 - self.dev_momentum).add_(self.dev_momentum * mo)
                            self.dev_ref_in.mul_(1 - self.dev_momentum).add_(self.dev_momentum * mi)
                lvl = (self.lvl_out * (dev_out - self.dev_ref_out)[:, :, None]
                       + self.lvl_in * (dev_in - self.dev_ref_in)[:, None, :])
                anchor = hm_raw * torch.exp(torch.clamp(lvl, -4.0, 2.0))[:, None]
            if recent_pair is not None:
                anchor = self.w_hist * anchor + self.w_recent * recent_pair[:, None]
            mu = (anchor * torch.exp(delta) + floor).clamp_min(1e-6)
        elif self.head_mode == "logmu":
            mu = torch.exp(torch.clamp(self.a_hm * log_hm + base_logit, -9.0, 10.0))
        elif self.head_mode in ("blend", "adaptive"):
            gate = self.gate_hm_w * log_hm + self.gate_hm_b + torch.stack(pair_gate, dim=1)
            if self.head_mode == "adaptive":
                gate = gate + self.gate_stale * stale_k + self.gate_obs * (obs_k - 0.5)
            w = torch.sigmoid(gate)
            mu = w * hm_raw + (1.0 - w) * F.softplus(base_logit + log_hm)
            mu = mu.clamp_min(1e-6)
        else:
            mu = F.softplus(base_logit + log_hm)
        if self.use_pair_alpha:
            pair_alpha = torch.stack(pair_alpha, dim=1)  # [B, K, N, N]
            alpha = 1e-3 + F.softplus(alpha_pre + pair_alpha + self.b_alpha)
        else:
            alpha = 1e-3 + F.softplus(alpha_pre + self.b_alpha)
        return mu, alpha
