"""Sydney OD sliding-window datasets built from the processed month tensors."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .tensors import load_month


def _time_features(dates: list[str]) -> torch.Tensor:
    """[T, 4]: sin/cos hour-of-day, sin/cos day-of-week."""
    T = len(dates) * 24
    hours = torch.arange(T) % 24
    dows = torch.tensor(
        [datetime.strptime(d, "%Y-%m-%d").weekday() for d in dates], dtype=torch.float32
    ).repeat_interleave(24)
    hf = hours.float() / 24.0
    df = dows / 7.0
    return torch.stack(
        [
            torch.sin(2 * np.pi * hf),
            torch.cos(2 * np.pi * hf),
            torch.sin(2 * np.pi * df),
            torch.cos(2 * np.pi * df),
        ],
        dim=-1,
    )


class SydneyWindows:
    """Hourly sliding windows over one month's OD tensor.

    A window at start s uses timesteps [s, s+H) as input and [s+H, s+H+K) as
    target. Windows never cross the split's date set.
    """

    def __init__(
        self,
        processed_dir: Path | str,
        key: str,
        dates: list[str],
        H: int = 24,
        K: int = 6,
        norm_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
        hm_table: torch.Tensor | None = None,
        hm_rate: torch.Tensor | None = None,
    ):
        mt = load_month(Path(processed_dir), key)
        T, N, _ = mt.x_obs.shape
        date_index = {d: i for i, d in enumerate(mt.dates)}
        allowed = np.zeros(T, dtype=bool)
        for d in dates:
            if d not in date_index:
                raise KeyError(f"date {d} not in month {key}")
            di = date_index[d]
            allowed[di * 24 : (di + 1) * 24] = True
        if not allowed.any():
            raise ValueError("no timesteps selected")

        self.x = torch.from_numpy(mt.x_obs.astype(np.float32))
        self.m_obs = torch.from_numpy(mt.m_obs)
        self.m_cens = torch.from_numpy(mt.m_cens)
        dows = [datetime.strptime(d, "%Y-%m-%d").weekday() for d in mt.dates]
        self.dow_hour = torch.tensor(
            [d * 24 + h for d in dows for h in range(24)], dtype=torch.long
        )
        if hm_table is None:
            hm_table = torch.zeros(168, N, N, dtype=torch.float32)
        self._set_hm_tables(hm_table, hm_rate)

        allowed_t = torch.from_numpy(allowed)
        self.allowed = allowed_t
        self._build_feats(norm_stats)
        self.time_feats = _time_features(mt.dates)

        self.H, self.K, self.T, self.N = H, K, T, N
        self.valid_starts = [
            s
            for s in range(T - H - K + 1)
            if allowed[s : s + H + K].all()
        ]
        if not self.valid_starts:
            raise ValueError("no valid windows for this split")

    def _set_hm_tables(self, hm_table: torch.Tensor, hm_rate: torch.Tensor | None = None) -> None:
        """Attach historical pair means and compute station totals for each weekly time slot."""
        # Training and evaluation splits may be on different devices.
        hm_table = hm_table.to(self.x.device)
        self.hm = hm_table
        self.hm_out = hm_table.sum(2)  # [168, N] typical outflow per station
        self.hm_in = hm_table.sum(1)   # [168, N] typical inflow per station
        self.hm_rate = (torch.zeros_like(hm_table) if hm_rate is None
                        else hm_rate.to(self.x.device))

    def set_hm(self, hm_table: torch.Tensor, recompute_stats: bool = True,
               hm_rate: torch.Tensor | None = None) -> None:
        """Rebuild features after attaching the training history.

        Recompute scales on the training split only. Other splits use the
        training statistics supplied at construction.
        """
        self._set_hm_tables(hm_table, hm_rate)
        self._build_feats(None if recompute_stats else (self.f_mean, self.f_std))

    def _build_feats(self, norm_stats=None) -> None:
        """Build station features and log deviations from the corresponding weekly time slot."""
        dh = self.dow_hour
        out_now = self.x.sum(2)
        in_now = self.x.sum(1)
        # A missing historical baseline gives a neutral deviation.
        hm_o, hm_i = self.hm_out[dh], self.hm_in[dh]
        dev_out = torch.where(hm_o > 0, out_now.log1p() - hm_o.log1p(), torch.zeros_like(out_now))
        dev_in = torch.where(hm_i > 0, in_now.log1p() - hm_i.log1p(), torch.zeros_like(in_now))
        # The output head uses deviations before standardisation.
        self._dev_out, self._dev_in = dev_out, dev_in
        feats = torch.stack(
            [
                out_now.log1p(),
                self.m_cens.sum(2).float().log1p(),
                in_now.log1p(),
                self.m_cens.sum(1).float().log1p(),
                dev_out,
                dev_in,
            ],
            dim=-1,
        )
        if norm_stats is None:
            sel = feats[self.allowed]
            f_mean = sel.mean(dim=(0, 1))
            f_std = sel.std(dim=(0, 1))
            # Use unit scale for constant channels to avoid amplifying rounding errors.
            f_std = torch.where(f_std < 1e-6, torch.ones_like(f_std), f_std)
        else:
            f_mean, f_std = (t.to(feats.device) for t in norm_stats)
        self.f_mean, self.f_std = f_mean, f_std
        self.feats = (feats - f_mean) / f_std

    def apply_synthetic_censoring(self, threshold: int, recompute_stats: bool = False) -> torch.Tensor:
        """Hide published values below threshold and return the mask of newly hidden cells.

        Keep their original values in x_true for scoring and rebuild the input features.
        """
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if not hasattr(self, "x_true"):
            self.x_true = self.x.clone()
        moved = self.m_obs.to(torch.bool) & (self.x_true < float(threshold))
        self.synthetic = moved
        self.x = torch.where(moved, torch.zeros_like(self.x), self.x)
        self.m_obs = self.m_obs & ~moved
        self.m_cens = self.m_cens | moved
        self._build_feats(None if recompute_stats else (self.f_mean, self.f_std))
        return moved

    def treat_absent_as_censored(self) -> int:
        """Treat absent cells as suppressed for the alternative missing-row assumption."""
        newly = (~self.m_obs.to(torch.bool)) & (~self.m_cens.to(torch.bool))
        self.m_cens = self.m_cens | newly
        self._build_feats((self.f_mean, self.f_std))
        return int(newly.sum())

    def stats(self):
        return self.f_mean, self.f_std

    def to(self, device):
        for name in ("hm_out", "hm_in", "hm_rate", "_dev_out", "_dev_in",
                     "f_mean", "f_std", "x_true", "synthetic"):
            if hasattr(self, name):
                setattr(self, name, getattr(self, name).to(device))
        self.x = self.x.to(device)
        self.m_obs = self.m_obs.to(device)
        self.m_cens = self.m_cens.to(device)
        self.feats = self.feats.to(device)
        self.time_feats = self.time_feats.to(device)
        self.hm = self.hm.to(device)
        self.dow_hour = self.dow_hour.to(device)
        return self

    def window(self, s: int) -> dict:
        H, K = self.H, self.K
        xh = self.x[s : s + H]
        dh = self.dow_hour[s : s + H + K]
        hm_hist = self.hm[dh[:H]]
        pair_hist = torch.stack(
            [
                xh.log1p(),
                self.m_obs[s : s + H].float(),
                self.m_cens[s : s + H].float(),
                hm_hist.log1p(),
                # A deviation requires both a published value and a historical mean.
                torch.where(
                    (hm_hist > 0) & self.m_obs[s : s + H],
                    xh.log1p() - hm_hist.log1p(),
                    torch.zeros_like(xh),
                ),
            ],
            dim=-1,
        )
        dev_out_win = self._dev_out[s : s + H].mean(0)
        dev_in_win = self._dev_in[s : s + H].mean(0)
        mo_win = self.m_obs[s : s + H].float()
        recent_pair = (xh * mo_win).sum(0) / mo_win.sum(0).clamp_min(1.0)
        # Publication rates use all released rows as the denominator.
        released = mo_win + self.m_cens[s : s + H].float()
        rate_now = mo_win.sum(0) / released.sum(0).clamp_min(1.0)
        rate_hist = self.hm_rate[dh[:H]].mean(0)
        rate_drop = torch.where(
            (released.sum(0) > 0) & (rate_hist > 0),
            torch.log(rate_now + 0.05) - torch.log(rate_hist + 0.05),
            torch.zeros_like(rate_now),
        )
        out = {
            "station_feats": self.feats[s : s + H],
            "dev_out": dev_out_win,
            "dev_in": dev_in_win,
            "recent_pair": recent_pair,
            "rate_drop": rate_drop,
            "tf_hist": self.time_feats[s : s + H],
            "tf_tgt": self.time_feats[s + H : s + H + K],
            "pair_hist": pair_hist,
            "hm_tgt": self.hm[dh[H:]].log1p(),
            "y": self.x[s + H : s + H + K],
            "m_obs": self.m_obs[s + H : s + H + K],
            "m_cens": self.m_cens[s + H : s + H + K],
        }
        if hasattr(self, "synthetic"):
            out["y_true"] = self.x_true[s + H : s + H + K]
            out["m_synth"] = self.synthetic[s + H : s + H + K]
        return out

    def collate(self, starts: list[int]) -> dict:
        ws = [self.window(s) for s in starts]
        return {k: torch.stack([w[k] for w in ws]) for k in ws[0]}
