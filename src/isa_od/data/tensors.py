"""Dense OD tensors with censoring masks for one month."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import DAILY_FILES, StationRegistry

CENSOR_THRESHOLD = 40

# The 2019 extract uses AEST. The 2020 extracts use UTC.
HOUR_OFFSETS = {"202005": 10, "202006": 10}


@dataclass
class MonthTensors:
    key: str
    dates: list[str]
    x_obs: np.ndarray
    m_obs: np.ndarray
    m_cens: np.ndarray

    @property
    def T(self) -> int:
        return self.x_obs.shape[0]

    @property
    def N(self) -> int:
        return self.x_obs.shape[1]

    def summary(self) -> dict:
        n_cells = self.m_obs.size
        n_obs = int(self.m_obs.sum())
        n_cens = int(self.m_cens.sum())
        return {
            "key": self.key,
            "T": self.T,
            "N": self.N,
            "observed_cells": n_obs,
            "censored_cells": n_cens,
            "absent_cells": n_cells - n_obs - n_cens,
            "censored_pct": round(100.0 * n_cens / max(n_cells - n_obs, 1), 2),
            "censored_pct_of_rows": round(100.0 * n_cens / (n_obs + n_cens), 2),
            "max_observed": int(self.x_obs.max()),
        }


def build_month(data_root: Path, key: str, reg: StationRegistry) -> MonthTensors:
    idx = reg.index
    df = pd.read_csv(
        Path(data_root) / DAILY_FILES[key],
        usecols=[
            "end_platform_time",
            "date",
            "start_parentId",
            "end_parentId",
            "num_of_trips",
        ],
        dtype={"start_parentId": str, "end_parentId": str},
    ).dropna(subset=["start_parentId", "end_parentId", "end_platform_time", "date", "num_of_trips"])
    df = df[df["start_parentId"] != df["end_parentId"]].copy()
    dates = sorted(df["date"].unique())
    dmap = {d: i for i, d in enumerate(dates)}
    t = df["date"].map(dmap).to_numpy() * 24 + df["end_platform_time"].str.slice(0, 2).astype(int).to_numpy()
    o = df["start_parentId"].map(idx).to_numpy()
    d = df["end_parentId"].map(idx).to_numpy()
    v = df["num_of_trips"].to_numpy()
    if pd.isna(o).any() or pd.isna(d).any():
        raise ValueError(f"{key}: station ids missing from registry")
    o = o.astype(np.int64)
    d = d.astype(np.int64)
    dup = pd.DataFrame({"t": t, "o": o, "d": d}).duplicated().sum()
    if dup:
        raise ValueError(f"{key}: {dup} duplicate (date,hour,origin,destination) cells")
    T, N = len(dates) * 24, reg.n
    x = np.zeros((T, N, N), dtype=np.uint16)
    m_obs = np.zeros((T, N, N), dtype=bool)
    m_cens = np.zeros((T, N, N), dtype=bool)
    obs = v >= 0
    if v[obs].max(initial=0) > 65535:
        raise ValueError(f"{key}: observed count exceeds uint16 range")
    x[t[obs], o[obs], d[obs]] = v[obs]
    m_obs[t[obs], o[obs], d[obs]] = True
    m_cens[t[~obs], o[~obs], d[~obs]] = True
    return MonthTensors(key=key, dates=dates, x_obs=x, m_obs=m_obs, m_cens=m_cens)


def save_month(mt: MonthTensors, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"month_{mt.key}.npz"
    np.savez_compressed(
        path,
        x_obs=mt.x_obs,
        m_obs=mt.m_obs,
        m_cens=mt.m_cens,
        dates=np.array(mt.dates),
    )
    return path


def align_hours(mt: "MonthTensors", offset: int) -> "MonthTensors":
    """Shift to local time and clear any hours that wrap across the month boundary."""
    if not offset:
        return mt
    x = np.roll(mt.x_obs, offset, axis=0)
    mo = np.roll(mt.m_obs, offset, axis=0)
    mc = np.roll(mt.m_cens, offset, axis=0)
    x[:offset] = 0
    mo[:offset] = False
    mc[:offset] = False
    return MonthTensors(key=mt.key, dates=mt.dates, x_obs=x, m_obs=mo, m_cens=mc)


def load_month(out_dir: Path, key: str, align: bool = True) -> MonthTensors:
    z = np.load(Path(out_dir) / f"month_{key}.npz", allow_pickle=False)
    mt = MonthTensors(
        key=key,
        dates=[str(d) for d in z["dates"]],
        x_obs=z["x_obs"],
        m_obs=z["m_obs"],
        m_cens=z["m_cens"],
    )
    return align_hours(mt, HOUR_OFFSETS.get(key, 0)) if align else mt
