"""Calendar splits for training, validation and transfer."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path


def daterange(a: str, b: str) -> list[str]:
    start = date.fromisoformat(a)
    end = date.fromisoformat(b)
    out = []
    cur = start
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


IN_REGIME = {
    "train": daterange("2019-07-01", "2019-07-24"),
    "val": daterange("2019-07-25", "2019-07-28"),
    "test": daterange("2019-07-29", "2019-07-31"),
}

SHIFT = {
    "pretrain": daterange("2019-07-01", "2019-07-31"),
    "test": daterange("2020-05-01", "2020-06-30"),
}

FEWSHOT_WINDOWS_DAYS = [1, 3, 7, 14]


def fewshot(window_days: int) -> dict:
    adapt_end = date(2020, 5, 1) + timedelta(days=window_days - 1)
    return {
        "pretrain": SHIFT["pretrain"],
        "adapt": daterange("2020-05-01", adapt_end.isoformat()),
        "test": daterange((adapt_end + timedelta(days=1)).isoformat(), "2020-06-30"),
    }


def all_splits() -> dict:
    fs = {str(w): fewshot(w) for w in FEWSHOT_WINDOWS_DAYS}
    return {"in_regime": IN_REGIME, "shift": SHIFT, "few_shot": fs}


def save(path: Path) -> None:
    Path(path).write_text(json.dumps(all_splits(), indent=2))


def chronological_split(starts: list[int], K: int, val_frac: float = 0.2):
    """Reserve the final windows for validation without overlapping target hours.

    Input histories may overlap. If the split leaves no fitting windows,
    return all starts for fitting and an empty validation set.
    """
    starts = list(starts)
    if not starts:
        return [], []
    n_val = max(1, int(round(len(starts) * val_frac)))
    if n_val >= len(starts):
        return starts, []
    val = starts[-n_val:]
    fit = [s for s in starts[:-n_val] if s + K <= val[0]]
    if not fit:
        return starts, []
    return fit, val
