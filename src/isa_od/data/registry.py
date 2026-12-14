"""Station registry aligned across the three monthly extracts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MONTH_KEYS = ("201907", "202005", "202006")

DAILY_FILES = {
    "201907": "month_data_201907/data_output_daily_hourly_july_tapoff.csv",
    "202005": "month_data_202005/data_output_daily_hourly_may2020_tapoff.csv",
    "202006": "month_data_202006/data_output_daily_hourly_june2020_tapoff.csv",
}

AGG_FILES = {
    "201907": "month_data_201907/data_output_hourly_july_tapoff.csv",
    "202005": "month_data_202005/data_output_hourly_may2020_tapoff.csv",
    "202006": "month_data_202006/data_output_hourly_june2020_tapoff.csv",
}


@dataclass
class StationRegistry:
    table: pd.DataFrame

    @classmethod
    def build(cls, data_root: Path) -> "StationRegistry":
        rows: dict[str, dict] = {}
        for key in MONTH_KEYS:
            path = Path(data_root) / DAILY_FILES[key]
            df = pd.read_csv(
                path,
                usecols=["start_parentId", "start_station", "end_parentId", "end_station"],
                dtype=str,
            ).dropna(subset=["start_parentId", "end_parentId"])
            for side in ("start", "end"):
                sub = df[[f"{side}_parentId", f"{side}_station"]].drop_duplicates()
                for pid, name in sub.itertuples(index=False, name=None):
                    e = rows.setdefault(pid, {m: False for m in MONTH_KEYS})
                    e[key] = True
                    e.setdefault("names", []).append(name)
        records = []
        for pid, e in rows.items():
            names = pd.Series([n for n in e.get("names", []) if isinstance(n, str)], dtype=object)
            if names.empty:
                continue
            records.append(
                {
                    "parentId": pid,
                    "canonical_name": names.mode().iat[0],
                    "n_name_variants": int(names.nunique()),
                    **{m: e[m] for m in MONTH_KEYS},
                }
            )
        table = pd.DataFrame(records).sort_values("parentId").reset_index(drop=True)
        return cls(table)

    @property
    def n(self) -> int:
        return len(self.table)

    @property
    def index(self) -> dict[str, int]:
        return {pid: i for i, pid in enumerate(self.table["parentId"])}

    def save(self, path: Path) -> None:
        self.table.to_csv(path, index=False)

    @classmethod
    def load(cls, path: Path) -> "StationRegistry":
        return cls(pd.read_csv(path, dtype={"parentId": str}))
