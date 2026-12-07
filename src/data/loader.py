"""Raw dataset loaders for NASA PCoE Li-ion Battery Aging Dataset.

Never modifies any files inside data/raw/.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path


def parse_nasa_start_time(val: object) -> float:
    """Parse MATLAB date vector string '[YYYY M D H M S]' into Unix epoch seconds."""
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(val))]
    if len(nums) >= 6:
        try:
            sec_int = int(nums[5])
            micro = int(round((nums[5] - sec_int) * 1_000_000))
            micro = max(0, min(999_999, micro))
            dt = datetime(
                int(nums[0]), int(nums[1]), int(nums[2]),
                int(nums[3]), int(nums[4]), sec_int, micro,
            )
            return dt.timestamp()
        except ValueError:
            return float("nan")
    return float("nan")


def load_nasa_metadata(nasa_dir: Path | None = None) -> pd.DataFrame:
    """Load and chronologically sort NASA metadata.csv by (battery_id, uid)."""
    config = load_config()
    base = nasa_dir or resolve_path(config["paths"]["nasa_raw_dir"])
    meta_path = base / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"NASA metadata.csv not found at {meta_path}")
    meta = pd.read_csv(meta_path)
    for col in ["Capacity", "Re", "Rct"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    meta["timestamp_s"] = meta["start_time"].map(parse_nasa_start_time)
    meta = meta.sort_values(["battery_id", "uid"], kind="stable").reset_index(drop=True)
    return meta


def load_nasa_cycle_timeseries(filename: str, nasa_dir: Path | None = None) -> pd.DataFrame:
    """Load one individual NASA charge, discharge, or impedance CSV file."""
    config = load_config()
    base = nasa_dir or resolve_path(config["paths"]["nasa_raw_dir"])
    fpath = base / "data" / filename
    if not fpath.exists():
        raise FileNotFoundError(f"NASA cycle CSV not found at {fpath}")
    return pd.read_csv(fpath)
