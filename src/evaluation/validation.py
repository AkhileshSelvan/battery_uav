"""Leakage and split-integrity verification utilities for the NASA-only platform."""

from __future__ import annotations

from typing import Any

import pandas as pd


def verify_no_group_overlap(df: pd.DataFrame, group_col: str, split_col: str = "split") -> dict[str, Any]:
    """Verify zero battery-ID overlap between dev/train/val and held-out test partitions."""
    dev_ids = set(df.loc[df[split_col].isin(["dev", "train"]), group_col].unique())
    val_ids = set(df.loc[df[split_col] == "val", group_col].unique())
    test_ids = set(df.loc[df[split_col] == "test", group_col].unique())

    dv = dev_ids & val_ids
    dt = dev_ids & test_ids
    vt = val_ids & test_ids
    ok = (len(dv) == 0) and (len(dt) == 0) and (len(vt) == 0)
    return {
        "valid": ok,
        "dev_groups": len(dev_ids),
        "val_groups": len(val_ids),
        "test_groups": len(test_ids),
        "overlap_dev_val": list(dv),
        "overlap_dev_test": list(dt),
        "overlap_val_test": list(vt),
    }


def verify_horizon_causality(horizon_df: pd.DataFrame) -> dict[str, Any]:
    """Verify every forecasting row strictly predicts a future cycle."""
    bad_cyc = int((horizon_df["target_cycle_idx"] <= horizon_df["cycle_idx"]).sum())
    bad_hor = int((horizon_df["horizon_cycles"] <= 0).sum())
    return {
        "valid": (bad_cyc == 0) and (bad_hor == 0),
        "non_future_cycle_rows": bad_cyc,
        "non_positive_horizon_cycles": bad_hor,
    }
