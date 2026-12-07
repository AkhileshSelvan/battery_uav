"""Data validation and sensor plausibility checks for the NASA PCoE Battery Dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class ValidationResult:
    """Structured output of dataset validation checks."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def validate_nasa_cycles(df: pd.DataFrame) -> ValidationResult:
    """Validate cleaned NASA cycle-level summary dataframe."""
    errors: list[str] = []
    warnings: list[str] = []

    required = [
        "battery_id", "uid", "cycle_idx", "timestamp_s", "capacity_Ah",
        "soh_nominal_pct", "soh_initial_pct", "mean_power_W", "total_energy_Wh",
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return ValidationResult(False, errors, warnings, {})

    dup_keys = int(df.duplicated(subset=["battery_id", "uid"]).sum())
    if dup_keys > 0:
        errors.append(f"Found {dup_keys} duplicate (battery_id, uid) rows.")

    non_mono = 0
    for _, grp in df.groupby("battery_id", sort=False):
        if not grp["timestamp_s"].is_monotonic_increasing:
            non_mono += 1
    if non_mono > 0:
        errors.append(f"{non_mono} batteries have non-monotonic timestamps.")

    invalid_re = int((df["last_Re_Ohm"].dropna() <= 0).sum() + (df["last_Re_Ohm"].dropna() >= 1.0).sum()) if "last_Re_Ohm" in df.columns else 0
    if invalid_re > 0:
        errors.append(f"Found {invalid_re} out-of-bounds Re values outside (0, 1.0) Ohm.")

    invalid_rct = int((df["last_Rct_Ohm"].dropna() <= 0).sum() + (df["last_Rct_Ohm"].dropna() >= 2.0).sum()) if "last_Rct_Ohm" in df.columns else 0
    if invalid_rct > 0:
        errors.append(f"Found {invalid_rct} out-of-bounds Rct values outside (0, 2.0) Ohm.")

    stats = {
        "rows": int(len(df)),
        "batteries": int(df["battery_id"].nunique()),
        "dup_keys": dup_keys,
        "non_monotonic_batteries": non_mono,
        "valid_efficiency_rows": int(df["efficiency_valid"].sum()) if "efficiency_valid" in df.columns else 0,
    }
    return ValidationResult(len(errors) == 0, errors, warnings, stats)


def validate_nasa_timeseries(df: pd.DataFrame) -> ValidationResult:
    """Validate NASA operational discharge time-series dataframe."""
    errors: list[str] = []
    warnings: list[str] = []

    required = [
        "battery_id", "cycle_idx", "Time", "dt_s",
        "Voltage_measured", "Current_measured", "Temperature_measured", "power_discharge_W",
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return ValidationResult(False, errors, warnings, {})

    v_glitch = int(((df["Voltage_measured"] < 1.5) | (df["Voltage_measured"] > 4.4)).sum())
    if v_glitch > 0:
        warnings.append(f"{v_glitch} samples with Voltage_measured outside [1.5, 4.4] V.")

    t_glitch = int(((df["Temperature_measured"] < 0.0) | (df["Temperature_measured"] > 75.0)).sum())
    if t_glitch > 0:
        warnings.append(f"{t_glitch} samples with Temperature_measured outside [0, 75] degC.")

    stats = {
        "rows": int(len(df)),
        "batteries": int(df["battery_id"].nunique()),
        "cycles": int(df[["battery_id", "cycle_idx"]].drop_duplicates().shape[0]),
        "voltage_glitches": v_glitch,
        "temp_glitches": t_glitch,
    }
    return ValidationResult(len(errors) == 0, errors, warnings, stats)
