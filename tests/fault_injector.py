"""Synthetic Fault Injector (4 UAV Battery Pack Faults) for End-to-End Verification.

Four physical & sensor faults injected onto clean NASA PCoE waveforms / cycle histories:
  1. coulomb_drift     - Current sensor bias (+0.45 A) causing open-loop Coulomb drift
  2. resistance_surge  - Sudden internal resistance jump (+0.15 Ohm) & terminal voltage sag
  3. thermal_excursion - Localized heating / thermal runaway precursor (+18 C + dT/dt ramp)
  4. accelerated_fade  - Knee-point accelerated capacity fade & resistance growth
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


SYNTHETIC_FAULTS = (
    "coulomb_drift",
    "resistance_surge",
    "thermal_excursion",
    "accelerated_fade",
)


def inject_coulomb_drift(
    ts_df: pd.DataFrame,
    bias_a: float = 0.55,
    start_frac: float = 0.20,
) -> pd.DataFrame:
    """Fault 1: Inject persistent current-sensor bias causing open-loop Coulomb counting drift."""
    df = ts_df.copy().sort_values("Time").reset_index(drop=True)
    idx0 = int(len(df) * start_frac)
    # Bias measured current (keeping true terminal Voltage_measured intact -> EKF detects drift!)
    df.loc[idx0:, "Current_measured"] = df.loc[idx0:, "Current_measured"] + float(bias_a)
    return df


def inject_resistance_surge(
    ts_df: pd.DataFrame,
    delta_r0_ohm: float = 0.28,
    extra_sag_v: float = 0.55,
    start_frac: float = 0.35,
) -> pd.DataFrame:
    """Fault 2: Inject sudden ohmic resistance surge / soft internal short causing voltage sag."""
    df = ts_df.copy().sort_values("Time").reset_index(drop=True)
    idx0 = int(len(df) * start_frac)
    i_dis = np.maximum(-df["Current_measured"].to_numpy(dtype=float), 0.0)
    v = df["Voltage_measured"].to_numpy(dtype=float).copy()
    v[idx0:] = np.maximum(1.5, v[idx0:] - i_dis[idx0:] * float(delta_r0_ohm) - float(extra_sag_v))
    df["Voltage_measured"] = v
    return df


def inject_thermal_excursion(
    ts_df: pd.DataFrame,
    peak_delta_c: float = 22.0,
    start_frac: float = 0.35,
) -> pd.DataFrame:
    """Fault 3: Inject rapid thermal excursion / cooling failure ramp on cell surface temperature."""
    df = ts_df.copy().sort_values("Time").reset_index(drop=True)
    idx0 = int(len(df) * start_frac)
    n_fault = len(df) - idx0
    if n_fault > 0:
        ramp = np.linspace(3.0, float(peak_delta_c), n_fault)
        df.loc[idx0:, "Temperature_measured"] = df.loc[idx0:, "Temperature_measured"].to_numpy(dtype=float) + ramp
    return df


def inject_accelerated_fade(
    cycle_df: pd.DataFrame,
    extra_fade_pct_per_cycle: float = 0.65,
    r_growth_per_cycle: float = 0.035,
    start_frac: float = 0.45,
) -> pd.DataFrame:
    """Fault 4: Inject accelerated lithium-plating knee-point capacity fade & resistance growth."""
    df = cycle_df.copy().sort_values("cycle_idx").reset_index(drop=True)
    idx0 = max(1, int(len(df) * start_frac))
    k_excess = np.arange(len(df) - idx0, dtype=float) + 1.0

    soh = df["soh_initial_pct"].to_numpy(dtype=float).copy()
    soh[idx0:] = np.maximum(50.0, soh[idx0:] - k_excess * float(extra_fade_pct_per_cycle))
    df["soh_initial_pct"] = soh
    if "capacity_Ah" in df.columns and "initial_cap_Ah" in df.columns:
        df["capacity_Ah"] = df["initial_cap_Ah"] * (df["soh_initial_pct"] / 100.0)

    if "last_Re_Ohm" in df.columns:
        re = df["last_Re_Ohm"].to_numpy(dtype=float).copy()
        re[idx0:] = re[idx0:] * (1.0 + k_excess * float(r_growth_per_cycle))
        df["last_Re_Ohm"] = re
    return df


def inject_fault_into_pack(
    cell_timeseries_map: dict[str, pd.DataFrame],
    cell_cycles_map: dict[str, pd.DataFrame],
    fault_type: str,
    target_cell: str = "C4",
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Inject one of the 4 synthetic faults into a target cell inside a multi-cell pack."""
    if fault_type not in SYNTHETIC_FAULTS:
        raise ValueError(f"Unknown fault_type '{fault_type}'. Expected one of {SYNTHETIC_FAULTS}.")
    if target_cell not in cell_timeseries_map:
        raise KeyError(f"Target cell '{target_cell}' not present in pack.")

    ts_out = {k: v.copy() for k, v in cell_timeseries_map.items()}
    cyc_out = {k: v.copy() for k, v in cell_cycles_map.items()}

    if fault_type == "coulomb_drift":
        ts_out[target_cell] = inject_coulomb_drift(ts_out[target_cell])
        expected_channel = "current_A"
    elif fault_type == "resistance_surge":
        ts_out[target_cell] = inject_resistance_surge(ts_out[target_cell])
        expected_channel = "voltage_V"
    elif fault_type == "thermal_excursion":
        ts_out[target_cell] = inject_thermal_excursion(ts_out[target_cell])
        expected_channel = "temp_above_ambient_degC"
    else:  # accelerated_fade
        cyc_out[target_cell] = inject_accelerated_fade(cyc_out[target_cell])
        expected_channel = None

    meta = {
        "fault_type": fault_type,
        "target_cell": target_cell,
        "expected_channel_hint": expected_channel,
    }
    return ts_out, cyc_out, meta
