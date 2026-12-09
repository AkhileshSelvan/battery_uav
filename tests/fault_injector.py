"""Synthetic Fault-Injection Scenarios (Section 6.2) for uav_battery_ivhm DAQ logs & NASA waveforms.

Supports both:
  - Multi-cell DAQ DataFrame scenarios (Vc1..VcN, Vpack, Ipack, Tc1..TcK, BAL_STAT):
      1. soft_internal_short   - Parasitic drain on Cell #3 + BAL_STAT spike + resting dV >= 50 mV
      2. high_resistance_tab   - 1.6x R0 multiplier on Cell #5 during throttle bursts -> Rdc +35% & sag
      3. cooling_duct_blockage - +0.5 degC/min ramp on Tc2 while holding Tc1/Tc3 nominal -> dT >= 5 degC
      4. current_sensor_offset - +0.3 A DC bias on Ipack during idle/hover -> Coulomb vs EKF divergence
  - Legacy NASA PCoE single-cell waveform helpers (SYNTHETIC_FAULTS, inject_fault_into_pack, etc.)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


SYNTHETIC_DAQ_FAULTS = (
    "soft_internal_short",
    "high_resistance_tab",
    "cooling_duct_blockage",
    "current_sensor_offset",
)

SYNTHETIC_FAULTS = (
    "coulomb_drift",
    "resistance_surge",
    "thermal_excursion",
    "accelerated_fade",
)


def inject_soft_internal_short(
    df: pd.DataFrame,
    target_cell: int = 3,
    parasitic_drop_v: float = 0.085,
    start_frac: float = 0.25,
) -> pd.DataFrame:
    """Scenario 1: Parasitic drain on Cell #3 causing resting dV >= 50 mV and BAL_STAT spike."""
    out = df.copy().reset_index(drop=True)
    col = f"Vc{target_cell}"
    if col not in out.columns:
        raise KeyError(f"Column '{col}' not found in DAQ log.")

    idx0 = int(len(out) * start_frac)
    n_fault = len(out) - idx0
    if n_fault > 0:
        ramp = np.linspace(0.02, parasitic_drop_v, n_fault)
        out.loc[idx0:, col] = out.loc[idx0:, col].to_numpy(dtype=float) - ramp
        bal = out["BAL_STAT"].to_numpy(dtype=int).copy() if "BAL_STAT" in out.columns else np.zeros(len(out), dtype=int)
        bal[idx0:] |= (1 << (target_cell - 1))
        out["BAL_STAT"] = bal
        if "Vpack" in out.columns:
            vc_cols = [c for c in out.columns if c.startswith("Vc") and c[2:].isdigit()]
            if vc_cols:
                out["Vpack"] = out[vc_cols].sum(axis=1)
    return out


def inject_high_resistance_tab(
    df: pd.DataFrame,
    target_cell: int = 5,
    r_multiplier: float = 1.6,
    base_r0_ohm: float = 0.085,
    start_frac: float = 0.25,
) -> pd.DataFrame:
    """Scenario 2: Multiply Cell #5 internal resistance by 1.6x during throttle bursts."""
    out = df.copy().reset_index(drop=True)
    col = f"Vc{target_cell}"
    if col not in out.columns:
        raise KeyError(f"Column '{col}' not found in DAQ log.")

    idx0 = int(len(out) * start_frac)
    i_arr = out["Ipack"].to_numpy(dtype=float)
    extra_r = base_r0_ohm * (r_multiplier - 1.0)
    v = out[col].to_numpy(dtype=float).copy()
    v[idx0:] = np.maximum(2.0, v[idx0:] - np.maximum(i_arr[idx0:], 0.0) * extra_r)
    out[col] = v
    if "Vpack" in out.columns:
        vc_cols = [c for c in out.columns if c.startswith("Vc") and c[2:].isdigit()]
        if vc_cols:
            out["Vpack"] = out[vc_cols].sum(axis=1)
    return out


def inject_cooling_duct_blockage(
    df: pd.DataFrame,
    target_sensor: int = 2,
    ramp_c_per_min: float = 0.5,
    start_frac: float = 0.15,
) -> pd.DataFrame:
    """Scenario 3: +0.5 degC/min temperature ramp on Tc2 while Tc1/Tc3 stay nominal."""
    out = df.copy().reset_index(drop=True)
    col = f"Tc{target_sensor}"
    if col not in out.columns:
        raise KeyError(f"Column '{col}' not found in DAQ log.")

    idx0 = int(len(out) * start_frac)
    t_arr = out["timestamp_s"].to_numpy(dtype=float)
    dt_min = np.maximum((t_arr[idx0:] - t_arr[idx0]) / 60.0, 0.0)
    vals = out[col].to_numpy(dtype=float).copy()
    vals[idx0:] = vals[idx0:] + dt_min * float(ramp_c_per_min)
    out[col] = vals
    return out


def inject_current_sensor_offset(
    df: pd.DataFrame,
    bias_a: float = 0.3,
    start_frac: float = 0.10,
) -> pd.DataFrame:
    """Scenario 4: Add +0.3 A DC bias to Ipack causing Coulomb counting vs EKF SoC divergence."""
    out = df.copy().reset_index(drop=True)
    idx0 = int(len(out) * start_frac)
    out.loc[idx0:, "Ipack"] = out.loc[idx0:, "Ipack"].to_numpy(dtype=float) + float(bias_a)
    return out


def inject_coulomb_drift(
    ts_df: pd.DataFrame,
    bias_a: float = 0.55,
    start_frac: float = 0.20,
) -> pd.DataFrame:
    """Inject persistent current-sensor bias onto NASA PCoE timeseries."""
    df = ts_df.copy().sort_values("Time").reset_index(drop=True)
    idx0 = int(len(df) * start_frac)
    df.loc[idx0:, "Current_measured"] = df.loc[idx0:, "Current_measured"] + float(bias_a)
    return df


def inject_resistance_surge(
    ts_df: pd.DataFrame,
    delta_r0_ohm: float = 0.28,
    extra_sag_v: float = 0.55,
    start_frac: float = 0.35,
) -> pd.DataFrame:
    """Inject sudden ohmic resistance surge causing terminal voltage sag on NASA PCoE timeseries."""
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
    """Inject rapid thermal excursion / cooling failure ramp on NASA PCoE timeseries."""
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
    """Inject accelerated capacity fade & resistance growth on NASA PCoE cycle history."""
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
    else:
        cyc_out[target_cell] = inject_accelerated_fade(cyc_out[target_cell])
        expected_channel = None

    return ts_out, cyc_out, {
        "fault_type": fault_type,
        "target_cell": target_cell,
        "expected_channel_hint": expected_channel,
    }
