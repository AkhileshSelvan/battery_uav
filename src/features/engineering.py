"""Phase 5: Strictly Causal NASA-Only Feature Engineering.

Zero-leakage rules enforced:
- All cycle-level lags, rolling statistics, and fade/impedance rates use ONLY observations <= t
  within the same battery_id.
- Horizon forecasting pairs features at cycle t (plus known horizon delta) with targets at t + k.
- RUL dataset separates clean uncensored EoL-observed cells from right-censored cells.
- Operational time-series forecasting pairs strictly backward-looking lags/rolling/derivatives
  with future targets at t + horizon_steps for Voltage, Current, Power, Energy, and Temperature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path


NASA_CYCLE_BASE_FEATURES = [
    "ambient_temperature",
    "cycle_idx",
    "elapsed_days",
    "initial_cap_Ah",
    "capacity_Ah",
    "soh_nominal_pct",
    "soh_initial_pct",
    "capacity_fade_nominal_Ah",
    "capacity_fade_initial_Ah",
    "prev_soh_initial_pct",
    "delta_soh_1cyc",
    "capacity_fade_rate_per_cycle",
    "rolling3_soh_mean",
    "rolling3_soh_std",
    "last_Re_mOhm",
    "last_Rct_mOhm",
    "imp_ambient_temp_c",
    "re_growth_pct",
    "rct_growth_pct",
    "delta_re_1cyc_mOhm",
    "delta_rct_1cyc_mOhm",
    "duration_s",
    "mean_power_W",
    "max_power_W",
    "total_energy_Wh",
    "start_voltage_V",
    "end_voltage_V",
    "voltage_drop_V",
    "mean_discharge_current_A",
    "is_pulsed_load",
    "mean_temp_degC",
    "max_temp_degC",
    "temp_rise_degC",
    "coulombic_efficiency_pct",
    "energy_efficiency_pct",
]

NASA_CYCLE_HORIZON_FEATURES = NASA_CYCLE_BASE_FEATURES + [
    "horizon_cycles",
]

NASA_TS_FEATURES = [
    "ambient_temperature",
    "cycle_idx",
    "cycle_soh_nominal_pct",
    "cycle_soh_initial_pct",
    "last_Re_mOhm",
    "last_Rct_mOhm",
    "imp_ambient_temp_c",
    "Time",
    "dt_s",
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "power_discharge_W",
    "cum_energy_Wh",
    "soc_cycle_pct",
    "voltage_lag1_V",
    "current_lag1_A",
    "temp_lag1_degC",
    "power_lag1_W",
    "power_lag2_W",
    "power_lag5_W",
    "power_roll5_mean_W",
    "power_roll5_std_W",
    "voltage_roll5_mean_V",
    "temp_roll5_mean_degC",
    "dV_dt_V_per_s",
    "dI_dt_A_per_s",
    "dT_dt_degC_per_s",
    "dP_dt_W_per_s",
]


def engineer_nasa_cycle_features(cycles_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal cycle-level health, impedance, and thermal features per battery."""
    df = cycles_df.sort_values(["battery_id", "cycle_idx"]).copy()
    df["is_pulsed_load"] = df["is_pulsed_load"].astype(float)
    g = df.groupby("battery_id", sort=False)

    df["prev_soh_initial_pct"] = g["soh_initial_pct"].shift(1).fillna(df["soh_initial_pct"])
    df["delta_soh_1cyc"] = df["soh_initial_pct"] - df["prev_soh_initial_pct"]
    df["capacity_fade_rate_per_cycle"] = np.where(
        df["cycle_idx"] > 1,
        (100.0 - df["soh_initial_pct"]) / (df["cycle_idx"] - 1.0),
        0.0,
    )
    df["rolling3_soh_mean"] = g["soh_initial_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["rolling3_soh_std"] = g["soh_initial_pct"].transform(lambda s: s.rolling(3, min_periods=1).std().fillna(0.0))

    df["prev_re_mOhm"] = g["last_Re_mOhm"].shift(1).fillna(df["last_Re_mOhm"])
    df["prev_rct_mOhm"] = g["last_Rct_mOhm"].shift(1).fillna(df["last_Rct_mOhm"])
    df["delta_re_1cyc_mOhm"] = (df["last_Re_mOhm"] - df["prev_re_mOhm"]).fillna(0.0)
    df["delta_rct_1cyc_mOhm"] = (df["last_Rct_mOhm"] - df["prev_rct_mOhm"]).fillna(0.0)
    return df


def build_nasa_cycle_horizon_dataset(feat_df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Build multi-horizon forecasting pairs (cycle t -> t + k) strictly on clean cycles."""
    clean = feat_df[feat_df["is_clean_cycle"]].copy()
    rows = []
    for _, grp in clean.groupby("battery_id", sort=False):
        grp = grp.sort_values("cycle_idx").reset_index(drop=True)
        n = len(grp)
        for k in horizons:
            if n <= k:
                continue
            src = grp.iloc[: n - k].copy().reset_index(drop=True)
            dst = grp.iloc[k:].copy().reset_index(drop=True)
            src["horizon_cycles"] = int(k)
            src["target_cycle_idx"] = dst["cycle_idx"].to_numpy()
            src["target_future_soh_initial_pct"] = dst["soh_initial_pct"].to_numpy()
            src["target_future_soh_nominal_pct"] = dst["soh_nominal_pct"].to_numpy()
            src["target_future_cap_Ah"] = dst["capacity_Ah"].to_numpy()
            rows.append(src)
    return pd.concat(rows, ignore_index=True)


def build_nasa_rul_dataset(feat_df: pd.DataFrame, eol_thresh_pct: float = 80.0) -> pd.DataFrame:
    """Filter clean pre-EoL observations for RUL prediction while preserving censoring flags."""
    sub = feat_df[
        feat_df["is_clean_cycle"]
        & (feat_df["soh_initial_pct"] > eol_thresh_pct)
        & (feat_df["cycle_idx"] >= 2)
    ].copy()
    return sub.reset_index(drop=True)


def engineer_nasa_ts_features(ts_df: pd.DataFrame, horizon_steps: int = 10) -> pd.DataFrame:
    """Create strictly causal operational lag/rolling/derivative features for NASA time-series."""
    df = ts_df[ts_df["is_clean_cycle"]].sort_values(["battery_id", "cycle_idx", "Time"]).copy()
    g = df.groupby(["battery_id", "cycle_idx"], sort=False)

    df["voltage_lag1_V"] = g["Voltage_measured"].shift(1)
    df["current_lag1_A"] = g["Current_measured"].shift(1)
    df["temp_lag1_degC"] = g["Temperature_measured"].shift(1)
    df["power_lag1_W"] = g["power_discharge_W"].shift(1)
    df["power_lag2_W"] = g["power_discharge_W"].shift(2)
    df["power_lag5_W"] = g["power_discharge_W"].shift(5)

    df["power_roll5_mean_W"] = g["power_discharge_W"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["power_roll5_std_W"] = g["power_discharge_W"].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0))
    df["voltage_roll5_mean_V"] = g["Voltage_measured"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df["temp_roll5_mean_degC"] = g["Temperature_measured"].transform(lambda s: s.rolling(5, min_periods=1).mean())

    safe_dt = df["dt_s"].replace(0.0, np.nan)
    df["dV_dt_V_per_s"] = ((df["Voltage_measured"] - df["voltage_lag1_V"]) / safe_dt).fillna(0.0)
    df["dI_dt_A_per_s"] = ((df["Current_measured"] - df["current_lag1_A"]) / safe_dt).fillna(0.0)
    df["dT_dt_degC_per_s"] = ((df["Temperature_measured"] - df["temp_lag1_degC"]) / safe_dt).fillna(0.0)
    df["dP_dt_W_per_s"] = ((df["power_discharge_W"] - df["power_lag1_W"]) / safe_dt).fillna(0.0)

    # Future targets at t + horizon_steps within the SAME discharge cycle
    df["target_future_voltage_V"] = g["Voltage_measured"].shift(-horizon_steps)
    df["target_future_current_A"] = g["Current_measured"].shift(-horizon_steps)
    df["target_future_power_W"] = g["power_discharge_W"].shift(-horizon_steps)
    df["target_future_temp_degC"] = g["Temperature_measured"].shift(-horizon_steps)
    df["target_future_energy_step_Wh"] = g["cum_energy_Wh"].shift(-horizon_steps) - df["cum_energy_Wh"]
    df["target_remaining_energy_Wh"] = df["remaining_energy_Wh"]
    df["horizon_time_s"] = g["Time"].shift(-horizon_steps) - df["Time"]

    # Chronological within-battery split (earliest 70% cycles dev_train, next 15% dev_val, last 15% chrono_test)
    max_cyc = df.groupby("battery_id")["cycle_idx"].transform("max")
    frac = df["cycle_idx"] / max_cyc.clip(lower=1)
    df["chrono_split"] = np.where(frac <= 0.70, "train", np.where(frac <= 0.85, "val", "test"))

    out = df.dropna(subset=[
        "power_lag5_W",
        "target_future_voltage_V",
        "target_future_current_A",
        "target_future_power_W",
        "target_future_temp_degC",
        "target_future_energy_step_Wh",
    ]).copy()
    return out.reset_index(drop=True)


def run_nasa_feature_engineering() -> None:
    """Execute NASA-only feature engineering and persist processed feature datasets."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])

    print("[NASA Features] Engineering cycle-level prognostic features...")
    cycles = pd.read_parquet(proc_dir / "nasa_cycle_summaries.parquet")
    cycles_feat = engineer_nasa_cycle_features(cycles)
    horizons = list(config["modeling"]["forecast_horizons_cycles"])
    eol_thresh = float(config["modeling"]["eol_soh_initial_threshold_pct"])

    cycle_horizon = build_nasa_cycle_horizon_dataset(cycles_feat, horizons=horizons)
    rul_ds = build_nasa_rul_dataset(cycles_feat, eol_thresh_pct=eol_thresh)

    cycles_feat.to_parquet(proc_dir / "nasa_cycle_features.parquet", index=False)
    cycle_horizon.to_parquet(proc_dir / "nasa_cycle_horizon_dataset.parquet", index=False)
    rul_ds.to_parquet(proc_dir / "nasa_rul_dataset.parquet", index=False)

    print("[NASA Features] Engineering operational time-series forecasting features...")
    ts_df = pd.read_parquet(proc_dir / "nasa_discharge_timeseries.parquet")
    h_steps = int(config["modeling"]["nasa_ts_forecast_horizon_steps"])
    ts_feat = engineer_nasa_ts_features(ts_df, horizon_steps=h_steps)
    ts_feat.to_parquet(proc_dir / "nasa_ts_forecast_features.parquet", index=False)

    print(
        f"[NASA Features] Complete!\n"
        f"  nasa_cycle_features: {cycles_feat.shape}\n"
        f"  nasa_cycle_horizon_dataset: {cycle_horizon.shape}\n"
        f"  nasa_rul_dataset: {rul_ds.shape} (uncensored={(~rul_ds['is_censored']).sum()}, censored={rul_ds['is_censored'].sum()})\n"
        f"  nasa_ts_forecast_features: {ts_feat.shape}"
    )


if __name__ == "__main__":
    run_nasa_feature_engineering()
