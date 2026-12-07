"""Phase 4: Reproducible NASA-Only Data Cleaning, Alignment, and Group-Aware Splitting Pipeline.

Key safeguards:
- Exclusive single source of truth: NASA PCoE Li-ion Battery Aging Dataset.
- Preserves raw files in data/raw/ untouched.
- Chronological ordering via (battery_id, uid) and parsed MATLAB start_time timestamps.
- Plausibility filtering on EIS Re (0 < Re < 1.0 Ohm) & Rct (0 < Rct < 2.0 Ohm) to prevent
  divergent fit propagation (e.g. B0050, B0052).
- Tracks imp_ambient_temp_c (24 degC vs 43 degC) so cross-condition EIS is never conflated.
- Separates 2.0 Ah nominal datasheet SoH (soh_nominal_pct) from cell-specific initial-capacity
  SoH (soh_initial_pct), and flags conditioning dips & software-crash cells (B0049-B0052).
- Computes causal trapezoidal Charge/Discharge Energy and Coulombic/Energy Efficiency on matched pairs.
- Preserves untouched final test batteries spanning all experimental regimes.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.loader import load_nasa_cycle_timeseries, load_nasa_metadata
from src.data.validation import validate_nasa_cycles, validate_nasa_timeseries
from src.utils.config import load_config, resolve_path


CRASHED_BATTERIES = {"B0049", "B0050", "B0051", "B0052"}
DOCUMENTED_EOL_AH = {
    **{f"B00{n:02d}": 1.4 for n in [5, 6, 7, 18, 25, 26, 27, 28, 29, 30, 31, 32, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56]},
    **{f"B00{n:02d}": 1.6 for n in [33, 34, 36, 38, 39, 40]},
}


def _sustained_eol_index(values: np.ndarray, threshold: float, consecutive: int = 2) -> int | None:
    """Find first index where values <= threshold for consecutive checks (or final check)."""
    below = values <= threshold
    for i in range(len(below)):
        if below[i]:
            if i + consecutive <= len(below) and all(below[i : i + consecutive]):
                return i
            if i == len(below) - 1:
                return i
    return None


def build_nasa_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build clean NASA discharge time-series, cycle summaries, and audit records."""
    config = load_config()
    nom_cap = float(config["modeling"]["nominal_capacity_nasa_Ah"])
    eol_pct = float(config["modeling"]["eol_soh_initial_threshold_pct"])
    sustained_n = int(config["modeling"]["sustained_eol_consecutive_cycles"])

    print("[NASA Pipeline] Loading metadata & waveforms...")
    meta = load_nasa_metadata()

    ts_frames: list[pd.DataFrame] = []
    cycle_summaries: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []

    for bid, grp in meta.groupby("battery_id", sort=True):
        grp = grp.sort_values("uid", kind="stable").reset_index(drop=True)
        t0 = float(grp["timestamp_s"].iloc[0])

        # Precompute charge summaries (strictly causal: charge uid < discharge uid)
        chg_cache: dict[int, dict[str, float]] = {}
        for r in grp[grp["type"] == "charge"].itertuples(index=False):
            cdf = load_nasa_cycle_timeseries(r.filename)
            if len(cdf) < 3:
                continue
            cdf = cdf.dropna(subset=["Time", "Voltage_measured", "Current_measured", "Temperature_measured"])
            cdf = cdf.drop_duplicates(subset=["Time"]).sort_values("Time").reset_index(drop=True)
            if len(cdf) < 3:
                continue
            t_c = cdf["Time"].to_numpy(dtype=float)
            i_c = np.maximum(cdf["Current_measured"].to_numpy(dtype=float), 0.0)
            v_c = cdf["Voltage_measured"].to_numpy(dtype=float)
            q_chg_ah = float(np.trapezoid(i_c, t_c) / 3600.0)
            e_chg_wh = float(np.trapezoid(i_c * v_c, t_c) / 3600.0)
            pos_i = cdf["Current_measured"][cdf["Current_measured"] > 0.2]
            chg_cache[int(r.uid)] = {
                "uid": int(r.uid),
                "q_chg_Ah": q_chg_ah,
                "e_chg_Wh": e_chg_wh,
                "chg_duration_s": float(t_c[-1] - t_c[0]),
                "chg_end_V": float(v_c[-1]),
                "chg_end_T_degC": float(cdf["Temperature_measured"].iloc[-1]),
                "chg_mean_T_degC": float(cdf["Temperature_measured"].mean()),
                "chg_max_T_degC": float(cdf["Temperature_measured"].max()),
                "chg_mean_I_A": float(pos_i.mean()) if not pos_i.empty else 1.5,
            }

        # Filter physically plausible EIS records (0 < Re < 1.0 Ohm, 0 < Rct < 2.0 Ohm)
        imp_rows = grp[grp["type"] == "impedance"].copy()
        imp_valid_mask = (
            imp_rows["Re"].notna() & imp_rows["Rct"].notna()
            & (imp_rows["Re"] > 0.0) & (imp_rows["Re"] < 1.0)
            & (imp_rows["Rct"] > 0.0) & (imp_rows["Rct"] < 2.0)
        )
        imp_bad_count = int((~imp_valid_mask).sum())
        imp_valid = imp_rows[imp_valid_mask].sort_values("uid").reset_index(drop=True)

        dis_all = grp[grp["type"] == "discharge"].copy()
        dis_valid_mask = dis_all["Capacity"].notna() & (dis_all["Capacity"] > 0.05)
        dis_aborted = dis_all[~dis_valid_mask]
        dis_aborted_count = int(len(dis_aborted))
        early_voltage_cutoffs = 0
        partial_test_stops = 0
        for ab_row in dis_aborted.itertuples(index=False):
            try:
                ab_df = load_nasa_cycle_timeseries(ab_row.filename)
                if not ab_df.empty and float(ab_df["Voltage_measured"].min()) <= 2.8:
                    early_voltage_cutoffs += 1
                else:
                    partial_test_stops += 1
            except Exception:
                partial_test_stops += 1
        dis_valid = dis_all[dis_valid_mask].sort_values("uid").reset_index(drop=True)

        if dis_valid.empty:
            continue

        # Identify initial conditioning outlier (e.g. partial cycle 0 << next cycles)
        cap_arr = dis_valid["Capacity"].to_numpy(dtype=float)
        cond_offset = 0
        if len(cap_arr) >= 5 and cap_arr[0] < 0.85 * float(np.median(cap_arr[1:4])):
            cond_offset = 1

        # Also skip ultra-low partial discharges (< 0.5 Ah) for clean baseline when higher full cycles exist
        full_candidates = dis_valid.iloc[cond_offset:]
        full_candidates = full_candidates[full_candidates["Capacity"] >= 0.5]
        if full_candidates.empty:
            full_candidates = dis_valid

        init_cap_ah = float(full_candidates["Capacity"].iloc[0])
        is_crashed_cohort = bid in CRASHED_BATTERIES

        # Track baseline valid EIS at battery's primary EIS condition
        init_re_ohm = float(imp_valid["Re"].iloc[0]) if not imp_valid.empty else np.nan
        init_rct_ohm = float(imp_valid["Rct"].iloc[0]) if not imp_valid.empty else np.nan

        bat_cycles: list[dict[str, Any]] = []
        last_used_chg_uid = -1

        for cyc_seq, row in enumerate(dis_valid.itertuples(index=False), start=1):
            df = load_nasa_cycle_timeseries(row.filename)
            if len(df) < 5:
                continue
            df = df.dropna(subset=["Time", "Voltage_measured", "Current_measured", "Temperature_measured"])
            df = df.drop_duplicates(subset=["Time"]).sort_values("Time").reset_index(drop=True)
            if len(df) < 5:
                continue

            t_arr = df["Time"].to_numpy(dtype=float)
            v_arr = df["Voltage_measured"].to_numpy(dtype=float)
            i_raw = df["Current_measured"].to_numpy(dtype=float)
            temp_arr = df["Temperature_measured"].to_numpy(dtype=float)

            # Sign convention: Current_measured < 0 during discharge
            i_dis = np.maximum(-i_raw, 0.0)
            p_dis_arr = v_arr * i_dis
            signed_p_arr = v_arr * i_raw

            dt = np.diff(t_arr, prepend=t_arr[0])
            p_mid = 0.5 * (p_dis_arr + np.roll(p_dis_arr, 1))
            p_mid[0] = 0.0
            cum_energy_wh = np.cumsum(p_mid * dt) / 3600.0

            i_mid = 0.5 * (i_dis + np.roll(i_dis, 1))
            i_mid[0] = 0.0
            cum_charge_ah = np.cumsum(i_mid * dt) / 3600.0

            total_energy_wh = float(cum_energy_wh[-1])
            total_cap_int_ah = float(cum_charge_ah[-1])
            cap_val = float(row.Capacity)
            soc_cycle_pct = np.clip(100.0 * (1.0 - cum_charge_ah / max(cap_val, 1e-6)), 0.0, 100.0)

            # Strictly causal prior impedance lookup (uid <= discharge uid)
            prior_imp = imp_valid[imp_valid["uid"] <= row.uid]
            if not prior_imp.empty:
                imp_row = prior_imp.iloc[-1]
                last_re = float(imp_row["Re"])
                last_rct = float(imp_row["Rct"])
                imp_amb = float(imp_row["ambient_temperature"])
                re_growth = 100.0 * (last_re - init_re_ohm) / init_re_ohm if pd.notna(init_re_ohm) else np.nan
                rct_growth = 100.0 * (last_rct - init_rct_ohm) / init_rct_ohm if pd.notna(init_rct_ohm) else np.nan
            else:
                last_re, last_rct, imp_amb, re_growth, rct_growth = np.nan, np.nan, np.nan, np.nan, np.nan

            # Strictly causal immediately preceding charge lookup (between previous discharge and this discharge)
            prior_chg_uids = [u for u in chg_cache.keys() if last_used_chg_uid < u < int(row.uid)]
            if prior_chg_uids:
                cs = chg_cache[prior_chg_uids[-1]]
                last_used_chg_uid = cs["uid"]
                q_chg = cs["q_chg_Ah"]
                e_chg = cs["e_chg_Wh"]
                ce_pct = (100.0 * total_cap_int_ah / q_chg) if q_chg > 0 else np.nan
                ee_pct = (100.0 * total_energy_wh / e_chg) if e_chg > 0 else np.nan
                eff_valid = bool(
                    (q_chg >= 0.5) and (total_cap_int_ah >= 0.5)
                    and pd.notna(ce_pct) and (50.0 <= ce_pct <= 105.0)
                    and pd.notna(ee_pct) and (40.0 <= ee_pct <= 100.0)
                )
                if not eff_valid:
                    ce_pct, ee_pct = np.nan, np.nan
                chg_end_v = cs["chg_end_V"]
                chg_end_t = cs["chg_end_T_degC"]
                chg_mean_t = cs["chg_mean_T_degC"]
                chg_mean_i = cs["chg_mean_I_A"]
            else:
                q_chg, e_chg, ce_pct, ee_pct, eff_valid = np.nan, np.nan, np.nan, np.nan, False
                chg_end_v, chg_end_t, chg_mean_t, chg_mean_i = np.nan, np.nan, np.nan, np.nan

            soh_nom = 100.0 * cap_val / nom_cap
            soh_init = 100.0 * cap_val / init_cap_ah
            is_conditioning = bool(cyc_seq <= cond_offset)
            v_glitch = bool((v_arr.min() < 1.5) or (v_arr.max() > 4.4))
            is_clean_cycle = bool((not is_crashed_cohort) and (not is_conditioning) and (cap_val >= 0.5) and (soh_init <= 115.0))

            soh_init_clipped = min(soh_init, 100.0) if is_clean_cycle else soh_init

            bat_cycles.append({
                "battery_id": str(bid),
                "uid": int(row.uid),
                "cycle_idx": int(cyc_seq),
                "timestamp_s": float(row.timestamp_s),
                "elapsed_days": max(0.0, (float(row.timestamp_s) - t0) / 86400.0),
                "filename": str(row.filename),
                "ambient_temperature": float(row.ambient_temperature),
                "nominal_capacity_Ah": nom_cap,
                "initial_cap_Ah": init_cap_ah,
                "capacity_Ah": cap_val,
                "soh_nominal_pct": soh_nom,
                "soh_initial_pct": soh_init_clipped,
                "soh_initial_raw_pct": soh_init,
                "capacity_fade_nominal_Ah": nom_cap - cap_val,
                "capacity_fade_initial_Ah": init_cap_ah - cap_val,
                "last_Re_Ohm": last_re,
                "last_Rct_Ohm": last_rct,
                "last_Re_mOhm": last_re * 1000.0 if pd.notna(last_re) else np.nan,
                "last_Rct_mOhm": last_rct * 1000.0 if pd.notna(last_rct) else np.nan,
                "imp_ambient_temp_c": imp_amb,
                "re_growth_pct": re_growth,
                "rct_growth_pct": rct_growth,
                "duration_s": float(t_arr[-1] - t_arr[0]),
                "mean_power_W": float(np.mean(p_dis_arr)),
                "max_power_W": float(np.max(p_dis_arr)),
                "total_energy_Wh": total_energy_wh,
                "integrated_charge_Ah": total_cap_int_ah,
                "prior_charge_Ah": q_chg,
                "prior_charge_Wh": e_chg,
                "coulombic_efficiency_pct": ce_pct,
                "energy_efficiency_pct": ee_pct,
                "efficiency_valid": eff_valid,
                "chg_end_V": chg_end_v,
                "chg_end_T_degC": chg_end_t,
                "chg_mean_T_degC": chg_mean_t,
                "chg_mean_I_A": chg_mean_i,
                "start_voltage_V": float(v_arr[0]),
                "end_voltage_V": float(v_arr[-1]),
                "voltage_drop_V": float(v_arr[0] - v_arr[-1]),
                "min_voltage_V": float(v_arr.min()),
                "max_voltage_V": float(v_arr.max()),
                "mean_current_A": float(i_raw.mean()),
                "mean_discharge_current_A": float(i_dis.mean()),
                "std_discharge_current_A": float(i_dis.std()),
                "is_pulsed_load": bool(float(i_dis.std()) > 0.25),
                "mean_temp_degC": float(temp_arr.mean()),
                "max_temp_degC": float(temp_arr.max()),
                "min_temp_degC": float(temp_arr.min()),
                "temp_rise_degC": float(temp_arr[-1] - temp_arr[0]),
                "is_conditioning_cycle": is_conditioning,
                "has_voltage_excursion": v_glitch,
                "is_crashed_cohort": is_crashed_cohort,
                "is_clean_cycle": is_clean_cycle,
            })

            ts_frames.append(pd.DataFrame({
                "battery_id": str(bid),
                "uid": int(row.uid),
                "cycle_idx": int(cyc_seq),
                "timestamp_s": float(row.timestamp_s),
                "ambient_temperature": float(row.ambient_temperature),
                "cycle_capacity_Ah": cap_val,
                "cycle_soh_nominal_pct": soh_nom,
                "cycle_soh_initial_pct": soh_init_clipped,
                "last_Re_Ohm": last_re,
                "last_Rct_Ohm": last_rct,
                "last_Re_mOhm": last_re * 1000.0 if pd.notna(last_re) else np.nan,
                "last_Rct_mOhm": last_rct * 1000.0 if pd.notna(last_rct) else np.nan,
                "imp_ambient_temp_c": imp_amb,
                "is_clean_cycle": is_clean_cycle,
                "Time": t_arr,
                "dt_s": dt,
                "Voltage_measured": v_arr,
                "Current_measured": i_raw,
                "Temperature_measured": temp_arr,
                "power_discharge_W": p_dis_arr,
                "signed_power_W": signed_p_arr,
                "cum_energy_Wh": cum_energy_wh,
                "remaining_energy_Wh": total_energy_wh - cum_energy_wh,
                "soc_cycle_pct": soc_cycle_pct,
            }))

        bat_df = pd.DataFrame(bat_cycles)
        # Sustained EoL at 80% of validated initial capacity (strictly on clean cycles)
        clean_mask = bat_df["is_clean_cycle"].to_numpy()
        clean_sub = bat_df[clean_mask].reset_index(drop=True)
        eol_idx_clean = _sustained_eol_index(
            clean_sub["soh_initial_pct"].to_numpy(dtype=float),
            threshold=eol_pct,
            consecutive=sustained_n,
        ) if len(clean_sub) >= 10 else None

        if eol_idx_clean is not None:
            eol_cycle_num = int(clean_sub.loc[eol_idx_clean, "cycle_idx"])
            is_censored = False
        else:
            eol_cycle_num = -1
            is_censored = True

        doc_eol_ah = DOCUMENTED_EOL_AH.get(str(bid), 1.4)
        doc_eol_idx = _sustained_eol_index(
            clean_sub["capacity_Ah"].to_numpy(dtype=float),
            threshold=doc_eol_ah,
            consecutive=sustained_n,
        ) if len(clean_sub) >= 10 else None

        max_obs_cycle = int(bat_df["cycle_idx"].max())
        bat_df["is_censored"] = is_censored
        bat_df["eol_cycle_idx"] = eol_cycle_num
        bat_df["documented_eol_Ah"] = doc_eol_ah
        bat_df["documented_eol_cycle_idx"] = int(clean_sub.loc[doc_eol_idx, "cycle_idx"]) if doc_eol_idx is not None else -1
        bat_df["rul_cycles"] = np.where(
            (~bat_df["is_censored"]) & bat_df["is_clean_cycle"],
            np.maximum(0.0, float(eol_cycle_num) - bat_df["cycle_idx"]),
            np.nan,
        )
        bat_df["observed_remaining_cycles"] = np.maximum(0.0, float(max_obs_cycle) - bat_df["cycle_idx"])
        cycle_summaries.append(bat_df)

        audit_records.append({
            "battery_id": str(bid),
            "valid_discharges": int(len(bat_df)),
            "clean_cycles": int(clean_mask.sum()),
            "aborted_discharges": dis_aborted_count,
            "early_voltage_cutoffs": early_voltage_cutoffs,
            "partial_test_stops": partial_test_stops,
            "invalid_eis_fits": imp_bad_count,
            "conditioning_skipped": cond_offset,
            "initial_cap_Ah": round(init_cap_ah, 4),
            "last_cap_Ah": round(float(bat_df["capacity_Ah"].iloc[-1]), 4),
            "is_crashed_cohort": is_crashed_cohort,
            "is_censored": is_censored,
            "eol_cycle_idx": eol_cycle_num if not is_censored else None,
        })

    nasa_cycles = pd.concat(cycle_summaries, ignore_index=True)
    nasa_ts = pd.concat(ts_frames, ignore_index=True)
    audit_df = pd.DataFrame(audit_records)

    val_c = validate_nasa_cycles(nasa_cycles)
    val_ts = validate_nasa_timeseries(nasa_ts)
    print(f"[NASA Pipeline] Cycles={nasa_cycles.shape}, valid={val_c.is_valid} | TS={nasa_ts.shape}, valid={val_ts.is_valid}")
    if not val_c.is_valid:
        raise ValueError(f"NASA cycle validation failed: {val_c.errors}")
    if not val_ts.is_valid:
        raise ValueError(f"NASA timeseries validation failed: {val_ts.errors}")
    return nasa_ts, nasa_cycles, audit_df


def assign_battery_splits(
    nasa_cycles: pd.DataFrame,
    nasa_ts: pd.DataFrame,
    test_batteries: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Separate untouched final test batteries from development batteries (GroupKFold CV)."""
    all_bats = sorted(nasa_cycles["battery_id"].unique().tolist())
    test_set = sorted([b for b in test_batteries if b in all_bats])
    dev_set = sorted([b for b in all_bats if b not in set(test_set)])

    assert set(dev_set).isdisjoint(set(test_set))
    assert len(dev_set) + len(test_set) == len(all_bats)

    nasa_cycles = nasa_cycles.copy()
    nasa_ts = nasa_ts.copy()
    nasa_cycles["split"] = np.where(nasa_cycles["battery_id"].isin(test_set), "test", "dev")
    nasa_ts["split"] = np.where(nasa_ts["battery_id"].isin(test_set), "test", "dev")

    manifest = {
        "dataset": "nasa_pcoe",
        "validation_strategy": "Untouched battery-wise held-out test set + 5-fold GroupKFold CV on dev batteries",
        "nasa_batteries": {
            "dev": dev_set,
            "test": test_set,
        },
        "nasa_counts": {
            "dev": len(dev_set),
            "test": len(test_set),
            "total": len(all_bats),
        },
    }
    return nasa_cycles, nasa_ts, manifest


def fit_and_save_preprocessor(
    df_dev: pd.DataFrame,
    feature_cols: list[str],
    artifact_name: str,
) -> Pipeline:
    """Fit median imputer + standard scaler strictly on development batteries."""
    config = load_config()
    scalers_dir = resolve_path(config["paths"]["scalers_dir"])
    scalers_dir.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(df_dev[feature_cols])
    joblib.dump({"pipeline": pipe, "feature_cols": feature_cols}, scalers_dir / f"{artifact_name}.joblib")
    return pipe


def run_nasa_preprocessing() -> dict[str, Any]:
    """Execute full NASA-only preprocessing and persist processed datasets + split manifest."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    nasa_ts, nasa_cycles, audit_df = build_nasa_datasets()
    test_bats = list(config["splits"]["test_batteries"])
    nasa_cycles, nasa_ts, manifest = assign_battery_splits(nasa_cycles, nasa_ts, test_bats)

    nasa_cycles.to_parquet(proc_dir / "nasa_cycle_summaries.parquet", index=False)
    nasa_ts.to_parquet(proc_dir / "nasa_discharge_timeseries.parquet", index=False)
    audit_df.to_parquet(proc_dir / "nasa_battery_audit.parquet", index=False)

    manifest["battery_audit"] = audit_df.to_dict(orient="records")
    (meta_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    clean_dev = nasa_cycles[(nasa_cycles["split"] == "dev") & nasa_cycles["is_clean_cycle"]]
    fit_and_save_preprocessor(
        clean_dev,
        ["ambient_temperature", "cycle_idx", "capacity_Ah", "soh_nominal_pct", "last_Re_mOhm", "last_Rct_mOhm"],
        "nasa_cycle_base_scaler",
    )
    print(f"[NASA Pipeline] Saved processed datasets & splits_manifest.json: {manifest['nasa_counts']}")
    return manifest


if __name__ == "__main__":
    run_nasa_preprocessing()
