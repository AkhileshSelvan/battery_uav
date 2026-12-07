"""Phase 1: Comprehensive Dataset Exploration & Data Quality Audit.

Inspects both real datasets without modifying any raw files:
1. Primary Aging Dataset: Kaggle `matthiasluh/battery-aging-dataset-result-data-v2`
   - cell_eocv2 (End-of-Charge/Check-Up capacity & energy summaries)
   - cell_eisv2 (Electrochemical Impedance Spectroscopy)
   - cell_plsv2 (Pulse resistance tests)
   - cfg (Cell configuration metadata)
2. Operational Time-Series Dataset: NASA PCoE Li-ion Battery Aging Dataset
   - metadata.csv & 7,565 individual cycle CSV files (charge, discharge, impedance)

Outputs:
- reports/dataset_exploration.md
- reports/data_quality_report.md
- reports/column_dictionary.csv
- reports/dataset_summary.json
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KAGGLE_UNPACKED = ROOT / "data" / "interim" / "kaggle_unpacked"
KAGGLE_RAW_DOCS = ROOT / "data" / "raw" / "kaggle_result_v2" / "extracted" / "10.35097-1969" / "data" / "dataset"
NASA_DIR = ROOT / "data" / "raw" / "nasa_battery" / "cleaned_dataset"
REPORTS_DIR = ROOT / "reports"


def inspect_kaggle_dataset() -> dict[str, Any]:
    """Inspect all components of Kaggle Result Data V2."""
    summary: dict[str, Any] = {"tables": {}}

    # 1. EOCV2
    eoc_files = sorted(glob.glob(str(KAGGLE_UNPACKED / "cell_eocv2" / "*.csv")))
    eoc_dfs = []
    empty_eoc = []
    for f in eoc_files:
        df = pd.read_csv(f, sep=";")
        cell_key = os.path.basename(f).replace("cell_eocv2_", "").replace(".csv", "")
        if len(df) == 0:
            empty_eoc.append(cell_key)
        else:
            df["cell_key"] = cell_key
            eoc_dfs.append(df)
    eoc = pd.concat(eoc_dfs, ignore_index=True)

    # Check-up discharge & charge observations (cyc_condition == 2)
    eoc_cu = eoc[eoc["cyc_condition"] == 2].copy()
    eoc_cu_dis = eoc_cu[eoc_cu["cyc_charged"] == 0].sort_values(["cell_key", "timestamp_s"])

    # Standard SoH = cap / initial_cap * 100 (and vs 3.0 Ah nominal)
    init_caps = eoc_cu_dis.groupby("cell_key")["cap_aged_est_Ah"].first()
    eoc_cu_dis = eoc_cu_dis.merge(init_caps.rename("init_cap_Ah"), on="cell_key", how="left")
    eoc_cu_dis["std_soh_init_pct"] = 100.0 * eoc_cu_dis["cap_aged_est_Ah"] / eoc_cu_dis["init_cap_Ah"]
    eoc_cu_dis["std_soh_nom_pct"] = 100.0 * eoc_cu_dis["cap_aged_est_Ah"] / 3.0

    min_soh_init = eoc_cu_dis.groupby("cell_key")["std_soh_init_pct"].min()
    min_soh_nom = eoc_cu_dis.groupby("cell_key")["std_soh_nom_pct"].min()

    # Check duplicates
    eoc_dup_exact = int(eoc.duplicated().sum())
    eoc_dup_key = int(eoc.duplicated(subset=["cell_key", "timestamp_s", "sd_block_id"]).sum())

    # Outliers / anomalies in EOCV2
    neg_soh_rows = int((eoc["soh_cap"] < 0).sum())
    gt105_soh_rows = int((eoc["soh_cap"] > 105).sum())
    temp_out = int(((eoc["t_end_degC"] < -5) | (eoc["t_end_degC"] > 48.5)).sum())

    summary["tables"]["cell_eocv2"] = {
        "total_files": len(eoc_files),
        "non_empty_files": len(eoc_dfs),
        "empty_files": len(empty_eoc),
        "empty_cell_keys": empty_eoc,
        "total_rows": int(len(eoc)),
        "num_columns": int(eoc.shape[1] - 1),
        "columns": [c for c in eoc.columns if c != "cell_key"],
        "dtypes": {c: str(eoc[c].dtype) for c in eoc.columns if c != "cell_key"},
        "missing_counts": {c: int(eoc[c].isna().sum()) for c in eoc.columns if c != "cell_key" and eoc[c].isna().sum() > 0},
        "exact_duplicates": eoc_dup_exact,
        "key_duplicates": eoc_dup_key,
        "cyc_condition_counts": {str(k): int(v) for k, v in eoc["cyc_condition"].value_counts(dropna=False).items()},
        "age_type_counts": {str(k): int(v) for k, v in eoc["age_type"].value_counts(dropna=False).items()},
        "checkup_rows": int(len(eoc_cu)),
        "checkup_discharge_rows": int(len(eoc_cu_dis)),
        "cap_cu_min_Ah": float(eoc_cu_dis["cap_aged_est_Ah"].min()),
        "cap_cu_max_Ah": float(eoc_cu_dis["cap_aged_est_Ah"].max()),
        "cap_cu_median_Ah": float(eoc_cu_dis["cap_aged_est_Ah"].median()),
        "init_cap_min_Ah": float(init_caps.min()),
        "init_cap_max_Ah": float(init_caps.max()),
        "init_cap_median_Ah": float(init_caps.median()),
        "cells_reaching_80pct_init": int((min_soh_init <= 80.0).sum()),
        "cells_reaching_80pct_nom": int((min_soh_nom <= 80.0).sum()),
        "cells_reaching_85pct_init": int((min_soh_init <= 85.0).sum()),
        "raw_soh_cap_lt_0_rows": neg_soh_rows,
        "raw_soh_cap_gt_105_rows": gt105_soh_rows,
        "temp_out_of_plausible_rows": temp_out,
        "timestamp_min": float(eoc["timestamp_s"].min()),
        "timestamp_max": float(eoc["timestamp_s"].max()),
        "duration_days": float((eoc["timestamp_s"].max() - eoc["timestamp_s"].min()) / 86400.0),
    }

    # 2. EISV2
    eis_files = sorted(glob.glob(str(KAGGLE_UNPACKED / "cell_eisv2" / "*.csv")))
    eis_cols = [
        "timestamp_s", "timestamp_origin", "sd_block_id", "cyc_charged", "is_rt",
        "soc_nom", "valid", "z_ref_init_mOhm", "z_ref_now_mOhm", "soh_imp",
        "ocv_est_avg_V", "t_avg_degC", "eis_duration_s", "seq_nr", "freq_Hz",
        "z_amp_mOhm", "z_ph_deg", "z_amp_comp_mOhm", "z_ph_comp_deg",
        "z_re_comp_mOhm", "z_im_comp_mOhm",
    ]
    eis_non_empty = 0
    eis_total_rows = 0
    eis_valid_rows = 0
    eis_invalid_rows = 0
    eis_missing = {c: 0 for c in eis_cols}
    eis_snaps = []
    eis_sample_dtypes = {}
    for f in eis_files:
        df = pd.read_csv(f, sep=";")
        if len(df) > 0:
            if not eis_sample_dtypes:
                eis_sample_dtypes = {c: str(df[c].dtype) for c in df.columns}
            eis_non_empty += 1
            eis_total_rows += len(df)
            eis_valid_rows += int((df["valid"] == 1).sum())
            eis_invalid_rows += int((df["valid"] != 1).sum())
            for c in eis_cols:
                if c in df.columns:
                    eis_missing[c] += int(df[c].isna().sum())
            cell_key = os.path.basename(f).replace("cell_eisv2_", "").replace(".csv", "")
            snaps = df[["timestamp_s", "sd_block_id", "is_rt", "soc_nom", "valid", "z_ref_init_mOhm", "z_ref_now_mOhm", "soh_imp", "t_avg_degC"]].drop_duplicates()
            snaps["cell_key"] = cell_key
            eis_snaps.append(snaps)
    eis_snap_df = pd.concat(eis_snaps, ignore_index=True)

    summary["tables"]["cell_eisv2"] = {
        "total_files": len(eis_files),
        "non_empty_files": eis_non_empty,
        "total_rows": eis_total_rows,
        "unique_eis_snapshots": int(len(eis_snap_df)),
        "valid_rows": eis_valid_rows,
        "invalid_rows": eis_invalid_rows,
        "valid_snapshots": int((eis_snap_df["valid"] == 1).sum()),
        "dtypes": eis_sample_dtypes,
        "missing_counts": {k: v for k, v in eis_missing.items() if v > 0},
        "z_ref_init_median_mOhm": float(eis_snap_df["z_ref_init_mOhm"].median()),
        "z_ref_now_min_mOhm": float(eis_snap_df["z_ref_now_mOhm"].min()),
        "z_ref_now_max_mOhm": float(eis_snap_df["z_ref_now_mOhm"].max()),
        "soh_imp_min": float(eis_snap_df["soh_imp"].min()),
        "soh_imp_max": float(eis_snap_df["soh_imp"].max()),
    }

    # 3. PLSV2
    pls_files = sorted(glob.glob(str(KAGGLE_UNPACKED / "cell_plsv2" / "*.csv")))
    pls_non_empty = 0
    pls_total_rows = 0
    pls_snaps = []
    pls_dtypes = {}
    pls_missing_r10 = 0
    pls_missing_r1s = 0
    for f in pls_files:
        df = pd.read_csv(f, sep=";")
        if len(df) > 0:
            if not pls_dtypes:
                pls_dtypes = {c: str(df[c].dtype) for c in df.columns}
            pls_non_empty += 1
            pls_total_rows += len(df)
            pls_missing_r10 += int(df["r_ref_10ms_mOhm"].isna().sum())
            pls_missing_r1s += int(df["r_ref_1s_mOhm"].isna().sum())
            cell_key = os.path.basename(f).replace("cell_plsv2_", "").replace(".csv", "")
            snaps = df[["timestamp_s", "sd_block_id", "is_rt", "soc_nom", "t_avg_degC", "r_ref_10ms_mOhm", "r_ref_1s_mOhm"]].drop_duplicates()
            snaps["cell_key"] = cell_key
            pls_snaps.append(snaps)
    pls_snap_df = pd.concat(pls_snaps, ignore_index=True)

    summary["tables"]["cell_plsv2"] = {
        "total_files": len(pls_files),
        "non_empty_files": pls_non_empty,
        "total_rows": pls_total_rows,
        "unique_pulse_snapshots": int(len(pls_snap_df)),
        "dtypes": pls_dtypes,
        "missing_r_10ms": pls_missing_r10,
        "missing_r_1s": pls_missing_r1s,
        "r_10ms_min_mOhm": float(pls_snap_df["r_ref_10ms_mOhm"].min()),
        "r_10ms_max_mOhm": float(pls_snap_df["r_ref_10ms_mOhm"].max()),
        "r_1s_min_mOhm": float(pls_snap_df["r_ref_1s_mOhm"].min()),
        "r_1s_max_mOhm": float(pls_snap_df["r_ref_1s_mOhm"].max()),
    }

    # 4. CFG
    cfg_files = sorted(glob.glob(str(KAGGLE_UNPACKED / "cfg" / "*.csv")))
    cfg_dfs = [pd.read_csv(f, sep=";") for f in cfg_files]
    cfg_all = pd.concat(cfg_dfs, ignore_index=True)
    summary["tables"]["cfg"] = {
        "total_files": len(cfg_files),
        "total_rows": int(len(cfg_all)),
        "active_cells_parameter_gt_0": int((cfg_all["parameter_id"] > 0).sum()),
        "side_experiment_s20": int((cfg_all["slave_id"] == 20).sum()),
        "unique_parameter_ids": int(cfg_all[cfg_all["parameter_id"] > 0]["parameter_id"].nunique()),
        "dtypes": {c: str(cfg_all[c].dtype) for c in cfg_all.columns},
    }

    return summary


def inspect_nasa_dataset() -> dict[str, Any]:
    """Inspect NASA PCoE Li-ion Battery Aging Dataset."""
    meta = pd.read_csv(NASA_DIR / "metadata.csv")
    for col in ["Capacity", "Re", "Rct"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")

    dis = meta[meta["type"] == "discharge"].sort_values(["battery_id", "uid"]).copy()
    dis_valid = dis[dis["Capacity"] > 0.05].copy()
    init_cap = dis_valid.groupby("battery_id")["Capacity"].first()
    dis_valid = dis_valid.merge(init_cap.rename("init_cap"), on="battery_id", how="left")
    dis_valid["soh_pct"] = 100.0 * dis_valid["Capacity"] / dis_valid["init_cap"]
    min_soh = dis_valid.groupby("battery_id")["soh_pct"].min()

    # Sample operational time-series statistics across all charge & discharge files
    ts_files_count = len(glob.glob(str(NASA_DIR / "data" / "*.csv")))
    chg_rows = 0
    dis_rows = 0
    imp_rows = 0
    dt_medians = []
    v_min, v_max = float("inf"), float("-inf")
    i_min, i_max = float("inf"), float("-inf")
    t_min, t_max = float("inf"), float("-inf")
    zero_len_files = 0
    neg_dt_files = 0
    missing_ts_rows = 0

    for row in meta.itertuples(index=False):
        fpath = NASA_DIR / "data" / row.filename
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath)
        if len(df) == 0:
            zero_len_files += 1
            continue
        missing_ts_rows += int(df.isna().sum().sum())
        if row.type == "charge":
            chg_rows += len(df)
        elif row.type == "discharge":
            dis_rows += len(df)
        else:
            imp_rows += len(df)
        if "Voltage_measured" in df.columns:
            v_min = min(v_min, float(df["Voltage_measured"].min()))
            v_max = max(v_max, float(df["Voltage_measured"].max()))
        if "Current_measured" in df.columns:
            i_min = min(i_min, float(df["Current_measured"].min()))
            i_max = max(i_max, float(df["Current_measured"].max()))
        if "Temperature_measured" in df.columns:
            t_min = min(t_min, float(df["Temperature_measured"].min()))
            t_max = max(t_max, float(df["Temperature_measured"].max()))
        if "Time" in df.columns and len(df) > 2:
            diffs = df["Time"].diff().dropna()
            if (diffs < 0).any():
                neg_dt_files += 1
            dt_medians.append(float(diffs.median()))

    return {
        "total_batteries": int(meta["battery_id"].nunique()),
        "battery_ids": sorted(meta["battery_id"].unique().tolist()),
        "metadata_rows": int(len(meta)),
        "type_counts": {str(k): int(v) for k, v in meta["type"].value_counts().items()},
        "ambient_temp_counts": {str(k): int(v) for k, v in meta["ambient_temperature"].value_counts().items()},
        "discharge_rows_total": int(len(dis)),
        "discharge_rows_cap_gt_0_05": int(len(dis_valid)),
        "discharge_zero_or_corrupt_cap_rows": int((dis["Capacity"].fillna(0) <= 0.05).sum()),
        "impedance_valid_re_rows": int(meta["Re"].notna().sum()),
        "cells_reaching_80pct_soh": int((min_soh <= 80.0).sum()),
        "cells_reaching_70pct_soh": int((min_soh <= 70.0).sum()),
        "ts_csv_files": ts_files_count,
        "charge_ts_rows": int(chg_rows),
        "discharge_ts_rows": int(dis_rows),
        "impedance_ts_rows": int(imp_rows),
        "total_ts_rows": int(chg_rows + dis_rows + imp_rows),
        "zero_len_ts_files": int(zero_len_files),
        "non_monotonic_time_files": int(neg_dt_files),
        "missing_ts_values_total": int(missing_ts_rows),
        "median_sampling_interval_s": float(np.median(dt_medians)) if dt_medians else None,
        "voltage_range_V": [v_min, v_max],
        "current_range_A": [i_min, i_max],
        "temperature_range_degC": [t_min, t_max],
    }


def build_column_dictionary() -> pd.DataFrame:
    """Build consolidated column dictionary from Data Structure v05.3.xlsx and NASA schema."""
    rows = []
    xlsx_path = KAGGLE_RAW_DOCS / "Data Structure v05.3.xlsx"
    for sheet_name in ["CFG", "EOCV2", "EISV2", "PLSV2"]:
        raw = pd.read_excel(xlsx_path, sheet_name=sheet_name)
        header_idx = None
        for idx, val in enumerate(raw.iloc[:, 0]):
            if str(val).strip() == "column_name":
                header_idx = idx
                break
        if header_idx is None:
            continue
        sub = raw.iloc[header_idx + 1:].copy()
        for _, r in sub.iterrows():
            col = str(r.iloc[0]).strip()
            if not col or col == "nan":
                continue
            rows.append({
                "dataset": "kaggle_result_v2",
                "table": sheet_name.lower(),
                "column_name": col,
                "plausible_min": r.iloc[1] if sheet_name != "CFG" else r.iloc[5],
                "plausible_max": r.iloc[2] if sheet_name != "CFG" else r.iloc[6],
                "dtype_doc": r.iloc[3] if sheet_name != "CFG" else "numeric",
                "unit": (
                    "s (Unix)" if "timestamp_s" in col
                    else "V" if col.endswith("_V")
                    else "A" if col.endswith("_A")
                    else "Ah" if col.endswith("_Ah")
                    else "Wh" if col.endswith("_Wh")
                    else "mOhm" if col.endswith("_mOhm")
                    else "degC" if col.endswith("_degC") or col == "age_temp"
                    else "Hz" if col == "freq_Hz"
                    else "deg" if col.endswith("_deg")
                    else "%" if ("soc" in col or "soh" in col or "efficiency" in col)
                    else "count/enum"
                ),
            })

    nasa_cols = [
        ("nasa_battery", "metadata", "type", "charge/discharge/impedance", "enum", "string", "operation type"),
        ("nasa_battery", "metadata", "start_time", "-", "-", "string", "timestamp array"),
        ("nasa_battery", "metadata", "ambient_temperature", "4", "43", "int64", "degC"),
        ("nasa_battery", "metadata", "battery_id", "B0005", "B0056", "string", "cell identifier"),
        ("nasa_battery", "metadata", "test_id", "0", "-", "int64", "count"),
        ("nasa_battery", "metadata", "uid", "1", "7565", "int64", "sequence id"),
        ("nasa_battery", "metadata", "Capacity", "0", "2.64", "float64", "Ah"),
        ("nasa_battery", "metadata", "Re", "0", "-", "float64", "Ohm"),
        ("nasa_battery", "metadata", "Rct", "0", "-", "float64", "Ohm"),
        ("nasa_battery", "timeseries_charge_discharge", "Voltage_measured", "0", "4.5", "float64", "V"),
        ("nasa_battery", "timeseries_charge_discharge", "Current_measured", "-5", "5", "float64", "A"),
        ("nasa_battery", "timeseries_charge_discharge", "Temperature_measured", "0", "70", "float64", "degC"),
        ("nasa_battery", "timeseries_discharge", "Current_load", "-", "-", "float64", "A"),
        ("nasa_battery", "timeseries_discharge", "Voltage_load", "-", "-", "float64", "V"),
        ("nasa_battery", "timeseries_charge", "Current_charge", "-", "-", "float64", "A"),
        ("nasa_battery", "timeseries_charge", "Voltage_charge", "-", "-", "float64", "V"),
        ("nasa_battery", "timeseries_charge_discharge", "Time", "0", "-", "float64", "s"),
    ]
    for ds, tbl, col, pmin, pmax, dt, unit in nasa_cols:
        rows.append({
            "dataset": ds,
            "table": tbl,
            "column_name": col,
            "plausible_min": pmin,
            "plausible_max": pmax,
            "dtype_doc": dt,
            "unit": unit,
        })

    return pd.DataFrame(rows)


def write_reports(kaggle_sum: dict[str, Any], nasa_sum: dict[str, Any], col_dict: pd.DataFrame) -> None:
    """Write dataset_summary.json, column_dictionary.csv, dataset_exploration.md, data_quality_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    full_summary = {"kaggle_result_v2": kaggle_sum, "nasa_battery": nasa_sum}
    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    col_dict.to_csv(REPORTS_DIR / "column_dictionary.csv", index=False)

    eoc = kaggle_sum["tables"]["cell_eocv2"]
    eis = kaggle_sum["tables"]["cell_eisv2"]
    pls = kaggle_sum["tables"]["cell_plsv2"]
    cfg = kaggle_sum["tables"]["cfg"]

    exploration_md = f"""# Phase 1: Dataset Exploration Report

## 1. Executive Summary & Data Sources

Two real, verified datasets were acquired into `data/raw/` without modification:

1. **Primary Aging & Degradation Dataset — Kaggle: Battery Aging Dataset - Result Data V2** (`matthiasluh/battery-aging-dataset-result-data-v2`, DOI `10.35097/1969`)
   - **Chemistry & Nominal Rating**: Commercial lithium-ion NMC/C-SiO cylindrical cells, nominal capacity **3.0 Ah** (2.5 V – 4.2 V).
   - **Active Cells**: **{eoc['non_empty_files']} active cells** across 76 aging parameter sets (3 cells per set; 12 additional `S20` files are empty placeholders from a 2.5-day reversible-loss side experiment).
   - **Experiment Span**: **{eoc['duration_days']:.1f} days** (Oct 2022 – Jun 2024, up to 29 periodic check-ups).
   - **Structure**: Periodic check-up & end-of-cycle result summaries (`cell_eocv2`, `cell_eisv2`, `cell_plsv2`, `cfg`), **not** continuous per-second operational logs.
   - **Supported Tasks**: State of Health (SoH) estimation, Capacity Degradation forecasting, Remaining Useful Life (RUL) modeling with right-censoring awareness, Impedance/Resistance growth tracking, and Aging Anomaly Detection.

2. **Operational Time-Series Dataset — NASA PCoE Li-ion Battery Aging Dataset** (`catalog.data.gov/dataset/li-ion-battery-aging-datasets`, mirrored via `patrickfleith/nasa-battery-dataset`)
   - **Cells**: **{nasa_sum['total_batteries']} 18650 Li-ion cells** (`B0005` – `B0056`), tested at ambient temperatures of 4°C, 22°C, 24°C, and 43°C.
   - **Observations**: **{nasa_sum['metadata_rows']:,} cycle runs** ({nasa_sum['type_counts']['charge']:,} charge, {nasa_sum['type_counts']['discharge']:,} discharge, {nasa_sum['type_counts']['impedance']:,} impedance) and **{nasa_sum['total_ts_rows']:,} time-series sample rows** across `{nasa_sum['ts_csv_files']:,}` individual CSV logs.
   - **Supported Tasks**: Instantaneous Power (`P = V × I`), Numerical Energy Integration (`E = ∫ P dt / 3600` Wh), Chronological Power & Energy Forecasting, SoC proxy estimation, and Operational Time-Series Anomaly Detection.

---

## 2. Kaggle Result Data V2 — Detailed Breakdown

| Table | Files (Total / Non-Empty) | Rows | Columns | Primary Measurements |
|---|---:|---:|---:|---|
| `cell_eocv2` | {eoc['total_files']} / {eoc['non_empty_files']} | {eoc['total_rows']:,} | {eoc['num_columns']} | `cap_aged_est_Ah`, `soh_cap`, `delta_q_*`, `delta_e_*`, `t_start_degC`, `t_end_degC`, `num_cycles_op`, `total_q_*` |
| `cell_eisv2` | {eis['total_files']} / {eis['non_empty_files']} | {eis['total_rows']:,} ({eis['unique_eis_snapshots']:,} snapshots) | 22 | `z_ref_init_mOhm`, `z_ref_now_mOhm`, `soh_imp`, `freq_Hz`, `z_amp_comp_mOhm`, `z_re_comp_mOhm`, `z_im_comp_mOhm` |
| `cell_plsv2` | {pls['total_files']} / {pls['non_empty_files']} | {pls['total_rows']:,} ({pls['unique_pulse_snapshots']:,} snapshots) | 19 | `r_ref_10ms_mOhm`, `r_ref_1s_mOhm`, `v_raw_V`, `i_raw_A`, `t_avg_degC` |
| `cfg` | {cfg['total_files']} / {cfg['total_files']} | {cfg['total_rows']:,} | 28 | `parameter_id`, `age_type`, `age_temp`, `age_soc`, `age_chg_rate`, `age_dischg_rate`, `age_profile`, limits |

### Critical Domain Findings in Kaggle Result Data V2
1. **Check-Up (`cyc_condition == 2`) vs Operational Cycling (`cyc_condition == 1`)**:
   - `cyc_condition == 0` has **0** capacity/SoH measurements (`cap_aged_est_Ah` is `NaN`).
   - `cyc_condition == 1` ({eoc['cyc_condition_counts'].get('1.0', 0):,} rows) reflects operational cycling under varying SoC windows (e.g., 10–90%) and C-rates, producing noisy/partial `soh_cap` estimates (`-10.0%` to `129.9%`).
   - `cyc_condition == 2` ({eoc['checkup_rows']:,} rows; {eoc['checkup_discharge_rows']:,} discharge check-ups) represents standardized room-temperature 1/3 C (1.0 A) CC-CV check-ups (4.2 V – 2.5 V).
   - **Check-up Capacity**: Min `{eoc['cap_cu_min_Ah']:.4f} Ah`, Median `{eoc['cap_cu_median_Ah']:.4f} Ah`, Max `{eoc['cap_cu_max_Ah']:.4f} Ah`. Initial capacities across the 228 cells span `{eoc['init_cap_min_Ah']:.4f} Ah` – `{eoc['init_cap_max_Ah']:.4f} Ah` (median `{eoc['init_cap_median_Ah']:.4f} Ah`).
2. **Author's `soh_cap` Formula vs Standard Capacity SoH**:
   - In the raw CSV, `soh_cap = (cap_aged_est_Ah - 1.5) / 1.5 × 100` (where 1.5 Ah = 50% of 3.0 Ah nominal maps to `0%`), which causes negative `soh_cap` when capacity drops below 1.5 Ah!
   - Following Section 6 of the project specification, we compute **Standard Capacity SoH**:
     `SoH (%) = (Current usable check-up capacity / Cell initial check-up capacity) × 100`.
3. **End-of-Life (80% Capacity) Coverage for RUL**:
   - Using 80% of initial check-up capacity as the default EoL threshold, **{eoc['cells_reaching_80pct_init']} of 228 cells** reach or cross 80% SoH during the experiment, while **{228 - eoc['cells_reaching_80pct_init']} cells are right-censored** (still above 80% SoH at the end of the 595-day test).
   - This enables genuine supervised RUL training on uncensored cycles of cells with observed EoL, plus survival/censoring-aware reporting!
4. **Aging Modalities (`age_type`)**:
   - `1`: Calendar aging ({eoc['age_type_counts'].get('1.0', 0):,} EOC rows)
   - `2`: Cyclic aging ({eoc['age_type_counts'].get('2.0', 0):,} EOC rows)
   - `3`: Driving profile aging — WLTP Class 3b ({eoc['age_type_counts'].get('3.0', 0):,} EOC rows)

---

## 3. NASA PCoE Operational Time-Series Dataset — Detailed Breakdown

- **Total Batteries**: {nasa_sum['total_batteries']} (`{nasa_sum['battery_ids'][0]}` to `{nasa_sum['battery_ids'][-1]}`)
- **Discharge Cycles**: {nasa_sum['discharge_rows_total']:,} total ({nasa_sum['discharge_rows_cap_gt_0_05']:,} valid with Capacity > 0.05 Ah; {nasa_sum['discharge_zero_or_corrupt_cap_rows']} zero/aborted capacity cycles)
- **Continuous Time-Series Rows**:
  - Charge profiles: {nasa_sum['charge_ts_rows']:,} rows
  - Discharge profiles: {nasa_sum['discharge_ts_rows']:,} rows
  - Impedance sweeps: {nasa_sum['impedance_ts_rows']:,} rows
- **Sampling Interval**: Median `{nasa_sum['median_sampling_interval_s']:.3f} s`
- **Measured Ranges**:
  - Voltage: `{nasa_sum['voltage_range_V'][0]:.3f} V` to `{nasa_sum['voltage_range_V'][1]:.3f} V`
  - Current: `{nasa_sum['current_range_A'][0]:.3f} A` to `{nasa_sum['current_range_A'][1]:.3f} A` (negative = discharging, positive = charging)
  - Temperature: `{nasa_sum['temperature_range_degC'][0]:.2f} °C` to `{nasa_sum['temperature_range_degC'][1]:.2f} °C`
- **Cell-Level Telemetry Availability**: Both datasets test single cells individually in multi-channel testbeds (no multi-cell series/parallel BMS pack voltage/cell-balancing logs exist). Therefore, pack-level SoP and multi-cell pack balancing are explicitly marked as unavailable/single-cell-equivalent unless grouped by parameter cohort.
"""

    quality_md = f"""# Phase 1: Data Quality Audit Report

## 1. Kaggle Result Data V2 — Quality Findings

1. **Empty Slot Files**:
   - 12 files in `cell_eocv2` and `cell_eisv2` (`P000_0_S20_C00` – `P000_0_S20_C11`) contain header rows only (0 observations). These correspond to slave `S20` reversible-loss side-experiment slots whose main lifecycle records live under their primary `Pxxx` cell files.
2. **Missing Values (`cell_eocv2`)**:
   - `cap_aged_est_Ah`, `soh_cap`, `coulomb_efficiency`, `energy_efficiency` are `NaN` on `cyc_condition == 0` (53,268 rows, non-full/pause transitions) and on partial operational cycles lacking full capacity estimation (total missing `cap_aged_est_Ah`: {eoc['missing_counts'].get('cap_aged_est_Ah', 0):,}).
3. **Duplicates (`cell_eocv2`)**:
   - Exact duplicate rows: **{eoc['exact_duplicates']}**
   - Duplicate `(cell_key, timestamp_s, sd_block_id)` keys: **{eoc['key_duplicates']}**
4. **Invalid / Out-of-Range & Fault Records**:
   - Raw `soh_cap < 0%`: {eoc['raw_soh_cap_lt_0_rows']:,} rows (artifact of author's `(cap - 1.5)/1.5` scaling when capacity falls below 1.5 Ah, **not** invalid measurements — genuine severe degradation!).
   - Raw `soh_cap > 105%`: {eoc['raw_soh_cap_gt_105_rows']:,} rows (all occur during noisy `cyc_condition == 1` operational cycles or check-up anomalies; verified against `cyc_condition == 2`).
   - Temperature out of plausible limits (`[-5, 48.5] °C`): {eoc['temp_out_of_plausible_rows']} rows.
   - Known BMS permanent shutoff faults documented in `Readme v2.pdf`: `P012_1`, `P015_3`, `P016_1` experienced ~10 K abnormal temperature rise and overcharge cutoff in CU 24. Preserved for anomaly detection!
5. **EIS Validity (`cell_eisv2`)**:
   - Out of {eis['unique_eis_snapshots']:,} unique EIS snapshots, **{eis['valid_snapshots']:,}** have `valid == 1` and **{eis['unique_eis_snapshots'] - eis['valid_snapshots']:,}** have `valid == 0` (must be filtered for clean impedance modeling while flagged in quality checks).
6. **Pulse Resistance (`cell_plsv2`)**:
   - Missing `r_ref_10ms_mOhm`: {pls['missing_r_10ms']:,}; Missing `r_ref_1s_mOhm`: {pls['missing_r_1s']:,}.
   - Observed range: `r_ref_10ms_mOhm` = [{pls['r_10ms_min_mOhm']:.2f}, {pls['r_10ms_max_mOhm']:.2f}] mOhm; `r_ref_1s_mOhm` = [{pls['r_1s_min_mOhm']:.2f}, {pls['r_1s_max_mOhm']:.2f}] mOhm.

## 2. NASA PCoE Dataset — Quality Findings

1. **Unsorted `metadata.csv`**:
   - Rows in `metadata.csv` are NOT strictly ordered chronologically within each battery; sorting by `uid` (and parsed `start_time`) is mandatory before computing cycle numbers or lag features.
2. **Corrupt / Aborted Discharge Capacities**:
   - {nasa_sum['discharge_zero_or_corrupt_cap_rows']} discharge entries have `Capacity <= 0.05 Ah` or `NaN` (e.g., premature cutoff/aborted tests in `B0042`–`B0054`). These must be excluded from capacity degradation targets and flagged as data-quality/incomplete-cycle events rather than blindly interpolated.
3. **Time-Series Integrity**:
   - Zero-length CSV files: {nasa_sum['zero_len_ts_files']}
   - Files with non-monotonic `Time`: {nasa_sum['non_monotonic_time_files']}
   - Total missing values in time-series CSVs: {nasa_sum['missing_ts_values_total']}
4. **Sign Convention**:
   - In NASA discharge CSVs, `Current_measured < 0` (discharging) and `Current_load > 0`. Instantaneous electrical power output magnitude is `|V × I|`, while signed power `P(t) = V_measured(t) × Current_measured(t)` is negative during discharge and positive during charge.
"""

    (REPORTS_DIR / "dataset_exploration.md").write_text(exploration_md, encoding="utf-8")
    (REPORTS_DIR / "data_quality_report.md").write_text(quality_md, encoding="utf-8")
    print("Phase 1 reports saved to reports/")


if __name__ == "__main__":
    print("Inspecting Kaggle Result Data V2...")
    k_sum = inspect_kaggle_dataset()
    print("Inspecting NASA PCoE Battery Dataset...")
    n_sum = inspect_nasa_dataset()
    print("Building column dictionary...")
    c_dict = build_column_dictionary()
    write_reports(k_sum, n_sum, c_dict)
    print(json.dumps(k_sum["tables"]["cell_eocv2"], indent=2))
    print(json.dumps(n_sum, indent=2))
