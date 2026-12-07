"""End-to-End NASA-Only Training, Validation, SHAP Explainability, and Evaluation Reporting."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.evaluation.explainability import (
    compute_global_shap_and_plots,
    generate_nasa_summary_plots,
)
from src.evaluation.validation import verify_horizon_causality, verify_no_group_overlap
from src.models.anomaly_model import train_anomaly_model
from src.models.capacity_model import train_capacity_model
from src.models.model_registry import ModelRegistry
from src.models.power_model import train_operational_models
from src.models.rul_model import train_rul_model
from src.models.soh_model import train_soh_model
from src.utils.config import load_config, resolve_path


def run_all_nasa_training_and_evaluation() -> None:
    """Train all NASA-only models, verify zero leakage, run SHAP + UQ, and write evaluation reports."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    reports_dir = resolve_path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Leakage & causality verification before training
    cycle_horizon = pd.read_parquet(proc_dir / "nasa_cycle_horizon_dataset.parquet")
    rul_ds = pd.read_parquet(proc_dir / "nasa_rul_dataset.parquet")
    ts_feat = pd.read_parquet(proc_dir / "nasa_ts_forecast_features.parquet")

    chk1 = verify_no_group_overlap(cycle_horizon, "battery_id", "split")
    chk2 = verify_horizon_causality(cycle_horizon)
    chk3 = verify_no_group_overlap(rul_ds, "battery_id", "split")
    chk4 = verify_no_group_overlap(ts_feat, "battery_id", "split")
    assert chk1["valid"] and chk2["valid"] and chk3["valid"] and chk4["valid"], (
        f"Leakage/causality violation: {chk1}, {chk2}, {chk3}, {chk4}"
    )
    print("[Verify] All NASA zero-leakage & causality checks passed.")

    # 2. Train all NASA models
    all_comparison_rows: list[dict[str, Any]] = []
    all_comparison_rows.extend(train_soh_model()["comparison_rows"])
    all_comparison_rows.extend(train_capacity_model()["comparison_rows"])
    rul_res = train_rul_model()
    all_comparison_rows.extend(rul_res["comparison_rows"])
    for r in train_operational_models():
        all_comparison_rows.extend(r["comparison_rows"])
    anom_res = train_anomaly_model()

    comp_df = pd.DataFrame(all_comparison_rows)
    comp_df.to_csv(reports_dir / "nasa_model_comparison.csv", index=False)
    print(f"[Evaluation] Saved reports/nasa_model_comparison.csv ({len(comp_df)} evaluations)")

    # 3. Global SHAP & Plots on untouched held-out NASA test batteries
    test_h = cycle_horizon[cycle_horizon["split"] == "test"]
    test_rul = rul_ds[(rul_ds["split"] == "test") & (~rul_ds["is_censored"]) & rul_ds["rul_cycles"].notna()]
    test_ts = ts_feat[ts_feat["split"] == "test"]

    shap_soh = compute_global_shap_and_plots("soh_model", test_h, "NASA SoH Forecasting", "% SoH")
    shap_cap = compute_global_shap_and_plots("capacity_model", test_h, "NASA Capacity Forecasting", "Ah")
    shap_rul = compute_global_shap_and_plots("rul_model", test_rul, "NASA RUL Prediction", "cycles")
    shap_v = compute_global_shap_and_plots("voltage_model", test_ts, "NASA Voltage Forecasting", "V")
    shap_i = compute_global_shap_and_plots("current_model", test_ts, "NASA Current Forecasting", "A")
    shap_p = compute_global_shap_and_plots("power_model", test_ts, "NASA Power Forecasting", "W")
    shap_e = compute_global_shap_and_plots("energy_model", test_ts, "NASA Remaining Cycle Energy", "Wh")
    shap_t = compute_global_shap_and_plots("temperature_model", test_ts, "NASA Temperature Forecasting", "degC")
    generate_nasa_summary_plots()

    # 4. Write reports/nasa_final_model_evaluation.md
    reg = ModelRegistry()
    status = reg.status_summary()

    def _fmt_top5(lst: list[dict[str, Any]]) -> str:
        return ", ".join(f"`{x['feature']}` ({x['mean_abs_shap']})" for x in lst[:5])

    comp_md = comp_df[
        ["task", "validation_mode", "model_name", "target_variable", "train_mae", "val_mae", "test_mae", "test_rmse", "test_r2", "selected"]
    ].to_markdown(index=False)

    uq_rows = []
    for key, label, unit in [
        ("soh", "Future SoH Forecasting", "%"),
        ("capacity", "Capacity Degradation", "Ah"),
        ("rul", "RUL Prediction (Cycles)", "cycles"),
        ("voltage", "Voltage Forecasting", "V"),
        ("current", "Current Forecasting", "A"),
        ("power", "Power Forecasting", "W"),
        ("energy", "Remaining Cycle Energy", "Wh"),
        ("temperature", "Temperature Forecasting", "degC"),
    ]:
        st = status[key]
        m = st["metrics"]
        uq_rows.append(
            f"| {label} | `{st['model_name']}` | +/- {st['conformal_half_width']:.4f} {unit} | "
            f"{m['conformal_coverage']*100:.1f}% | {m['conformal_mean_width']:.4f} {unit} |"
        )
    uq_table = "\n".join(uq_rows)

    report_md = f"""# NASA PCoE Battery Intelligence — Final Model Evaluation Report

## 1. Dataset & Validation Design (NASA-Only)

- **Exclusive Dataset**: NASA PCoE Li-ion Battery Aging Dataset (`B0005`–`B0056`, 34 cells, 2,714 valid discharge cycles, 759,023 operational samples).
- **Battery-Wise Validation Strategy**:
  - **Untouched Held-Out Test Batteries (7 cells)**: `{config['splits']['test_batteries']}` spanning 4 °C, 22 °C, 24 °C, and 43 °C ambient regimes and CC, pulsed, and multi-load profiles.
  - **5-Fold Battery-Wise `GroupKFold` CV (27 development cells)**: Used strictly inside `dev` for hyperparameter tuning (`RandomizedSearchCV`), model selection (`XGBoost` vs `LightGBM` vs `RandomForest` by out-of-fold CV MAE), and split conformal residual calibration.
  - **Chronological Within-Battery Validation**: Operational time-series models (`Voltage`, `Current`, `Power`, `Energy`, `Temperature`) are additionally evaluated on the final 15% chronological cycles of each battery.
  - **Censoring & Crash-Cohort Safeguards**: Software-crash cells (`B0049`–`B0052`) and conditioning dips are excluded from clean regression fitting; RUL supervision uses strictly uncensored run-to-failure cells (`{rul_res['censoring_evaluation']['uncensored_cells_total']}` cells), with `{rul_res['censoring_evaluation']['censored_cells_total']}` right-censored cells verified separately (`{rul_res['censoring_evaluation']['upper_bound_consistency_rate']*100:.1f}%` conformal upper-bound consistency).

## 2. Model Comparison Table (XGBoost vs. LightGBM vs. Random Forest)

{comp_md}

## 3. Prediction Uncertainty (Out-of-Fold Split Conformal Calibration, alpha = 0.10)

| Task | Selected Model | Conformal Half-Width | Empirical Test Coverage | Mean Interval Width |
|---|---|---:|---:|---:|
{uq_table}

## 4. Global SHAP Explainability Summary (Top 5 Contributions on Held-Out Test Set)

> **Scientific Note**: SHAP attributions quantify learned statistical feature contributions in the trained tree ensemble and do not prove physical causation independently.

- **Future SoH Forecasting**: {_fmt_top5(shap_soh)}
- **Capacity Degradation**: {_fmt_top5(shap_cap)}
- **Remaining Useful Life (RUL)**: {_fmt_top5(shap_rul)}
- **Voltage Forecasting**: {_fmt_top5(shap_v)}
- **Current Forecasting**: {_fmt_top5(shap_i)}
- **Power Forecasting**: {_fmt_top5(shap_p)}
- **Remaining Cycle Energy**: {_fmt_top5(shap_e)}
- **Temperature Forecasting**: {_fmt_top5(shap_t)}

## 5. Hybrid Anomaly Detection Summary

- **Model**: Isolation Forest (`200` trees, `contamination=0.05`) fitted strictly on clean development NASA cycles + deterministic NASA engineering/data-quality rules (`DQ_*`, `MON_*`, `ENG_*`).
- **Held-Out Test Statistical Anomaly Rate**: {anom_res['metrics']['test_statistical_anomaly_rate']*100:.2f}% across {anom_res['test_rows']} test cycles.
- **Held-Out Test Rule Findings**: `{json.dumps(anom_res['metrics']['test_rule_findings'])}`
"""
    (reports_dir / "nasa_final_model_evaluation.md").write_text(report_md, encoding="utf-8")
    print("[Evaluation] Saved reports/nasa_final_model_evaluation.md and all SHAP/residual plots!")


if __name__ == "__main__":
    run_all_nasa_training_and_evaluation()
