"""NASA Models 4-8: Operational Time-Series Forecasting (Voltage, Current, Power, Energy, Temperature).

Evaluated under BOTH:
1. Battery-wise unseen-cell generalization (GroupKFold CV on dev + untouched test batteries)
2. Chronological future-cycle validation within observed batteries (70% train / 15% val / 15% test)
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_regression_metrics
from src.features.engineering import NASA_TS_FEATURES
from src.models.trainer import train_and_select_chronological, train_and_select_groupcv
from src.utils.config import load_config, resolve_path


OPERATIONAL_TARGETS = [
    ("Voltage Forecasting (V)", "target_future_voltage_V", "voltage_model", (1.5, 4.5), True),
    ("Current Forecasting (A)", "target_future_current_A", "current_model", (-5.0, 2.0), False),
    ("Power Forecasting (W)", "target_future_power_W", "power_model", (0.0, None), False),
    ("Remaining Cycle Energy (Wh)", "target_remaining_energy_Wh", "energy_model", (0.0, None), False),
    ("Temperature Forecasting (degC)", "target_future_temp_degC", "temperature_model", (0.0, 80.0), True),
]


def train_operational_models() -> list[dict[str, Any]]:
    """Train all 5 NASA operational time-series models (unseen-cell + chronological)."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    models_dir = resolve_path(config["paths"]["models_dir"])
    seed = int(config["project"]["random_seed"])

    df = pd.read_parquet(proc_dir / "nasa_ts_forecast_features.parquet")
    # Uniform stride by 10 -> ~61k clean rows spanning all batteries and cycles
    df_s = df.iloc[::10].copy().reset_index(drop=True)

    df_dev = df_s[df_s["split"] == "dev"].copy()
    df_test = df_s[df_s["split"] == "test"].copy()

    c_train = df_s[df_s["chrono_split"] == "train"].copy()
    c_val = df_s[df_s["chrono_split"] == "val"].copy()
    c_test = df_s[df_s["chrono_split"] == "test"].copy()

    all_results: list[dict[str, Any]] = []
    for label, target_col, stem, clip_bounds, allow_mape in OPERATIONAL_TARGETS:
        res_unseen = train_and_select_groupcv(
            task_name=f"NASA {label} (Unseen Cells)",
            target_col=target_col,
            df_dev=df_dev,
            df_test=df_test,
            feature_cols=NASA_TS_FEATURES,
            group_col="battery_id",
            artifact_stem=stem,
            clip_bounds=clip_bounds,
            allow_mape=allow_mape,
            n_iter_search=4,
            seed=seed,
        )
        all_results.append(res_unseen)

        chrono_stem = f"{stem.replace('_model', '')}_chrono_model"
        res_chrono = train_and_select_chronological(
            task_name=f"NASA {label} (Chronological)",
            target_col=target_col,
            df_train=c_train,
            df_val=c_val,
            df_test=c_test,
            feature_cols=NASA_TS_FEATURES,
            group_col="battery_id",
            artifact_stem=chrono_stem,
            clip_bounds=clip_bounds,
            allow_mape=allow_mape,
            n_iter_search=4,
            seed=seed,
        )
        all_results.append(res_chrono)

        # Attach chronological metrics summary into the primary model artifact
        art = joblib.load(models_dir / f"{stem}.joblib")
        art["chronological_metrics"] = res_chrono["best_metrics"]
        joblib.dump(art, models_dir / f"{stem}.joblib")

    return all_results


def evaluate_operational_persistence_baselines() -> list[dict[str, Any]]:
    """Evaluate simple persistence baseline y(t+10 steps) = y(t) on both unseen test cells and chronological test."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    df = pd.read_parquet(proc_dir / "nasa_ts_forecast_features.parquet").iloc[::10].copy().reset_index(drop=True)

    df_dev = df[df["split"] == "dev"]
    df_test = df[df["split"] == "test"]
    c_train = df[df["chrono_split"] == "train"]
    c_val = df[df["chrono_split"] == "val"]
    c_test = df[df["chrono_split"] == "test"]

    pairs = [
        ("NASA Voltage Forecasting (V)", "target_future_voltage_V", "Voltage_measured", True),
        ("NASA Current Forecasting (A)", "target_future_current_A", "Current_measured", False),
        ("NASA Power Forecasting (W)", "target_future_power_W", "power_discharge_W", False),
        ("NASA Temperature Forecasting (degC)", "target_future_temp_degC", "Temperature_measured", True),
    ]

    def _safe_mape(yt: np.ndarray, yp: np.ndarray, allow: bool) -> float | None:
        if not allow:
            return None
        mask = np.abs(yt) > 0.1
        return round(float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0), 3) if np.any(mask) else None

    rows: list[dict[str, Any]] = []
    for base_label, target_col, cur_col, allow_mape in pairs:
        for mode_suffix, val_mode, tr_df, va_df, te_df in [
            ("(Unseen Cells)", "5-Fold Battery GroupKFold + Held-Out Test", df_dev, df_dev, df_test),
            ("(Chronological)", "Chronological (70% train / 15% val / 15% test cycles)", c_train, c_val, c_test),
        ]:
            m_tr = compute_regression_metrics(tr_df[target_col].to_numpy(dtype=float), tr_df[cur_col].to_numpy(dtype=float))
            m_va = compute_regression_metrics(va_df[target_col].to_numpy(dtype=float), va_df[cur_col].to_numpy(dtype=float))
            m_te = compute_regression_metrics(te_df[target_col].to_numpy(dtype=float), te_df[cur_col].to_numpy(dtype=float))
            rows.append({
                "task": f"{base_label} {mode_suffix}",
                "validation_mode": val_mode,
                "model_name": "Persistence Baseline y(t+10 steps)=y(t)",
                "target_variable": target_col,
                "train_mae": round(m_tr["mae"], 4),
                "val_mae": round(m_va["mae"], 4),
                "test_mae": round(m_te["mae"], 4),
                "test_rmse": round(m_te["rmse"], 4),
                "test_r2": round(m_te["r2"], 4),
                "test_mape_pct": _safe_mape(te_df[target_col].to_numpy(dtype=float), te_df[cur_col].to_numpy(dtype=float), allow_mape),
                "val_rmse": round(m_va["rmse"], 4),
                "val_r2": round(m_va["r2"], 4),
                "training_duration_s": 0.0,
                "best_params": "{}",
                "selected": False,
            })
    return rows


if __name__ == "__main__":
    train_operational_models()
