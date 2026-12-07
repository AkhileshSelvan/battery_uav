"""Leakage-free NASA model training: Battery-wise GroupKFold CV + untouched held-out test + Split Conformal UQ."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.evaluation.metrics import (
    calibrate_conformal_quantile,
    compute_regression_metrics,
    evaluate_interval_coverage,
)
from src.utils.config import load_config, resolve_path


def _candidate_estimators(seed: int = 42) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return candidate tree regressors and randomized hyperparameter grids."""
    return {
        "XGBoost": (
            XGBRegressor(
                random_state=seed,
                n_jobs=2,
                tree_method="hist",
                verbosity=0,
            ),
            {
                "model__n_estimators": [120, 200, 300],
                "model__max_depth": [3, 4, 6],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__min_child_weight": [1, 3, 5],
            },
        ),
        "LightGBM": (
            LGBMRegressor(
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            ),
            {
                "model__n_estimators": [120, 200, 300],
                "model__max_depth": [-1, 5, 8],
                "model__num_leaves": [15, 31, 45],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(
                random_state=seed,
                n_jobs=2,
                max_samples=0.6,
            ),
            {
                "model__n_estimators": [100, 150],
                "model__max_depth": [8, 12, 16],
                "model__min_samples_leaf": [2, 4],
                "model__max_features": ["sqrt", 0.7],
            },
        ),
    }


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray, allow_mape: bool) -> float | None:
    if not allow_mape:
        return None
    mask = np.abs(y_true) > 0.1
    if not np.any(mask):
        return None
    return round(float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0), 3)


def _residual_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    res = y_true - y_pred
    return {
        "mean": round(float(np.mean(res)), 4),
        "std": round(float(np.std(res)), 4),
        "p05": round(float(np.percentile(res, 5)), 4),
        "p50": round(float(np.percentile(res, 50)), 4),
        "p95": round(float(np.percentile(res, 95)), 4),
    }


def train_and_select_groupcv(
    task_name: str,
    target_col: str,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    group_col: str,
    artifact_stem: str,
    clip_bounds: tuple[float | None, float | None] = (None, None),
    allow_mape: bool = True,
    n_iter_search: int = 5,
    seed: int = 42,
    candidate_override: dict[str, tuple[Any, dict[str, list[Any]]]] | None = None,
) -> dict[str, Any]:
    """Train XGBoost, LightGBM, and RandomForest using Battery-Wise GroupKFold CV on dev,
    select best model strictly on out-of-fold CV MAE, calibrate split conformal interval
    strictly on out-of-fold dev residuals, and evaluate once on untouched held-out test batteries.
    """
    config = load_config()
    models_dir = resolve_path(config["paths"]["models_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(config["modeling"]["conformal_alpha"])
    cv_folds = int(config["splits"].get("cv_folds", 5))

    X_dev = df_dev[feature_cols]
    y_dev = df_dev[target_col].to_numpy(dtype=float)
    g_dev = df_dev[group_col].to_numpy()

    X_test = df_test[feature_cols]
    y_test = df_test[target_col].to_numpy(dtype=float)

    n_groups = len(np.unique(g_dev))
    n_splits = min(cv_folds, max(2, n_groups))
    gkf = GroupKFold(n_splits=n_splits)

    candidates = candidate_override if candidate_override is not None else _candidate_estimators(seed=seed)
    results = []
    fitted_pipes: dict[str, Pipeline] = {}
    oof_preds_map: dict[str, np.ndarray] = {}
    test_preds_map: dict[str, np.ndarray] = {}

    for model_name, (estimator, param_dist) in candidates.items():
        t0 = time.perf_counter()
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=n_iter_search,
            cv=gkf,
            scoring="neg_mean_absolute_error",
            random_state=seed,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_dev, y_dev, groups=g_dev)
        duration_s = float(time.perf_counter() - t0)

        best_pipe = search.best_estimator_
        oof_pred = cross_val_predict(clone(best_pipe), X_dev, y_dev, groups=g_dev, cv=gkf, n_jobs=1)
        pred_dev = best_pipe.predict(X_dev)
        pred_test = best_pipe.predict(X_test)

        m_train = compute_regression_metrics(y_dev, pred_dev)
        m_val = compute_regression_metrics(y_dev, oof_pred)
        m_test = compute_regression_metrics(y_test, pred_test)

        fitted_pipes[model_name] = best_pipe
        oof_preds_map[model_name] = oof_pred
        test_preds_map[model_name] = pred_test

        results.append({
            "task": task_name,
            "validation_mode": f"{n_splits}-Fold Battery GroupKFold + Held-Out Test",
            "model_name": model_name,
            "target_variable": target_col,
            "train_mae": round(m_train["mae"], 4),
            "val_mae": round(m_val["mae"], 4),
            "test_mae": round(m_test["mae"], 4),
            "test_rmse": round(m_test["rmse"], 4),
            "test_r2": round(m_test["r2"], 4),
            "test_mape_pct": _safe_mape(y_test, pred_test, allow_mape),
            "val_rmse": round(m_val["rmse"], 4),
            "val_r2": round(m_val["r2"], 4),
            "training_duration_s": round(duration_s, 2),
            "best_params": json.dumps(search.best_params_),
            "selected": False,
        })

    best_row = min(results, key=lambda r: r["val_mae"])
    best_name = best_row["model_name"]
    for r in results:
        r["selected"] = (r["model_name"] == best_name)

    best_pipe = fitted_pipes[best_name]
    best_oof = oof_preds_map[best_name]
    best_test = test_preds_map[best_name]

    half_width = calibrate_conformal_quantile(y_dev, best_oof, alpha=alpha)
    cov_info = evaluate_interval_coverage(
        y_test,
        best_test,
        half_width=half_width,
        lower_clip=clip_bounds[0],
        upper_clip=clip_bounds[1],
    )
    res_stats = _residual_stats(y_test, best_test)

    artifact_payload = {
        "task_name": task_name,
        "dataset_source": "nasa_pcoe",
        "model_name": best_name,
        "model_version": config["project"]["version"],
        "trained_at": pd.Timestamp.utcnow().isoformat(),
        "target_col": target_col,
        "feature_cols": feature_cols,
        "pipeline": best_pipe,
        "conformal_alpha": alpha,
        "conformal_half_width": half_width,
        "clip_bounds": clip_bounds,
        "train_groups": int(df_dev[group_col].nunique()),
        "val_groups": int(df_dev[group_col].nunique()),
        "test_groups": int(df_test[group_col].nunique()),
        "test_battery_ids": sorted(df_test[group_col].unique().tolist()),
        "train_rows": int(len(df_dev)),
        "test_rows": int(len(df_test)),
        "metrics": {
            "train_mae": best_row["train_mae"],
            "val_mae": best_row["val_mae"],
            "test_mae": best_row["test_mae"],
            "test_rmse": best_row["test_rmse"],
            "test_r2": best_row["test_r2"],
            "test_mape_pct": best_row["test_mape_pct"],
            "conformal_coverage": cov_info["empirical_coverage"],
            "conformal_mean_width": cov_info["mean_interval_width"],
            "residual_stats": res_stats,
        },
    }
    model_path = models_dir / f"{artifact_stem}.joblib"
    joblib.dump(artifact_payload, model_path)

    lo = np.maximum(best_test - half_width, clip_bounds[0]) if clip_bounds[0] is not None else best_test - half_width
    hi = np.minimum(best_test + half_width, clip_bounds[1]) if clip_bounds[1] is not None else best_test + half_width
    pd.DataFrame({
        group_col: df_test[group_col].values,
        "y_true": y_test,
        "y_pred": best_test,
        "lower_bound": lo,
        "upper_bound": hi,
    }).to_parquet(meta_dir / f"{artifact_stem}_test_preds.parquet", index=False)

    print(
        f"[Train] {task_name}: Selected={best_name} | CV MAE={best_row['val_mae']:.4f} | "
        f"Test MAE={best_row['test_mae']:.4f}, RMSE={best_row['test_rmse']:.4f}, R2={best_row['test_r2']:.4f} | "
        f"90% Conformal Cov={cov_info['empirical_coverage']:.3f} (+/-{half_width:.3f})"
    )
    return {
        "comparison_rows": results,
        "selected_model": best_name,
        "artifact_path": str(model_path),
        "coverage": cov_info,
        "best_metrics": artifact_payload["metrics"],
    }


def train_and_select_chronological(
    task_name: str,
    target_col: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
    group_col: str,
    artifact_stem: str,
    clip_bounds: tuple[float | None, float | None] = (None, None),
    allow_mape: bool = True,
    n_iter_search: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Chronological train/val/test evaluation for within-battery operational time-series forecasting."""
    config = load_config()
    models_dir = resolve_path(config["paths"]["models_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(config["modeling"]["conformal_alpha"])
    X_tr, y_tr, g_tr = df_train[feature_cols], df_train[target_col].to_numpy(float), df_train[group_col].to_numpy()
    X_val, y_val = df_val[feature_cols], df_val[target_col].to_numpy(float)
    X_te, y_te = df_test[feature_cols], df_test[target_col].to_numpy(float)

    gkf = GroupKFold(n_splits=min(3, max(2, len(np.unique(g_tr)))))
    candidates = candidate_override if candidate_override is not None else _candidate_estimators(seed=seed)
    results, pipes, val_preds, test_preds = [], {}, {}, {}

    for model_name, (estimator, param_dist) in candidates.items():
        t0 = time.perf_counter()
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        search = RandomizedSearchCV(
            pipe, param_distributions=param_dist, n_iter=n_iter_search,
            cv=gkf, scoring="neg_mean_absolute_error", random_state=seed, n_jobs=1, refit=True,
        )
        search.fit(X_tr, y_tr, groups=g_tr)
        dur = float(time.perf_counter() - t0)
        best_pipe = search.best_estimator_
        p_tr, p_val, p_te = best_pipe.predict(X_tr), best_pipe.predict(X_val), best_pipe.predict(X_te)
        m_tr = compute_regression_metrics(y_tr, p_tr)
        m_val = compute_regression_metrics(y_val, p_val)
        m_te = compute_regression_metrics(y_te, p_te)
        pipes[model_name], val_preds[model_name], test_preds[model_name] = best_pipe, p_val, p_te
        results.append({
            "task": task_name,
            "validation_mode": "Chronological (70% train / 15% val / 15% test cycles)",
            "model_name": model_name,
            "target_variable": target_col,
            "train_mae": round(m_tr["mae"], 4),
            "val_mae": round(m_val["mae"], 4),
            "test_mae": round(m_te["mae"], 4),
            "test_rmse": round(m_te["rmse"], 4),
            "test_r2": round(m_te["r2"], 4),
            "test_mape_pct": _safe_mape(y_te, p_te, allow_mape),
            "val_rmse": round(m_val["rmse"], 4),
            "val_r2": round(m_val["r2"], 4),
            "training_duration_s": round(dur, 2),
            "best_params": json.dumps(search.best_params_),
            "selected": False,
        })

    best_row = min(results, key=lambda r: r["val_mae"])
    best_name = best_row["model_name"]
    for r in results:
        r["selected"] = (r["model_name"] == best_name)
    hw = calibrate_conformal_quantile(y_val, val_preds[best_name], alpha=alpha)
    cov = evaluate_interval_coverage(y_te, test_preds[best_name], hw, clip_bounds[0], clip_bounds[1])

    artifact_payload = {
        "task_name": task_name,
        "dataset_source": "nasa_pcoe",
        "model_name": best_name,
        "model_version": config["project"]["version"],
        "trained_at": pd.Timestamp.utcnow().isoformat(),
        "target_col": target_col,
        "feature_cols": feature_cols,
        "pipeline": pipes[best_name],
        "conformal_alpha": alpha,
        "conformal_half_width": hw,
        "clip_bounds": clip_bounds,
        "train_groups": int(df_train[group_col].nunique()),
        "val_groups": int(df_val[group_col].nunique()),
        "test_groups": int(df_test[group_col].nunique()),
        "test_battery_ids": sorted(df_test[group_col].unique().tolist()),
        "metrics": {
            "train_mae": best_row["train_mae"],
            "val_mae": best_row["val_mae"],
            "test_mae": best_row["test_mae"],
            "test_rmse": best_row["test_rmse"],
            "test_r2": best_row["test_r2"],
            "test_mape_pct": best_row["test_mape_pct"],
            "conformal_coverage": cov["empirical_coverage"],
            "conformal_mean_width": cov["mean_interval_width"],
            "residual_stats": _residual_stats(y_te, test_preds[best_name]),
        },
    }
    joblib.dump(artifact_payload, models_dir / f"{artifact_stem}.joblib")
    pd.DataFrame({
        group_col: df_test[group_col].values,
        "y_true": y_te,
        "y_pred": test_preds[best_name],
    }).to_parquet(meta_dir / f"{artifact_stem}_test_preds.parquet", index=False)

    print(f"[Train Chrono] {task_name}: Selected={best_name} | Test MAE={best_row['test_mae']:.4f}, R2={best_row['test_r2']:.4f}")
    return {"comparison_rows": results, "selected_model": best_name, "best_metrics": artifact_payload["metrics"]}
