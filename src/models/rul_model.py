"""NASA Model 3: Remaining Useful Life (RUL) Forecasting with Right-Censoring Awareness."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.features.engineering import NASA_CYCLE_BASE_FEATURES
from src.models.trainer import train_and_select_groupcv
from src.utils.config import load_config, resolve_path


def _rul_regularized_candidates(seed: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Strongly regularized candidate pools tailored for small-N (11 dev cells) RUL generalization."""
    return {
        "XGBoost": (
            XGBRegressor(random_state=seed, n_jobs=2, tree_method="hist", verbosity=0),
            {
                "model__n_estimators": [80, 120, 160],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.02, 0.04],
                "model__subsample": [0.65, 0.8],
                "model__colsample_bytree": [0.6, 0.75],
                "model__min_child_weight": [8, 12, 20],
                "model__reg_lambda": [5.0, 10.0, 20.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=seed, n_jobs=2, verbose=-1),
            {
                "model__n_estimators": [80, 120, 160],
                "model__max_depth": [3, 4, 5],
                "model__num_leaves": [5, 7, 11],
                "model__min_child_samples": [20, 35, 50],
                "model__learning_rate": [0.02, 0.04],
                "model__subsample": [0.7, 0.85],
                "model__colsample_bytree": [0.65, 0.8],
                "model__reg_lambda": [5.0, 10.0],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=seed, n_jobs=2, max_samples=0.6),
            {
                "model__n_estimators": [120, 180],
                "model__max_depth": [4, 5, 6],
                "model__min_samples_leaf": [8, 12, 18],
                "model__max_features": ["sqrt", 0.5],
            },
        ),
    }


def train_rul_model() -> dict[str, Any]:
    """Train RUL (cycles to 80% of validated initial capacity) on uncensored clean NASA cells."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    models_dir = resolve_path(config["paths"]["models_dir"])
    df = pd.read_parquet(proc_dir / "nasa_rul_dataset.parquet")

    uncens = df[(~df["is_censored"]) & df["rul_cycles"].notna() & (df["rul_cycles"] >= 0)].copy()
    censored = df[df["is_censored"]].copy()

    df_dev = uncens[uncens["split"] == "dev"].copy()
    df_test = uncens[uncens["split"] == "test"].copy()
    seed = int(config["project"]["random_seed"])

    res = train_and_select_groupcv(
        task_name="NASA RUL Prediction (Cycles to 80% Initial Cap)",
        target_col="rul_cycles",
        df_dev=df_dev,
        df_test=df_test,
        feature_cols=NASA_CYCLE_BASE_FEATURES,
        group_col="battery_id",
        artifact_stem="rul_model",
        clip_bounds=(0.0, None),
        allow_mape=False,  # RUL approaches 0 near EoL
        n_iter_search=8,
        seed=seed,
        candidate_override=_rul_regularized_candidates(seed),
    )

    # Censoring-consistency check on right-censored NASA batteries
    artifact = joblib.load(models_dir / "rul_model.joblib")
    pipe = artifact["pipeline"]
    hw = float(artifact["conformal_half_width"])
    if not censored.empty:
        cens_preds = np.maximum(pipe.predict(censored[NASA_CYCLE_BASE_FEATURES]), 0.0)
        obs_rem = censored["observed_remaining_cycles"].to_numpy(dtype=float)
        consistent_point = float(np.mean(cens_preds >= obs_rem))
        consistent_upper = float(np.mean((cens_preds + hw) >= obs_rem))
    else:
        consistent_point, consistent_upper = 1.0, 1.0

    artifact["censoring_evaluation"] = {
        "uncensored_cells_total": int(uncens["battery_id"].nunique()),
        "censored_cells_total": int(censored["battery_id"].nunique()),
        "censored_rows": int(len(censored)),
        "point_consistency_rate": round(consistent_point, 4),
        "upper_bound_consistency_rate": round(consistent_upper, 4),
    }
    joblib.dump(artifact, models_dir / "rul_model.joblib")
    res["censoring_evaluation"] = artifact["censoring_evaluation"]
    print(f"[RUL Censoring] Censored cells={censored['battery_id'].nunique()} | Upper-bound consistency={consistent_upper:.3f}")
    return res


if __name__ == "__main__":
    train_rul_model()
