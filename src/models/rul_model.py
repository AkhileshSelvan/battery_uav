"""NASA Model 3: Remaining Useful Life (RUL) Forecasting with Right-Censoring Awareness."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.engineering import NASA_CYCLE_BASE_FEATURES
from src.models.trainer import train_and_select_groupcv
from src.utils.config import load_config, resolve_path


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
        n_iter_search=6,
        seed=int(config["project"]["random_seed"]),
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
