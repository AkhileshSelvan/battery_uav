"""NASA Model 1: Future State of Health (SoH) Forecasting."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.features.engineering import NASA_CYCLE_HORIZON_FEATURES
from src.models.trainer import train_and_select_groupcv
from src.utils.config import load_config, resolve_path


def train_soh_model() -> dict[str, Any]:
    """Train and select Future SoH (% of validated initial capacity) model on NASA PCoE."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    df = pd.read_parquet(proc_dir / "nasa_cycle_horizon_dataset.parquet")

    df_dev = df[df["split"] == "dev"].copy()
    df_test = df[df["split"] == "test"].copy()

    return train_and_select_groupcv(
        task_name="NASA Future SoH Forecasting",
        target_col="target_future_soh_initial_pct",
        df_dev=df_dev,
        df_test=df_test,
        feature_cols=NASA_CYCLE_HORIZON_FEATURES,
        group_col="battery_id",
        artifact_stem="soh_model",
        clip_bounds=(0.0, 105.0),
        allow_mape=True,
        n_iter_search=6,
        seed=int(config["project"]["random_seed"]),
    )


if __name__ == "__main__":
    train_soh_model()
