"""Unit tests verifying NASA-only data artifacts, zero-leakage splits, causality, and conformal UQ."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.evaluation.metrics import calibrate_conformal_quantile, evaluate_interval_coverage
from src.evaluation.validation import verify_horizon_causality, verify_no_group_overlap
from src.utils.config import load_config, resolve_path


def test_nasa_processed_datasets_exist_and_clean() -> None:
    cfg = load_config()
    p_dir = resolve_path(cfg["paths"]["processed_dir"])
    cycles_path = p_dir / "nasa_cycle_summaries.parquet"
    ts_path = p_dir / "nasa_discharge_timeseries.parquet"
    assert cycles_path.exists()
    assert ts_path.exists()

    df_cyc = pd.read_parquet(cycles_path)
    df_ts = pd.read_parquet(ts_path)
    assert len(df_cyc) >= 2700
    assert df_cyc["battery_id"].nunique() == 34
    assert len(df_ts) >= 750_000
    # Validated EIS fit columns must not contain absurd divergent values in *_Ohm_valid
    if "last_Re_Ohm" in df_cyc.columns:
        valid_re = df_cyc["last_Re_Ohm"].dropna()
        assert (valid_re > 0.0).all() and (valid_re < 1.0).all()
    if "last_Rct_Ohm" in df_cyc.columns:
        valid_rct = df_cyc["last_Rct_Ohm"].dropna()
        assert (valid_rct > 0.0).all() and (valid_rct < 2.0).all()


def test_zero_battery_overlap_across_nasa_datasets() -> None:
    cfg = load_config()
    p_dir = resolve_path(cfg["paths"]["processed_dir"])
    meta_dir = resolve_path(cfg["paths"]["metadata_dir"])

    manifest_path = meta_dir / "splits_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    assert manifest["dataset"] == "nasa_pcoe"
    assert manifest["nasa_counts"]["total"] == 34
    assert manifest["nasa_counts"]["dev"] == 27
    assert manifest["nasa_counts"]["test"] == 7

    for fname in (
        "nasa_cycle_features.parquet",
        "nasa_cycle_horizon_dataset.parquet",
        "nasa_rul_dataset.parquet",
        "nasa_ts_forecast_features.parquet",
    ):
        df = pd.read_parquet(p_dir / fname)
        assert df["battery_id"].str.startswith("B00").all()
        res = verify_no_group_overlap(df, group_col="battery_id", split_col="split")
        assert res["valid"] is True, f"Overlap detected in {fname}: {res}"
        if fname == "nasa_cycle_features.parquet":
            assert res["dev_groups"] == 27
            assert res["test_groups"] == 7
        else:
            assert 15 <= res["dev_groups"] <= 27
            assert 5 <= res["test_groups"] <= 7


def test_horizon_causality_and_rul_censoring() -> None:
    cfg = load_config()
    p_dir = resolve_path(cfg["paths"]["processed_dir"])

    horizon_df = pd.read_parquet(p_dir / "nasa_cycle_horizon_dataset.parquet")
    res = verify_horizon_causality(horizon_df)
    assert res["valid"] is True, f"Horizon causality violation: {res}"

    rul_df = pd.read_parquet(p_dir / "nasa_rul_dataset.parquet")
    assert "is_censored" in rul_df.columns
    assert int((~rul_df["is_censored"]).sum()) > 500
    assert int(rul_df["is_censored"].sum()) > 300


def test_conformal_quantile_calibration() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.normal(loc=85.0, scale=4.0, size=500)
    y_pred = y_true + rng.normal(loc=0.0, scale=1.5, size=500)
    q = calibrate_conformal_quantile(y_true[:250], y_pred[:250], alpha=0.10)
    assert q > 0.0
    cov = evaluate_interval_coverage(y_true[250:], y_pred[250:], q)
    assert cov["empirical_coverage"] >= 0.84
