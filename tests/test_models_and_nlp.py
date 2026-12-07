"""Unit tests for NASA model registry, anomaly separation, and validated NLP engine."""

from __future__ import annotations

import pandas as pd

from src.models.anomaly_model import evaluate_engineering_rules
from src.models.model_registry import MODEL_FILES, ModelRegistry
from src.nlp.explanation_engine import generate_explanation
from src.nlp.response_validator import validate_explanation
from src.utils.config import load_config, resolve_path


def test_nasa_registry_inference_and_intervals() -> None:
    reg = ModelRegistry()
    for key in MODEL_FILES:
        assert reg.is_available(key), f"Missing NASA model artifact: {key}"

    cfg = load_config()
    h_df = pd.read_parquet(resolve_path(cfg["paths"]["processed_dir"]) / "nasa_cycle_horizon_dataset.parquet")
    sample = h_df[h_df["split"] == "test"].iloc[0].to_dict()
    pred = reg.predict_with_interval("soh", sample)
    assert pred["lower_bound"] <= pred["prediction"] <= pred["upper_bound"]
    assert pred["uncertainty_calibrated"] is True


def test_anomaly_engineering_vs_data_quality_separation() -> None:
    dq_row = {
        "capacity_Ah": 1.65,
        "max_temp_degC": 34.0,
        "last_Re_Ohm": -9.6e14,
        "last_Rct_Ohm": 0.448,
        "has_voltage_excursion": False,
        "is_crashed_cohort": True,
        "re_growth_pct": 10.0,
        "rct_growth_pct": 12.0,
        "delta_soh_1cyc": -0.3,
        "capacity_fade_rate_per_cycle": 0.2,
    }
    dq_findings = evaluate_engineering_rules(dq_row)
    cats = {f["category"] for f in dq_findings}
    assert "Data Quality Error" in cats

    fault_row = {
        "capacity_Ah": 1.25,
        "max_temp_degC": 62.5,
        "last_Re_Ohm": 0.08,
        "last_Rct_Ohm": 0.12,
        "has_voltage_excursion": False,
        "is_crashed_cohort": False,
        "re_growth_pct": 45.0,
        "rct_growth_pct": 140.0,
        "delta_soh_1cyc": -6.2,
        "capacity_fade_rate_per_cycle": 1.1,
    }
    fault_findings = evaluate_engineering_rules(fault_row)
    fault_cats = {f["category"] for f in fault_findings}
    assert "Confirmed Engineering Fault" in fault_cats


def test_nlp_validator_and_templates() -> None:
    health = generate_explanation(
        "battery_health",
        {
            "current_soh": 84.2,
            "predicted_soh": 81.9,
            "lower_bound": 74.4,
            "upper_bound": 89.4,
            "prediction_horizon": 10,
            "horizon_unit": "cycles",
            "main_factor": "soh_initial_pct",
        },
    )
    assert health["validation"]["valid"] is True
    assert "84.2" in health["text"] and "81.9" in health["text"]

    rul = generate_explanation(
        "rul",
        {
            "rul_unavailable_reason": None,
            "predicted_rul_cycles": 35.0,
            "lower_bound": 0.0,
            "upper_bound": 75.0,
            "eol_threshold_pct": 80,
            "is_censored": False,
        },
    )
    assert rul["validation"]["valid"] is True

    volt = generate_explanation(
        "voltage_forecast",
        {
            "current_voltage_v": 3.550,
            "predicted_voltage_v": 3.490,
            "lower_bound": 3.410,
            "upper_bound": 3.570,
            "horizon_seconds": 30,
            "main_factor": "Voltage_measured",
        },
    )
    assert volt["validation"]["valid"] is True

    bad_check = validate_explanation(
        "Invented SoH is 53.7% with fake 123 cycles.",
        {"current_soh": 84.2, "predicted_soh": 81.9},
        allowed_constants=[90, 80, 70, 100, 2.0],
    )
    assert bad_check["valid"] is False
    assert "53.7" in str(bad_check["errors"]) and "123" in str(bad_check["errors"])


def test_maintenance_unconditioned_initial_soh_fallback() -> None:
    from src.models.maintenance_engine import evaluate_maintenance_status, evaluate_mission_readiness

    b0033_like = {
        "soh_initial_pct": 190.74,
        "soh_nominal_pct": 65.76,
        "re_growth_pct": 5.0,
        "capacity_fade_rate_per_cycle": 0.0,
        "max_temp_degC": 32.0,
        "is_crashed_cohort": False,
    }
    maint = evaluate_maintenance_status(b0033_like)
    assert maint["status"] == "Engineering Review Required"
    readiness = evaluate_mission_readiness(b0033_like, maint)
    assert readiness["readiness_status"] == "Not Ready"
