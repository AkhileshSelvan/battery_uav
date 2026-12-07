"""NASA Hybrid NLP Explanation Engine (Jinja2 + SHAP + Validated ML Outputs)."""

from __future__ import annotations

from typing import Any

from src.nlp.response_validator import validate_explanation
from src.nlp.templates import TEMPLATES


FEATURE_LABELS = {
    "ambient_temperature": "chamber ambient temperature",
    "cycle_idx": "cumulative discharge cycle count",
    "elapsed_days": "elapsed calendar aging time",
    "initial_cap_Ah": "initial validated discharge capacity",
    "capacity_Ah": "current discharge capacity",
    "soh_nominal_pct": "State of Health (2.0 Ah nominal)",
    "soh_initial_pct": "State of Health (initial baseline)",
    "capacity_fade_nominal_Ah": "capacity fade vs 2.0 Ah nominal",
    "capacity_fade_initial_Ah": "capacity fade vs initial baseline",
    "prev_soh_initial_pct": "prior cycle State of Health",
    "delta_soh_1cyc": "single-cycle SoH change",
    "capacity_fade_rate_per_cycle": "average capacity fade rate per cycle",
    "rolling3_soh_mean": "3-cycle smoothed SoH trend",
    "rolling3_soh_std": "3-cycle SoH volatility",
    "last_Re_mOhm": "electrolyte resistance (Re)",
    "last_Rct_mOhm": "charge-transfer resistance (Rct)",
    "imp_ambient_temp_c": "EIS test ambient temperature",
    "re_growth_pct": "electrolyte resistance growth (%)",
    "rct_growth_pct": "charge-transfer resistance growth (%)",
    "delta_re_1cyc_mOhm": "recent Re shift",
    "delta_rct_1cyc_mOhm": "recent Rct shift",
    "duration_s": "discharge cycle duration",
    "mean_power_W": "mean cycle discharge power",
    "max_power_W": "peak cycle discharge power",
    "total_energy_Wh": "total cycle discharge energy",
    "start_voltage_V": "initial discharge terminal voltage",
    "end_voltage_V": "end-of-discharge cutoff voltage",
    "voltage_drop_V": "cycle discharge voltage drop",
    "mean_discharge_current_A": "mean discharge current magnitude",
    "is_pulsed_load": "pulsed load indicator",
    "mean_temp_degC": "mean cell surface temperature",
    "max_temp_degC": "peak cell surface temperature",
    "temp_rise_degC": "intra-cycle temperature rise",
    "coulombic_efficiency_pct": "coulombic efficiency",
    "energy_efficiency_pct": "energy efficiency",
    "horizon_cycles": "forecast horizon (cycles)",
    "Time": "elapsed discharge time",
    "dt_s": "sampling interval",
    "Voltage_measured": "measured terminal voltage",
    "Current_measured": "measured terminal current",
    "Temperature_measured": "measured cell temperature",
    "power_discharge_W": "instantaneous discharge power",
    "cum_energy_Wh": "cumulative cycle energy delivered",
    "soc_cycle_pct": "within-cycle State of Charge",
    "cycle_soh_nominal_pct": "cycle State of Health (2.0 Ah nominal)",
    "cycle_soh_initial_pct": "cycle State of Health (initial baseline)",
    "voltage_lag1_V": "prior-step voltage",
    "current_lag1_A": "prior-step current",
    "temp_lag1_degC": "prior-step temperature",
    "power_lag1_W": "1-step prior discharge power",
    "power_lag2_W": "2-step prior discharge power",
    "power_lag5_W": "5-step prior discharge power",
    "power_roll5_mean_W": "5-step rolling mean power",
    "power_roll5_std_W": "5-step power volatility",
    "voltage_roll5_mean_V": "5-step rolling mean voltage",
    "temp_roll5_mean_degC": "5-step rolling mean temperature",
    "dV_dt_V_per_s": "terminal voltage rate of change",
    "dI_dt_A_per_s": "current rate of change",
    "dT_dt_degC_per_s": "self-heating rate",
    "dP_dt_W_per_s": "power rate of change",
}


def humanize_feature(feature_name: str | None) -> str | None:
    if not feature_name:
        return None
    return FEATURE_LABELS.get(feature_name, feature_name.replace("_", " "))


def generate_explanation(category: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Render deterministic Jinja2 explanation and validate every number against payload."""
    if category not in TEMPLATES:
        raise ValueError(f"Unsupported explanation category '{category}'. Valid: {list(TEMPLATES.keys())}")

    enriched = dict(payload)
    if "main_factor" in enriched and "main_factor_label" not in enriched:
        enriched["main_factor_label"] = humanize_feature(enriched.get("main_factor"))
    if "confidence_pct" not in enriched:
        enriched["confidence_pct"] = 90

    text = TEMPLATES[category].render(**enriched).strip()
    check = validate_explanation(text, enriched, allowed_constants=[90, 80, 70, 100, 2.0])
    if not check["valid"]:
        raise ValueError(f"Explanation safety check failed: {check['errors']}")

    return {
        "category": category,
        "text": text,
        "validation": check,
        "grounded_payload": enriched,
    }


def generate_battery_intelligence_brief(
    health_payload: dict[str, Any],
    rul_payload: dict[str, Any],
    anomaly_result: dict[str, Any],
    maintenance_result: dict[str, Any],
    readiness_result: dict[str, Any],
    voltage_payload: dict[str, Any] | None = None,
    current_payload: dict[str, Any] | None = None,
    power_payload: dict[str, Any] | None = None,
    energy_payload: dict[str, Any] | None = None,
    temperature_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate full structured NASA Battery Intelligence natural-language narrative."""
    sections = {
        "battery_health": generate_explanation("battery_health", health_payload),
        "rul": generate_explanation("rul", rul_payload),
        "anomaly": generate_explanation("anomaly", anomaly_result),
        "maintenance_recommendation": generate_explanation("maintenance_recommendation", maintenance_result),
        "mission_readiness": generate_explanation("mission_readiness", readiness_result),
    }
    for key, cat, pl in [
        ("voltage_forecast", "voltage_forecast", voltage_payload),
        ("current_forecast", "current_forecast", current_payload),
        ("power_consumption", "power_consumption", power_payload),
        ("energy_consumption", "energy_consumption", energy_payload),
        ("temperature_forecast", "temperature_forecast", temperature_payload),
    ]:
        if pl is not None:
            sections[key] = generate_explanation(cat, pl)

    summary_parts = [
        sections["battery_health"]["text"],
        sections["rul"]["text"],
        sections["maintenance_recommendation"]["text"],
    ]
    return {
        "title": "NASA Battery Intelligence – Plain-English Summary",
        "summary": " ".join(summary_parts),
        "sections": sections,
    }
