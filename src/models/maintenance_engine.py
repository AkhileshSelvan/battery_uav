"""NASA Rule-Based & ML-Supported Predictive Maintenance Engine.

All thresholds are read from config.yaml.
Explicitly outputs: status, detected_issue, supporting_measurements, why_it_matters,
recommended_action, inspection_required.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils.config import load_config


def _resolve_effective_soh(observation: dict[str, Any]) -> tuple[float | None, bool]:
    """Fall back to rated 2.0 Ah SoH when an unconditioned initial cycle pushes initial SoH > 105%."""
    soh_init = observation.get("soh_initial_pct")
    soh_nom = observation.get("soh_nominal_pct")
    has_init = soh_init is not None and not pd.isna(soh_init)
    has_nom = soh_nom is not None and not pd.isna(soh_nom)
    if has_init and float(soh_init) > 105.0 and has_nom:
        return float(soh_nom), True
    if has_init:
        return float(soh_init), False
    if has_nom:
        return float(soh_nom), True
    return None, False


def evaluate_maintenance_status(
    observation: dict[str, Any],
    anomaly_result: dict[str, Any] | None = None,
    predicted_soh: float | None = None,
) -> dict[str, Any]:
    """Determine predictive maintenance status using validated NASA measurements and ML outputs."""
    config = load_config()
    thresh = config["maintenance_thresholds"]

    soh_init = observation.get("soh_initial_pct")
    soh_nom = observation.get("soh_nominal_pct")
    soh_val, uses_rated = _resolve_effective_soh(observation)
    re_growth = observation.get("re_growth_pct")
    fade_rate = observation.get("capacity_fade_rate_per_cycle")
    t_max = observation.get("max_temp_degC")

    if soh_val is None:
        return {
            "status": "Insufficient Data",
            "detected_issue": "Missing validated State of Health measurement",
            "supporting_measurements": [],
            "why_it_matters": "Health and maintenance state cannot be reliably assessed without validated discharge capacity.",
            "reason": "Maintenance status cannot be determined reliably because required capacity/SoH measurements are missing.",
            "action": "Verify discharge telemetry and re-run capacity calibration.",
            "inspection_required": True,
            "triggered_rules": ["MISSING_SOH"],
        }

    supporting = [f"Initial-baseline SoH: {float(soh_init):.1f}%"] if soh_init is not None and not pd.isna(soh_init) else []
    if uses_rated:
        supporting.append(f"Effective health (rated 2.0 Ah fallback): {soh_val:.1f}%")
    if soh_nom is not None and not pd.isna(soh_nom):
        supporting.append(f"Nominal 2.0 Ah SoH: {float(soh_nom):.1f}%")
    if re_growth is not None and not pd.isna(re_growth):
        supporting.append(f"Electrolyte resistance Re growth: {float(re_growth):+.1f}%")
    if t_max is not None and not pd.isna(t_max):
        supporting.append(f"Peak discharge temperature: {float(t_max):.1f} degC")
    if predicted_soh is not None:
        supporting.append(f"Forecast SoH: {predicted_soh:.1f}%")

    if observation.get("is_crashed_cohort"):
        return {
            "status": "Engineering Review Required",
            "soh_pct": round(soh_val, 2),
            "detected_issue": "Experiment control software crash & sensor/EIS divergence cohort",
            "supporting_measurements": supporting,
            "why_it_matters": "Corrupted voltage/impedance recordings prevent reliable automated health sign-off.",
            "reason": "Cell belongs to NASA B0049-B0052 crash cohort with flagged data-quality errors.",
            "action": "Quarantine historical record from active forecasting and inspect cell manually.",
            "inspection_required": True,
            "triggered_rules": ["DQ_TESTBED_SOFTWARE_CRASH"],
        }

    if anomaly_result and anomaly_result.get("overall_category") == "Confirmed Engineering Fault":
        return {
            "status": "Engineering Review Required",
            "soh_pct": round(soh_val, 2),
            "detected_issue": "Confirmed thermal, resistance, or rapid capacity-drop anomaly",
            "supporting_measurements": supporting,
            "why_it_matters": "Confirmed engineering faults accelerate degradation and indicate potential cell distress.",
            "reason": "Confirmed engineering fault detected in thermal, resistance, or rapid capacity-drop checks.",
            "action": "Remove cell from active cycling and perform detailed bench/EIS inspection.",
            "inspection_required": True,
            "triggered_rules": ["CONFIRMED_ENGINEERING_FAULT"],
        }

    if soh_val <= float(thresh["soh_critical_pct"]) or (
        re_growth is not None and not pd.isna(re_growth) and float(re_growth) >= float(thresh["re_growth_critical_pct"])
    ):
        return {
            "status": "Engineering Review Required",
            "soh_pct": round(soh_val, 2),
            "detected_issue": "Critical capacity fade or electrolyte resistance growth",
            "supporting_measurements": supporting,
            "why_it_matters": "Cell has crossed the configured critical degradation threshold, reducing energy margin and power capability.",
            "reason": f"Measured SoH ({soh_val:.1f}%) or Re growth exceeded the configured critical threshold.",
            "action": "Schedule immediate engineering review and evaluate cell retirement/replacement.",
            "inspection_required": True,
            "triggered_rules": ["CRITICAL_DEGRADATION_OR_RESISTANCE"],
        }

    if (
        soh_val <= float(thresh["soh_inspection_pct"])
        or (predicted_soh is not None and predicted_soh <= float(thresh["soh_inspection_pct"]))
        or (t_max is not None and not pd.isna(t_max) and float(t_max) >= float(thresh["temp_max_critical_degC"]))
    ):
        return {
            "status": "Inspection Recommended",
            "soh_pct": round(soh_val, 2),
            "detected_issue": "Approaching or below 80% End-of-Life inspection threshold",
            "supporting_measurements": supporting,
            "why_it_matters": "Below 80% of initial capacity, polarization and knee-point acceleration increase rapidly.",
            "reason": f"Cell health ({soh_val:.1f}%) or forecast SoH approaches/crosses the {thresh['soh_inspection_pct']}% inspection threshold.",
            "action": "Verify electrical connections, run controlled EIS sweep at 24 degC, and schedule capacity verification.",
            "inspection_required": True,
            "triggered_rules": ["INSPECTION_THRESHOLD"],
        }

    if (
        soh_val <= float(thresh["soh_monitoring_pct"])
        or (re_growth is not None and not pd.isna(re_growth) and float(re_growth) >= float(thresh["re_growth_monitoring_pct"]))
        or (fade_rate is not None and not pd.isna(fade_rate) and float(fade_rate) >= float(thresh["capacity_fade_rate_monitoring_pct_per_cycle"]))
        or (anomaly_result and anomaly_result.get("is_anomalous"))
    ):
        return {
            "status": "Monitoring Required",
            "soh_pct": round(soh_val, 2),
            "detected_issue": "Elevated fade rate, resistance trend, or statistical outlier",
            "supporting_measurements": supporting,
            "why_it_matters": "Early impedance or fade elevation precedes rapid capacity loss if operating stress continues.",
            "reason": "Capacity fade rate, Re growth, or Isolation Forest score exceeded configured monitoring threshold.",
            "action": "Continue operation with increased EIS/capacity check frequency.",
            "inspection_required": False,
            "triggered_rules": ["MONITORING_THRESHOLD"],
        }

    return {
        "status": "Normal",
        "soh_pct": round(soh_val, 2),
        "detected_issue": "None — operating within nominal envelope",
        "supporting_measurements": supporting,
        "why_it_matters": "Capacity retention, internal resistance, and thermal rise align with healthy aging trajectories.",
        "reason": f"Measured SoH ({soh_val:.1f}%) and EIS/thermal indicators are within nominal ranges.",
        "action": "Continue standard scheduled cycle logging.",
        "inspection_required": False,
        "triggered_rules": ["NOMINAL"],
    }


def evaluate_mission_readiness(
    observation: dict[str, Any],
    maintenance_result: dict[str, Any],
    required_energy_wh: float | None = None,
    available_energy_wh: float | None = None,
) -> dict[str, Any]:
    """Evaluate operational readiness based strictly on validated NASA measurements."""
    soh, _ = _resolve_effective_soh(observation)
    t_max = observation.get("max_temp_degC")
    maint_status = maintenance_result.get("status", "Insufficient Data")

    if soh is None:
        return {
            "readiness_status": "Insufficient Data",
            "summary": "Readiness cannot be determined because validated State of Health measurements are missing.",
            "conditions_requiring_attention": ["Missing validated SoH"],
        }
    if maint_status == "Engineering Review Required":
        return {
            "readiness_status": "Not Ready",
            "soh_pct": round(float(soh), 2),
            "summary": f"Cell is NOT ready for deployment (maintenance status: {maint_status}).",
            "conditions_requiring_attention": [maintenance_result.get("reason", "Engineering review required")],
        }
    if required_energy_wh is not None and available_energy_wh is not None and available_energy_wh < required_energy_wh:
        return {
            "readiness_status": "Not Ready",
            "soh_pct": round(float(soh), 2),
            "available_energy_wh": round(float(available_energy_wh), 2),
            "required_energy_wh": round(float(required_energy_wh), 2),
            "summary": f"Cycle energy ({available_energy_wh:.2f} Wh) is below required energy ({required_energy_wh:.2f} Wh).",
            "conditions_requiring_attention": ["Insufficient deliverable energy"],
        }
    if maint_status in {"Inspection Recommended", "Monitoring Required"} or (
        t_max is not None and not pd.isna(t_max) and float(t_max) >= 45.0
    ):
        return {
            "readiness_status": "Review Required",
            "soh_pct": round(float(soh), 2),
            "summary": f"Deployment requires review ({maint_status}, SoH {float(soh):.1f}%).",
            "conditions_requiring_attention": [maintenance_result.get("reason", "Monitoring threshold active")],
        }
    return {
        "readiness_status": "Ready",
        "soh_pct": round(float(soh), 2),
        "summary": f"Cell meets nominal health ({float(soh):.1f}% SoH) and diagnostic checks.",
        "conditions_requiring_attention": [],
    }
