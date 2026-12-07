"""NASA Hybrid Anomaly Detection (Engineering & Data-Quality Rules + Isolation Forest).

Strictly separates:
1. Data Quality Error (aborted cycles, divergent EIS fits, software crash spikes)
2. Statistical Anomaly (Isolation Forest multivariate deviation or elevated growth watch)
3. Confirmed Engineering Fault (thermal excursion >= 55C, critical resistance surge, sudden SoH drop)
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_config, resolve_path


# Dynamic step & operating-condition features for Isolation Forest (excludes slow cumulative aging)
ANOMALY_FEATURES = [
    "delta_soh_1cyc",
    "capacity_fade_rate_per_cycle",
    "delta_re_1cyc_mOhm",
    "delta_rct_1cyc_mOhm",
    "max_temp_degC",
    "temp_rise_degC",
    "voltage_drop_V",
    "mean_power_W",
]


def _ambient_regime(temp_c: Any) -> str:
    if temp_c is None or pd.isna(temp_c):
        return "room"
    t = float(temp_c)
    if t <= 10.0:
        return "cold"
    if t >= 35.0:
        return "hot"
    return "room"


def evaluate_engineering_rules(row: dict[str, Any], cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Apply deterministic NASA engineering and data-quality validation rules to one cycle."""
    config = cfg or load_config()
    thresh = config["maintenance_thresholds"]
    findings: list[dict[str, Any]] = []

    cap = row.get("capacity_Ah")
    t_max = row.get("max_temp_degC")
    re_ohm = row.get("last_Re_Ohm")
    rct_ohm = row.get("last_Rct_Ohm")

    # 1. Data Quality Checks
    if cap is None or pd.isna(cap) or float(cap) <= 0.05 or float(cap) > 3.0:
        findings.append({
            "category": "Data Quality Error",
            "severity": "medium",
            "code": "DQ_CAPACITY_INVALID",
            "detail": f"Discharge capacity ({cap} Ah) is missing or outside valid 18650 limits (0.05, 3.0] Ah.",
        })

    if row.get("has_voltage_excursion"):
        findings.append({
            "category": "Data Quality Error",
            "severity": "medium",
            "code": "DQ_VOLTAGE_EXCURSION",
            "detail": f"Terminal voltage excursion outside [1.5, 4.4] V detected (min={row.get('min_voltage_V')}, max={row.get('max_voltage_V')} V).",
        })

    if row.get("is_crashed_cohort"):
        findings.append({
            "category": "Data Quality Error",
            "severity": "high",
            "code": "DQ_TESTBED_SOFTWARE_CRASH",
            "detail": "Cell belongs to NASA B0049-B0052 cohort where experiment control software crashed.",
        })

    if re_ohm is not None and not pd.isna(re_ohm) and (float(re_ohm) <= 0.0 or float(re_ohm) >= 1.0):
        findings.append({
            "category": "Data Quality Error",
            "severity": "medium",
            "code": "DQ_IMPEDANCE_RE_INVALID",
            "detail": f"Electrolyte resistance Re ({re_ohm} Ohm) is outside valid range (0, 1.0) Ohm.",
        })

    if rct_ohm is not None and not pd.isna(rct_ohm) and (float(rct_ohm) <= 0.0 or float(rct_ohm) >= 2.0):
        findings.append({
            "category": "Data Quality Error",
            "severity": "medium",
            "code": "DQ_IMPEDANCE_RCT_INVALID",
            "detail": f"Charge-transfer resistance Rct ({rct_ohm} Ohm) is outside valid range (0, 2.0) Ohm.",
        })

    # 2. Confirmed Engineering / Thermal / Resistance / Capacity Rules
    if t_max is not None and not pd.isna(t_max) and float(t_max) >= float(thresh["temp_max_critical_degC"]):
        findings.append({
            "category": "Confirmed Engineering Fault",
            "severity": "critical",
            "code": "ENG_OVER_TEMPERATURE",
            "measured_value": round(float(t_max), 2),
            "threshold_value": float(thresh["temp_max_critical_degC"]),
            "detail": f"Peak cell temperature reached {float(t_max):.1f} degC (>= {thresh['temp_max_critical_degC']} degC critical threshold).",
        })
    elif t_max is not None and not pd.isna(t_max) and float(t_max) >= float(thresh["temp_max_monitoring_degC"]):
        findings.append({
            "category": "Statistical Anomaly",
            "severity": "medium",
            "code": "MON_ELEVATED_TEMPERATURE",
            "measured_value": round(float(t_max), 2),
            "threshold_value": float(thresh["temp_max_monitoring_degC"]),
            "detail": f"Peak cell temperature reached {float(t_max):.1f} degC (>= {thresh['temp_max_monitoring_degC']} degC monitoring threshold).",
        })

    re_growth = row.get("re_growth_pct")
    if re_growth is not None and not pd.isna(re_growth) and float(re_growth) >= float(thresh["re_growth_critical_pct"]):
        findings.append({
            "category": "Confirmed Engineering Fault",
            "severity": "high",
            "code": "ENG_RE_RESISTANCE_SURGE",
            "measured_value": round(float(re_growth), 1),
            "threshold_value": float(thresh["re_growth_critical_pct"]),
            "detail": f"Electrolyte resistance Re grew {float(re_growth):.1f}% above baseline (>= {thresh['re_growth_critical_pct']}% threshold).",
        })
    elif re_growth is not None and not pd.isna(re_growth) and float(re_growth) >= float(thresh["re_growth_monitoring_pct"]):
        findings.append({
            "category": "Statistical Anomaly",
            "severity": "medium",
            "code": "MON_RE_RESISTANCE_GROWTH",
            "measured_value": round(float(re_growth), 1),
            "threshold_value": float(thresh["re_growth_monitoring_pct"]),
            "detail": f"Electrolyte resistance Re grew {float(re_growth):.1f}% above baseline (>= {thresh['re_growth_monitoring_pct']}% monitoring threshold).",
        })

    delta_soh = row.get("delta_soh_1cyc")
    if delta_soh is not None and not pd.isna(delta_soh) and float(delta_soh) <= -6.0 and row.get("is_clean_cycle", True):
        findings.append({
            "category": "Confirmed Engineering Fault",
            "severity": "high",
            "code": "ENG_SUDDEN_CAPACITY_DROP",
            "measured_value": round(abs(float(delta_soh)), 2),
            "threshold_value": 6.0,
            "detail": f"Sudden single-cycle SoH drop of {abs(float(delta_soh)):.2f}% detected.",
        })

    return findings


def train_anomaly_model() -> dict[str, Any]:
    """Fit Isolation Forest on clean dev NASA cycles and calibrate p05 thresholds per ambient regime (dev-only)."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    models_dir = resolve_path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")
    df_train = df[(df["split"] == "dev") & df["is_clean_cycle"] & (df["cycle_idx"] >= 2)].copy()
    df_test = df[(df["split"] == "test") & (df["cycle_idx"] >= 2)].copy()

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=int(config["project"]["random_seed"]),
            n_jobs=-1,
        )),
    ])
    pipe.fit(df_train[ANOMALY_FEATURES])

    # Calibrate 5th-percentile score thresholds per ambient thermal regime strictly on dev data
    dev_scores = pipe.decision_function(df_train[ANOMALY_FEATURES])
    df_train["_score"] = dev_scores
    df_train["_regime"] = df_train["ambient_temperature"].apply(_ambient_regime)
    global_p05 = float(np.percentile(dev_scores, 5.0))
    regime_thresholds: dict[str, float] = {"global": round(global_p05, 6)}
    for reg, grp in df_train.groupby("_regime"):
        if len(grp) >= 20:
            regime_thresholds[str(reg)] = round(float(np.percentile(grp["_score"], 5.0)), 6)
        else:
            regime_thresholds[str(reg)] = round(global_p05, 6)

    test_scores = pipe.decision_function(df_test[ANOMALY_FEATURES])
    test_regimes = df_test["ambient_temperature"].apply(_ambient_regime).tolist()
    test_flags = [
        bool(sc < regime_thresholds.get(reg, global_p05))
        for sc, reg in zip(test_scores, test_regimes)
    ]
    stat_anom_rate = float(np.mean(test_flags))

    rule_counts = {"Data Quality Error": 0, "Statistical Anomaly": 0, "Confirmed Engineering Fault": 0}
    for row in df_test.to_dict(orient="records"):
        for f in evaluate_engineering_rules(row, config):
            rule_counts[f["category"]] += 1

    payload = {
        "task_name": "NASA Hybrid Anomaly Detection",
        "dataset_source": "nasa_pcoe",
        "model_name": "IsolationForest + NASA Engineering Rules",
        "model_version": config["project"]["version"],
        "trained_at": pd.Timestamp.utcnow().isoformat(),
        "feature_cols": ANOMALY_FEATURES,
        "pipeline": pipe,
        "regime_thresholds": regime_thresholds,
        "train_groups": int(df_train["battery_id"].nunique()),
        "test_groups": int(df_test["battery_id"].nunique()),
        "test_battery_ids": sorted(df_test["battery_id"].unique().tolist()),
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "metrics": {
            "test_statistical_anomaly_rate": round(stat_anom_rate, 4),
            "test_score_p05": round(float(np.percentile(test_scores, 5)), 4),
            "regime_thresholds": regime_thresholds,
            "test_rule_findings": rule_counts,
        },
    }
    joblib.dump(payload, models_dir / "anomaly_model.joblib")
    print(f"[Anomaly] Fitted on {len(df_train)} clean dev NASA cycles | Regimes={regime_thresholds} | Test stat rate={stat_anom_rate:.3f} | Rules={rule_counts}")
    return payload


def detect_anomalies(row: dict[str, Any], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run NASA hybrid anomaly detection on a single battery cycle observation."""
    config = load_config()
    findings = evaluate_engineering_rules(row, config)

    stat_anomaly = False
    anomaly_score = None
    if artifact is not None:
        X = pd.DataFrame([{c: row.get(c, np.nan) for c in artifact["feature_cols"]}])
        anomaly_score = float(artifact["pipeline"].decision_function(X)[0])
        reg_thresh = artifact.get("regime_thresholds")
        if reg_thresh:
            reg = _ambient_regime(row.get("ambient_temperature"))
            thr = float(reg_thresh.get(reg, reg_thresh.get("global", 0.0)))
            is_outlier = anomaly_score < thr
        else:
            is_outlier = int(artifact["pipeline"].predict(X)[0]) == -1

        if is_outlier:
            stat_anomaly = True
            findings.append({
                "category": "Statistical Anomaly",
                "severity": "medium",
                "code": "ML_ISOLATION_FOREST_OUTLIER",
                "detail": f"Multivariate cycle dynamics deviate from ambient-regime NASA baseline (score={anomaly_score:.3f}).",
            })

    if any(f["category"] == "Confirmed Engineering Fault" for f in findings):
        overall_category = "Confirmed Engineering Fault"
    elif any(f["category"] == "Data Quality Error" for f in findings):
        overall_category = "Data Quality Error"
    elif stat_anomaly or findings:
        overall_category = "Statistical Anomaly"
    else:
        overall_category = "Normal"

    return {
        "overall_category": overall_category,
        "is_anomalous": len(findings) > 0,
        "statistical_anomaly_score": round(anomaly_score, 4) if anomaly_score is not None else None,
        "findings": findings,
    }
