"""Backend service layer connecting FastAPI endpoints to NASA-only ML models, SHAP, NLP, and DB."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from backend.db.models import (
    AnomalyRecord,
    BatteryInfo,
    MaintenanceRecord,
    ModelVersionRecord,
    PredictionHistory,
)
from src.evaluation.explainability import explain_single_prediction
from src.models.anomaly_model import detect_anomalies
from src.models.maintenance_engine import evaluate_maintenance_status, evaluate_mission_readiness
from src.models.model_registry import ModelRegistry
from src.nlp.explanation_engine import generate_battery_intelligence_brief, generate_explanation
from src.utils.config import load_config, resolve_path


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if np.isnan(f) or np.isinf(f) else round(f, digits)


class NasaBatteryService:
    """Singleton NASA PCoE data, inference, SHAP, and NLP intelligence service."""

    def __init__(self) -> None:
        self.config = load_config()
        self.proc_dir = resolve_path(self.config["paths"]["processed_dir"])
        self.reports_dir = resolve_path(self.config["paths"]["reports_dir"])
        self.registry = ModelRegistry()
        self._cycles: pd.DataFrame | None = None
        self._ts_feat: pd.DataFrame | None = None
        self._audit: pd.DataFrame | None = None
        self._hi_df: pd.DataFrame | None = None
        self._pack_twin: Any = None

    @property
    def pack_twin(self):
        if self._pack_twin is None:
            from src.models.pack_twin import PackDigitalTwin

            self._pack_twin = PackDigitalTwin()
        return self._pack_twin

    @property
    def hi_df(self) -> pd.DataFrame:
        if self._hi_df is None:
            p = self.proc_dir / "nasa_hybrid_hi_dataset.parquet"
            self._hi_df = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        return self._hi_df

    @property
    def cycles(self) -> pd.DataFrame:
        if self._cycles is None:
            self._cycles = pd.read_parquet(self.proc_dir / "nasa_cycle_features.parquet")
        return self._cycles

    @property
    def ts_feat(self) -> pd.DataFrame:
        if self._ts_feat is None:
            self._ts_feat = pd.read_parquet(self.proc_dir / "nasa_ts_forecast_features.parquet")
        return self._ts_feat

    @property
    def audit(self) -> pd.DataFrame:
        if self._audit is None:
            p = self.proc_dir / "nasa_battery_audit.parquet"
            self._audit = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        return self._audit

    def seed_database(self, db: Session) -> None:
        if db.query(BatteryInfo).count() == 0:
            latest = self.cycles.sort_values(["battery_id", "cycle_idx"]).groupby("battery_id").tail(1)
            for row in latest.itertuples(index=False):
                db.add(BatteryInfo(
                    battery_id=str(row.battery_id),
                    dataset_source="nasa_pcoe",
                    split=str(row.split),
                    chemistry="Li-ion 18650 (2.0 Ah nominal)",
                    nominal_capacity_ah=2.0,
                    initial_capacity_ah=float(row.initial_cap_Ah),
                    latest_soh_nominal_pct=float(row.soh_nominal_pct),
                    latest_soh_initial_pct=float(row.soh_initial_pct),
                    is_censored=bool(row.is_censored),
                    is_crashed_cohort=bool(row.is_crashed_cohort),
                    ambient_temp_c=float(row.ambient_temperature),
                ))
            db.commit()

        if db.query(ModelVersionRecord).count() == 0:
            status = self.registry.status_summary()
            for key, info in status.items():
                if info.get("available"):
                    m = info.get("metrics", {})
                    db.add(ModelVersionRecord(
                        model_key=key,
                        model_name=str(info.get("model_name")),
                        model_version=str(info.get("model_version")),
                        trained_at=str(info.get("trained_at")),
                        test_mae=m.get("test_mae"),
                        test_rmse=m.get("test_rmse"),
                        test_r2=m.get("test_r2"),
                        conformal_coverage=m.get("conformal_coverage"),
                    ))
            db.commit()

    def _get_battery_cycles(self, battery_id: str) -> pd.DataFrame:
        sub = self.cycles[self.cycles["battery_id"] == battery_id].sort_values("cycle_idx")
        if sub.empty:
            raise KeyError(f"NASA battery '{battery_id}' not found.")
        return sub

    def list_batteries(self) -> list[dict[str, Any]]:
        latest = self.cycles.sort_values(["battery_id", "cycle_idx"]).groupby("battery_id").tail(1)
        audit_map = {r["battery_id"]: r for r in self.audit.to_dict(orient="records")} if not self.audit.empty else {}
        out = []
        for r in latest.itertuples(index=False):
            aud = audit_map.get(r.battery_id, {})
            out.append({
                "battery_id": r.battery_id,
                "dataset_source": "nasa_pcoe",
                "split": str(r.split),
                "ambient_temperature": float(r.ambient_temperature),
                "initial_cap_Ah": _clean_float(r.initial_cap_Ah, 4),
                "latest_cap_Ah": _clean_float(r.capacity_Ah, 4),
                "latest_soh_nominal_pct": _clean_float(r.soh_nominal_pct, 2),
                "latest_soh_initial_pct": _clean_float(r.soh_initial_pct, 2),
                "valid_cycles": int(r.cycle_idx),
                "clean_cycles": int(aud.get("clean_cycles", r.cycle_idx)),
                "aborted_cycles": int(aud.get("aborted_discharges", 0)),
                "early_voltage_cutoffs": int(aud.get("early_voltage_cutoffs", 0)),
                "partial_test_stops": int(aud.get("partial_test_stops", 0)),
                "invalid_eis_fits": int(aud.get("invalid_eis_fits", 0)),
                "is_censored": bool(r.is_censored),
                "is_crashed_cohort": bool(r.is_crashed_cohort),
                "eol_cycle_idx": int(r.eol_cycle_idx) if int(r.eol_cycle_idx) > 0 else None,
                "latest_re_mOhm": _clean_float(r.last_Re_mOhm, 2),
                "latest_rct_mOhm": _clean_float(r.last_Rct_mOhm, 2),
                "imp_ambient_temp_c": _clean_float(r.imp_ambient_temp_c, 1),
                "latest_ce_pct": _clean_float(r.coulombic_efficiency_pct, 2),
                "latest_ee_pct": _clean_float(r.energy_efficiency_pct, 2),
            })
        return out

    def get_battery_overview(self, battery_id: str, cycle_idx: int | None = None, step_index: int | None = None) -> dict[str, Any]:
        cycs = self._get_battery_cycles(battery_id)
        if cycle_idx is not None:
            match = cycs[cycs["cycle_idx"] == cycle_idx]
            if match.empty:
                raise KeyError(f"Cycle {cycle_idx} not found for {battery_id}.")
            row = match.iloc[0]
        else:
            row = cycs.iloc[-1]

        sel_cyc = int(row["cycle_idx"])
        ts_cyc = self.ts_feat[
            (self.ts_feat["battery_id"] == battery_id) & (self.ts_feat["cycle_idx"] == sel_cyc)
        ].sort_values("Time").reset_index(drop=True)
        if ts_cyc.empty and not self.ts_feat[self.ts_feat["battery_id"] == battery_id].empty:
            ts_all = self.ts_feat[self.ts_feat["battery_id"] == battery_id]
            sel_ts_cyc = int(ts_all["cycle_idx"].max())
            ts_cyc = ts_all[ts_all["cycle_idx"] == sel_ts_cyc].sort_values("Time").reset_index(drop=True)

        ts_sample = None
        if not ts_cyc.empty:
            idx = step_index if step_index is not None else len(ts_cyc) // 2
            idx = max(0, min(idx, len(ts_cyc) - 1))
            ts_sample = ts_cyc.iloc[idx]

        aud = self.audit[self.audit["battery_id"] == battery_id].iloc[0].to_dict() if not self.audit.empty else {}
        eff_valid = bool(row["efficiency_valid"])
        eff_note = None if eff_valid else "No matched full charge->discharge pair within valid Coulombic/Energy efficiency bounds for this cycle."

        return {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "split": str(row["split"]),
            "chemistry": "Li-ion 18650 (2.0 Ah rated)",
            "selected_cycle_idx": sel_cyc,
            "direct_measurements": {
                "capacity_Ah": _clean_float(row["capacity_Ah"], 4),
                "initial_validated_cap_Ah": _clean_float(row["initial_cap_Ah"], 4),
                "nominal_rated_cap_Ah": 2.0,
                "voltage_V": _clean_float(ts_sample["Voltage_measured"], 4) if ts_sample is not None else _clean_float(row["start_voltage_V"], 4),
                "current_A": _clean_float(ts_sample["Current_measured"], 4) if ts_sample is not None else _clean_float(row["mean_current_A"], 4),
                "temperature_degC": _clean_float(ts_sample["Temperature_measured"], 2) if ts_sample is not None else _clean_float(row["mean_temp_degC"], 2),
                "max_cycle_temp_degC": _clean_float(row["max_temp_degC"], 2),
                "ambient_temperature_degC": _clean_float(row["ambient_temperature"], 1),
                "re_mOhm": _clean_float(row["last_Re_mOhm"], 2),
                "rct_mOhm": _clean_float(row["last_Rct_mOhm"], 2),
                "imp_ambient_temp_c": _clean_float(row["imp_ambient_temp_c"], 1),
                "cycle_idx": sel_cyc,
                "total_valid_cycles": int(cycs["cycle_idx"].max()),
                "elapsed_days": _clean_float(row["elapsed_days"], 2),
            },
            "calculated_kpis": {
                "soc_cycle_pct": _clean_float(ts_sample["soc_cycle_pct"], 1) if ts_sample is not None else None,
                "soc_note": "Within-cycle Coulomb-counted SoC relative to cycle discharge capacity." if ts_sample is not None else "Continuous waveform unavailable for this cycle.",
                "soh_initial_pct": _clean_float(row["soh_initial_pct"], 2),
                "soh_nominal_pct": _clean_float(row["soh_nominal_pct"], 2),
                "capacity_retention_pct": _clean_float(row["soh_initial_pct"], 2),
                "capacity_fade_initial_Ah": _clean_float(row["capacity_fade_initial_Ah"], 4),
                "capacity_fade_rate_pct_per_cycle": _clean_float(row["capacity_fade_rate_per_cycle"], 4),
                "actual_power_W": _clean_float(ts_sample["power_discharge_W"], 3) if ts_sample is not None else _clean_float(row["mean_power_W"], 3),
                "mean_cycle_power_W": _clean_float(row["mean_power_W"], 3),
                "total_discharge_energy_Wh": _clean_float(row["total_energy_Wh"], 3),
                "prior_charge_energy_Wh": _clean_float(row["prior_charge_Wh"], 3),
                "coulombic_efficiency_pct": _clean_float(row["coulombic_efficiency_pct"], 2) if eff_valid else None,
                "energy_efficiency_pct": _clean_float(row["energy_efficiency_pct"], 2) if eff_valid else None,
                "efficiency_note": eff_note,
                "re_growth_pct": _clean_float(row["re_growth_pct"], 2),
                "rct_growth_pct": _clean_float(row["rct_growth_pct"], 2),
            },
            "quality_and_censoring": {
                "is_clean_cycle": bool(row["is_clean_cycle"]),
                "is_crashed_cohort": bool(row["is_crashed_cohort"]),
                "is_censored": bool(row["is_censored"]),
                "eol_cycle_idx": int(row["eol_cycle_idx"]) if int(row["eol_cycle_idx"]) > 0 else None,
                "documented_eol_Ah": _clean_float(row["documented_eol_Ah"], 2),
                "documented_eol_cycle_idx": int(row["documented_eol_cycle_idx"]) if int(row["documented_eol_cycle_idx"]) > 0 else None,
                "aborted_discharges": int(aud.get("aborted_discharges", 0)),
                "early_voltage_cutoffs": int(aud.get("early_voltage_cutoffs", 0)),
                "partial_test_stops": int(aud.get("partial_test_stops", 0)),
                "invalid_eis_fits": int(aud.get("invalid_eis_fits", 0)),
                "imp_condition_warning": (
                    f"EIS measured at {row['imp_ambient_temp_c']:.0f} degC (different from standard 24 degC cohort)"
                    if pd.notna(row["imp_ambient_temp_c"]) and float(row["imp_ambient_temp_c"]) != 24.0
                    else None
                ),
            },
        }

    def get_battery_history(self, battery_id: str, cycle_idx: int | None = None) -> dict[str, Any]:
        cycs = self._get_battery_cycles(battery_id)
        ts_all = self.ts_feat[self.ts_feat["battery_id"] == battery_id]
        avail_cycles = sorted(int(c) for c in ts_all["cycle_idx"].unique()) if not ts_all.empty else []

        target_cyc = cycle_idx if (cycle_idx is not None and cycle_idx in avail_cycles) else (avail_cycles[-1] if avail_cycles else None)
        ts_sub = ts_all[ts_all["cycle_idx"] == target_cyc].sort_values("Time") if target_cyc is not None else pd.DataFrame()

        return {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "available_ts_cycles": avail_cycles,
            "selected_ts_cycle": target_cyc,
            "cycle_history": [
                {
                    "cycle_idx": int(r.cycle_idx),
                    "elapsed_days": _clean_float(r.elapsed_days, 2),
                    "capacity_Ah": _clean_float(r.capacity_Ah, 4),
                    "soh_initial_pct": _clean_float(r.soh_initial_pct, 2),
                    "soh_nominal_pct": _clean_float(r.soh_nominal_pct, 2),
                    "re_mOhm": _clean_float(r.last_Re_mOhm, 2),
                    "rct_mOhm": _clean_float(r.last_Rct_mOhm, 2),
                    "re_growth_pct": _clean_float(r.re_growth_pct, 2),
                    "rct_growth_pct": _clean_float(r.rct_growth_pct, 2),
                    "imp_ambient_temp_c": _clean_float(r.imp_ambient_temp_c, 1),
                    "mean_power_W": _clean_float(r.mean_power_W, 3),
                    "total_energy_Wh": _clean_float(r.total_energy_Wh, 3),
                    "max_temp_degC": _clean_float(r.max_temp_degC, 2),
                    "coulombic_efficiency_pct": _clean_float(r.coulombic_efficiency_pct, 2) if r.efficiency_valid else None,
                    "energy_efficiency_pct": _clean_float(r.energy_efficiency_pct, 2) if r.efficiency_valid else None,
                    "is_clean_cycle": bool(r.is_clean_cycle),
                }
                for r in cycs.itertuples(index=False)
            ],
            "cycle_timeseries": [
                {
                    "time_s": _clean_float(r.Time, 2),
                    "voltage_V": _clean_float(r.Voltage_measured, 4),
                    "current_A": _clean_float(r.Current_measured, 4),
                    "temp_degC": _clean_float(r.Temperature_measured, 2),
                    "power_W": _clean_float(r.power_discharge_W, 3),
                    "cum_energy_Wh": _clean_float(r.cum_energy_Wh, 4),
                    "soc_pct": _clean_float(r.soc_cycle_pct, 2),
                }
                for r in ts_sub.itertuples(index=False)
            ],
        }

    def predict_all(
        self,
        db: Session,
        battery_id: str,
        horizon_cycles: int = 10,
        cycle_idx: int | None = None,
        step_index: int | None = None,
        required_energy_wh: float | None = None,
    ) -> dict[str, Any]:
        cycs = self._get_battery_cycles(battery_id)
        if cycle_idx is not None:
            match = cycs[cycs["cycle_idx"] == cycle_idx]
            if match.empty:
                raise KeyError(f"Cycle {cycle_idx} not found for {battery_id}.")
            row = match.iloc[0].to_dict()
        else:
            row = cycs.iloc[-1].to_dict()

        is_crashed = bool(row.get("is_crashed_cohort", False))
        # 1. Cycle-level Health & Capacity Predictions
        cyc_feats = dict(row)
        cyc_feats["horizon_cycles"] = int(horizon_cycles)

        if is_crashed:
            soh_pred = {"available": False, "reason": "Battery belongs to B0049-B0052 software-crash cohort with corrupted records."}
            cap_pred = {"available": False, "reason": "Battery belongs to B0049-B0052 software-crash cohort with corrupted records."}
            rul_pred = {"available": False, "reason": "RUL cannot be determined reliably for the B0049-B0052 software-crash cohort."}
        else:
            soh_res = self.registry.predict_with_interval("soh", cyc_feats)
            soh_shap = explain_single_prediction(self.registry.load("soh"), cyc_feats, top_k=6)
            soh_pred = {
                "available": True,
                "current_soh_pct": _clean_float(row["soh_initial_pct"], 2),
                "predicted_soh_pct": soh_res["prediction"],
                "lower_bound": soh_res["lower_bound"],
                "upper_bound": soh_res["upper_bound"],
                "horizon_cycles": int(horizon_cycles),
                "model_name": soh_res["model_name"],
                "model_version": soh_res["model_version"],
                "shap_explanation": soh_shap,
            }

            cap_res = self.registry.predict_with_interval("capacity", cyc_feats)
            cap_shap = explain_single_prediction(self.registry.load("capacity"), cyc_feats, top_k=6)
            cap_pred = {
                "available": True,
                "current_capacity_Ah": _clean_float(row["capacity_Ah"], 4),
                "initial_capacity_Ah": _clean_float(row["initial_cap_Ah"], 4),
                "predicted_capacity_Ah": cap_res["prediction"],
                "lower_bound": cap_res["lower_bound"],
                "upper_bound": cap_res["upper_bound"],
                "horizon_cycles": int(horizon_cycles),
                "model_name": cap_res["model_name"],
                "model_version": cap_res["model_version"],
                "shap_explanation": cap_shap,
            }

            eol_thresh = float(self.config["modeling"]["eol_soh_initial_threshold_pct"])
            if float(row["soh_initial_pct"]) <= eol_thresh:
                rul_pred = {
                    "available": True,
                    "already_at_eol": True,
                    "predicted_rul_cycles": 0.0,
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                    "is_censored": bool(row.get("is_censored", False)),
                    "eol_threshold_pct": eol_thresh,
                    "reason": f"Cell has already crossed {eol_thresh:.0f}% of initial validated capacity (current {float(row['soh_initial_pct']):.1f}%).",
                }
            else:
                rul_res = self.registry.predict_with_interval("rul", cyc_feats)
                rul_shap = explain_single_prediction(self.registry.load("rul"), cyc_feats, top_k=6)
                rul_pred = {
                    "available": True,
                    "already_at_eol": False,
                    "predicted_rul_cycles": rul_res["prediction"],
                    "lower_bound": rul_res["lower_bound"],
                    "upper_bound": rul_res["upper_bound"],
                    "is_censored": bool(row.get("is_censored", False)),
                    "eol_threshold_pct": eol_thresh,
                    "model_name": rul_res["model_name"],
                    "model_version": rul_res["model_version"],
                    "shap_explanation": rul_shap,
                }

        # 2. Operational Waveform Predictions (Voltage, Current, Power, Energy, Temperature)
        ts_bat = self.ts_feat[self.ts_feat["battery_id"] == battery_id]
        op_cycle = int(row["cycle_idx"]) if not ts_bat[ts_bat["cycle_idx"] == int(row["cycle_idx"])].empty else (int(ts_bat["cycle_idx"].max()) if not ts_bat.empty else None)

        op_forecast: dict[str, Any] = {"available": False, "reason": "No clean operational discharge waveform available for forecasting."}
        op_trajectory: list[dict[str, Any]] = []

        if op_cycle is not None:
            cyc_ts = ts_bat[ts_bat["cycle_idx"] == op_cycle].sort_values("Time").reset_index(drop=True)
            idx = step_index if step_index is not None else len(cyc_ts) // 2
            idx = max(0, min(idx, len(cyc_ts) - 1))
            ts_row = cyc_ts.iloc[idx].to_dict()
            h_sec = float(ts_row.get("horizon_time_s", 115.0))

            v_res = self.registry.predict_with_interval("voltage", ts_row)
            i_res = self.registry.predict_with_interval("current", ts_row)
            p_res = self.registry.predict_with_interval("power", ts_row)
            e_res = self.registry.predict_with_interval("energy", ts_row)
            t_res = self.registry.predict_with_interval("temperature", ts_row)

            v_shap = explain_single_prediction(self.registry.load("voltage"), ts_row, top_k=5)
            p_shap = explain_single_prediction(self.registry.load("power"), ts_row, top_k=5)
            t_shap = explain_single_prediction(self.registry.load("temperature"), ts_row, top_k=5)

            op_forecast = {
                "available": True,
                "cycle_idx": op_cycle,
                "step_index": idx,
                "total_steps": int(len(cyc_ts)),
                "time_s": _clean_float(ts_row["Time"], 2),
                "horizon_seconds": round(h_sec, 1),
                "voltage": {
                    "actual_now_V": _clean_float(ts_row["Voltage_measured"], 4),
                    "actual_future_V": _clean_float(ts_row["target_future_voltage_V"], 4),
                    "predicted_V": v_res["prediction"],
                    "lower_bound": v_res["lower_bound"],
                    "upper_bound": v_res["upper_bound"],
                    "model_name": v_res["model_name"],
                    "shap": v_shap,
                },
                "current": {
                    "actual_now_A": _clean_float(ts_row["Current_measured"], 4),
                    "actual_future_A": _clean_float(ts_row["target_future_current_A"], 4),
                    "predicted_A": i_res["prediction"],
                    "lower_bound": i_res["lower_bound"],
                    "upper_bound": i_res["upper_bound"],
                    "model_name": i_res["model_name"],
                },
                "power": {
                    "actual_now_W": _clean_float(ts_row["power_discharge_W"], 3),
                    "actual_future_W": _clean_float(ts_row["target_future_power_W"], 3),
                    "predicted_W": p_res["prediction"],
                    "lower_bound": p_res["lower_bound"],
                    "upper_bound": p_res["upper_bound"],
                    "model_name": p_res["model_name"],
                    "shap": p_shap,
                },
                "energy": {
                    "cumulative_delivered_Wh": _clean_float(ts_row["cum_energy_Wh"], 3),
                    "actual_remaining_Wh": _clean_float(ts_row["target_remaining_energy_Wh"], 3),
                    "predicted_remaining_Wh": e_res["prediction"],
                    "lower_bound": e_res["lower_bound"],
                    "upper_bound": e_res["upper_bound"],
                    "model_name": e_res["model_name"],
                },
                "temperature": {
                    "actual_now_degC": _clean_float(ts_row["Temperature_measured"], 2),
                    "actual_future_degC": _clean_float(ts_row["target_future_temp_degC"], 2),
                    "predicted_degC": t_res["prediction"],
                    "lower_bound": t_res["lower_bound"],
                    "upper_bound": t_res["upper_bound"],
                    "model_name": t_res["model_name"],
                    "shap": t_shap,
                },
            }

            # Sampled actual vs predicted waveform overlay across the cycle (up to 60 points)
            sample_idx = np.linspace(0, len(cyc_ts) - 1, min(60, len(cyc_ts)), dtype=int)
            sub_df = cyc_ts.iloc[sample_idx].copy()
            v_art = self.registry.load("voltage")
            i_art = self.registry.load("current")
            p_art = self.registry.load("power")
            e_art = self.registry.load("energy")
            t_art = self.registry.load("temperature")

            X_sub = sub_df[v_art["feature_cols"]]
            pv = v_art["pipeline"].predict(X_sub)
            pi = i_art["pipeline"].predict(X_sub)
            pp = np.maximum(p_art["pipeline"].predict(X_sub), 0.0)
            pe = np.maximum(e_art["pipeline"].predict(X_sub), 0.0)
            pt = t_art["pipeline"].predict(X_sub)

            for k, r_ts in enumerate(sub_df.itertuples(index=False)):
                op_trajectory.append({
                    "time_s": _clean_float(r_ts.Time, 1),
                    "actual_future_voltage_V": _clean_float(r_ts.target_future_voltage_V, 4),
                    "pred_voltage_V": round(float(pv[k]), 4),
                    "actual_future_current_A": _clean_float(r_ts.target_future_current_A, 4),
                    "pred_current_A": round(float(pi[k]), 4),
                    "actual_future_power_W": _clean_float(r_ts.target_future_power_W, 3),
                    "pred_power_W": round(float(pp[k]), 3),
                    "actual_rem_energy_Wh": _clean_float(r_ts.target_remaining_energy_Wh, 3),
                    "pred_rem_energy_Wh": round(float(pe[k]), 3),
                    "actual_future_temp_degC": _clean_float(r_ts.target_future_temp_degC, 2),
                    "pred_temp_degC": round(float(pt[k]), 2),
                })

        # 3. Hybrid Anomaly Detection, Predictive Maintenance, Readiness & NLP
        anom_art = self.registry.load("anomaly") if self.registry.is_available("anomaly") else None
        anom = detect_anomalies(row, anom_art)
        maint = evaluate_maintenance_status(
            row,
            anom,
            predicted_soh=soh_pred.get("predicted_soh_pct") if soh_pred.get("available") else None,
        )
        readiness = evaluate_mission_readiness(
            row,
            maint,
            required_energy_wh=required_energy_wh,
            available_energy_wh=_clean_float(row.get("total_energy_Wh"), 3),
        )

        health_payload = {
            "current_soh": soh_pred.get("current_soh_pct"),
            "predicted_soh": soh_pred.get("predicted_soh_pct"),
            "prediction_horizon": horizon_cycles,
            "horizon_unit": "cycles",
            "main_factor": soh_pred.get("shap_explanation", {}).get("main_factor") if soh_pred.get("available") else None,
            "lower_bound": soh_pred.get("lower_bound"),
            "upper_bound": soh_pred.get("upper_bound"),
        }
        rul_payload = {
            "rul_unavailable_reason": (
                rul_pred.get("reason")
                if (not rul_pred.get("available") or rul_pred.get("already_at_eol"))
                else None
            ),
            "predicted_rul_cycles": rul_pred.get("predicted_rul_cycles") if rul_pred.get("available") else None,
            "current_soh_pct": _clean_float(row["soh_initial_pct"], 2),
            "eol_threshold_pct": float(self.config["modeling"]["eol_soh_initial_threshold_pct"]),
            "is_censored": bool(row.get("is_censored", False)),
            "lower_bound": rul_pred.get("lower_bound"),
            "upper_bound": rul_pred.get("upper_bound"),
        }

        op_kwargs: dict[str, Any] = {}
        if op_forecast.get("available"):
            h_s = op_forecast["horizon_seconds"]
            op_kwargs["voltage_payload"] = {
                "current_voltage_v": op_forecast["voltage"]["actual_now_V"],
                "predicted_voltage_v": op_forecast["voltage"]["predicted_V"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["voltage"]["lower_bound"],
                "upper_bound": op_forecast["voltage"]["upper_bound"],
                "main_factor": op_forecast["voltage"]["shap"]["main_factor"],
            }
            op_kwargs["current_payload"] = {
                "current_current_a": op_forecast["current"]["actual_now_A"],
                "predicted_current_a": op_forecast["current"]["predicted_A"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["current"]["lower_bound"],
                "upper_bound": op_forecast["current"]["upper_bound"],
                "main_factor": None,
            }
            op_kwargs["power_payload"] = {
                "current_power_w": op_forecast["power"]["actual_now_W"],
                "predicted_power_w": op_forecast["power"]["predicted_W"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["power"]["lower_bound"],
                "upper_bound": op_forecast["power"]["upper_bound"],
                "main_factor": op_forecast["power"]["shap"]["main_factor"],
            }
            op_kwargs["energy_payload"] = {
                "cumulative_energy_wh": op_forecast["energy"]["cumulative_delivered_Wh"],
                "remaining_energy_wh": op_forecast["energy"]["predicted_remaining_Wh"],
                "lower_bound": op_forecast["energy"]["lower_bound"],
                "upper_bound": op_forecast["energy"]["upper_bound"],
            }
            op_kwargs["temperature_payload"] = {
                "current_temp_c": op_forecast["temperature"]["actual_now_degC"],
                "predicted_temp_c": op_forecast["temperature"]["predicted_degC"],
                "horizon_seconds": h_s,
                "lower_bound": op_forecast["temperature"]["lower_bound"],
                "upper_bound": op_forecast["temperature"]["upper_bound"],
            }

        brief = generate_battery_intelligence_brief(
            health_payload=health_payload,
            rul_payload=rul_payload,
            anomaly_result=anom,
            maintenance_result=maint,
            readiness_result=readiness,
            **op_kwargs,
        )

        # Log prediction & maintenance events into SQLite
        if soh_pred.get("available"):
            db.add(PredictionHistory(
                battery_id=battery_id,
                prediction_type="soh",
                model_name=str(soh_pred["model_name"]),
                model_version=str(soh_pred["model_version"]),
                horizon_value=float(horizon_cycles),
                horizon_unit="cycles",
                predicted_value=float(soh_pred["predicted_soh_pct"]),
                lower_bound=soh_pred["lower_bound"],
                upper_bound=soh_pred["upper_bound"],
                explanation_text=brief["sections"]["battery_health"]["text"],
            ))
        if op_forecast.get("available"):
            db.add(PredictionHistory(
                battery_id=battery_id,
                prediction_type="power",
                model_name=str(op_forecast["power"]["model_name"]),
                model_version="2.0.0",
                horizon_value=float(op_forecast["horizon_seconds"]),
                horizon_unit="seconds",
                predicted_value=float(op_forecast["power"]["predicted_W"]),
                lower_bound=op_forecast["power"]["lower_bound"],
                upper_bound=op_forecast["power"]["upper_bound"],
                actual_value=op_forecast["power"]["actual_future_W"],
                explanation_text=brief["sections"]["power_consumption"]["text"],
            ))
        for f in anom["findings"]:
            db.add(AnomalyRecord(
                battery_id=battery_id,
                category=f["category"],
                severity=f["severity"],
                code=f["code"],
                detail=f["detail"],
                statistical_score=anom.get("statistical_anomaly_score"),
            ))
        db.add(MaintenanceRecord(
            battery_id=battery_id,
            maintenance_status=maint["status"],
            readiness_status=readiness["readiness_status"],
            reason=maint["reason"],
            suggested_action=maint["action"],
        ))
        db.commit()

        return {
            "battery_id": battery_id,
            "dataset_source": "nasa_pcoe",
            "soh_forecast": soh_pred,
            "capacity_forecast": cap_pred,
            "rul_forecast": rul_pred,
            "operational_forecast": op_forecast,
            "operational_trajectory": op_trajectory,
            "anomaly": anom,
            "maintenance": maint,
            "readiness": readiness,
            "intelligence_brief": brief,
        }

    def get_model_performance(self) -> dict[str, Any]:
        comp_path = self.reports_dir / "nasa_model_comparison.csv"
        comparison = pd.read_csv(comp_path).where(lambda d: d.notna(), None).to_dict(orient="records") if comp_path.exists() else []
        return {
            "dataset_source": "nasa_pcoe",
            "models": self.registry.status_summary(),
            "comparison_table": comparison,
        }

    def get_battery_physics(self, battery_id: str, cycle_idx: int | None = None, n_particles: int = 800) -> dict[str, Any]:
        """Run 2RC-ECM + EKF SoC/SoP + Coulomb drift + Hybrid SoH NN + Autoencoder XAI + Particle Filter RUL."""
        cycs = self._get_battery_cycles(battery_id)
        if bool(cycs.iloc[-1].get("is_crashed_cohort", False)):
            return {
                "battery_id": battery_id,
                "available": False,
                "reason": "Battery belongs to B0049-B0052 software-crash cohort.",
            }

        clean_cycs = cycs[cycs["is_clean_cycle"]].sort_values("cycle_idx")
        if cycle_idx is not None:
            clean_cycs = clean_cycs[clean_cycs["cycle_idx"] <= cycle_idx]
        if clean_cycs.empty:
            raise KeyError(f"No clean cycles available for {battery_id}.")

        ts_bat = self.ts_feat[self.ts_feat["battery_id"] == battery_id]
        avail_cyc = sorted(int(c) for c in ts_bat["cycle_idx"].unique())
        if not avail_cyc:
            raise KeyError(f"No clean discharge waveform available for {battery_id}.")
        target_cyc = int(clean_cycs.iloc[-1]["cycle_idx"])
        if target_cyc not in avail_cyc:
            target_cyc = max(c for c in avail_cyc if c <= target_cyc) if any(c <= target_cyc for c in avail_cyc) else avail_cyc[-1]

        ts_cyc = ts_bat[ts_bat["cycle_idx"] == target_cyc].sort_values("Time").reset_index(drop=True)
        hi_sub = (
            self.hi_df[(self.hi_df["battery_id"] == battery_id) & (self.hi_df["cycle_idx"] <= target_cyc)]
            if not self.hi_df.empty
            else pd.DataFrame()
        )
        res = self.pack_twin.evaluate_cell_physics(
            ts_cycle=ts_cyc,
            cycles_history=clean_cycs,
            hi_history=hi_sub,
            n_particles=n_particles,
            coulomb_drift_threshold_pct=float(self.config["modeling"].get("ekf_coulomb_drift_threshold_pct", 3.5)),
        )
        return {
            "battery_id": battery_id,
            "cycle_idx": target_cyc,
            "available": True,
            **res,
        }

    def evaluate_pack_diagnostics(
        self,
        fault_type: str = "nominal",
        target_cell: str = "C4",
        n_particles: int = 800,
        battery_id: str | None = None,
        cycle_idx: int | None = None,
    ) -> dict[str, Any]:
        """Assemble a 4S UAV pack anchored on regime-matched NASA peers (C1-C3) + active battery/cycle (C4)."""
        requested_bid = battery_id
        c4_bid = battery_id if battery_id else "B0018"
        c4_cycs = self._get_battery_cycles(c4_bid)
        quarantine_notice: str | None = None
        if bool(c4_cycs.iloc[-1].get("is_crashed_cohort", False)) or self.ts_feat[self.ts_feat["battery_id"] == c4_bid].empty:
            c4_bid = "B0018"
            c4_cycs = self._get_battery_cycles(c4_bid)
            if requested_bid:
                quarantine_notice = (
                    f"Selected cell {requested_bid} belongs to NASA B0049-B0052 software-crash cohort "
                    f"(or lacks clean continuous waveforms); C4 substituted with {c4_bid}."
                )

        # Match C1-C3 peer cohort to C4's ambient temperature regime when clean sibling cells exist
        c4_amb = float(c4_cycs["ambient_temperature"].median())
        if c4_amb <= 10.0:
            cohort_pool = ("B0053", "B0054", "B0055", "B0056", "B0045", "B0047")
        elif c4_amb >= 35.0:
            cohort_pool = ("B0029", "B0030", "B0031", "B0032", "B0039")
        else:
            cohort_pool = ("B0005", "B0006", "B0007", "B0018")

        peers = [
            b for b in cohort_pool
            if b != c4_bid and not self.ts_feat[self.ts_feat["battery_id"] == b].empty
        ]
        if len(peers) < 3:
            for b in ("B0005", "B0006", "B0007", "B0018"):
                if b != c4_bid and b not in peers:
                    peers.append(b)
        peers = peers[:3]

        pack_source_map = {"C1": peers[0], "C2": peers[1], "C3": peers[2], "C4": c4_bid}
        pack_cycle_map: dict[str, int] = {}
        ts_map: dict[str, pd.DataFrame] = {}
        cyc_map: dict[str, pd.DataFrame] = {}

        # Determine C4 target cycle & normalized life progress so C1-C3 stay in sync
        c4_clean_all = c4_cycs[c4_cycs["is_clean_cycle"]].sort_values("cycle_idx")
        c4_max_cyc = max(1, int(c4_clean_all.iloc[-1]["cycle_idx"]))
        if cycle_idx is not None:
            c4_sub = c4_clean_all[c4_clean_all["cycle_idx"] <= cycle_idx]
            c4_target_cyc = int(c4_sub.iloc[-1]["cycle_idx"]) if not c4_sub.empty else int(c4_clean_all.iloc[0]["cycle_idx"])
        elif battery_id:
            c4_target_cyc = c4_max_cyc
        else:
            c4_target_cyc = min(10, c4_max_cyc)
        c4_life_frac = min(1.0, max(0.05, c4_target_cyc / c4_max_cyc))

        for cell_id, bid in pack_source_map.items():
            cycs = self._get_battery_cycles(bid)
            ts_all_bat = self.ts_feat[self.ts_feat["battery_id"] == bid]
            avail_ts_cycles = sorted(int(c) for c in ts_all_bat["cycle_idx"].unique())
            clean_all = cycs[cycs["is_clean_cycle"]].sort_values("cycle_idx")
            max_bat_cyc = max(1, int(clean_all.iloc[-1]["cycle_idx"]))

            if cell_id == "C4":
                target_cyc = c4_target_cyc
            else:
                target_cyc = max(1, min(max_bat_cyc, int(round(c4_life_frac * max_bat_cyc))))

            if avail_ts_cycles and target_cyc not in avail_ts_cycles:
                le = [c for c in avail_ts_cycles if c <= target_cyc]
                target_cyc = le[-1] if le else avail_ts_cycles[0]

            clean_cycs = clean_all[clean_all["cycle_idx"] <= target_cyc]
            if clean_cycs.empty:
                clean_cycs = clean_all.head(1)

            ts_bat = ts_all_bat[ts_all_bat["cycle_idx"] == target_cyc].sort_values("Time").reset_index(drop=True)
            # Trim trailing post-discharge relaxation rest & deep lab cutoff tail (< 2.95 V)
            if len(ts_bat) >= 40:
                act_idx = np.where(ts_bat["Current_measured"].abs() >= 0.15)[0]
                if len(act_idx) >= 30:
                    ts_bat = ts_bat.iloc[: int(act_idx[-1]) + 1].reset_index(drop=True)
                above = ts_bat[ts_bat["Voltage_measured"] >= 2.95]
                if len(above) >= max(30, int(0.80 * len(ts_bat))):
                    ts_bat = above.reset_index(drop=True)

            ts_map[cell_id] = ts_bat
            cyc_map[cell_id] = clean_cycs.reset_index(drop=True)
            pack_cycle_map[cell_id] = int(target_cyc)

        fault_meta: dict[str, Any] = {"fault_type": "nominal", "target_cell": None}
        if fault_type != "nominal":
            from tests.fault_injector import inject_fault_into_pack

            ts_map, cyc_map, fault_meta = inject_fault_into_pack(
                ts_map,
                cyc_map,
                fault_type=fault_type,
                target_cell=target_cell,
            )

        out = self.pack_twin.evaluate_pack(
            cell_timeseries_map=ts_map,
            cell_cycles_map=cyc_map,
            n_particles=n_particles,
            coulomb_drift_threshold_pct=float(self.config["modeling"].get("ekf_coulomb_drift_threshold_pct", 12.0)),
        )
        return {
            "dataset_source": "nasa_pcoe",
            "pack_cell_mapping": pack_source_map,
            "pack_cycle_mapping": pack_cycle_map,
            "quarantine_notice": quarantine_notice,
            "fault_injection": fault_meta,
            **out,
        }
