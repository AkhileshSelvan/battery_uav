"""Pack-Level Digital Twin integrating 2RC-ECM, EKF SoC/SoP + Coulomb Drift, Hybrid SoH NN,
Unsupervised Autoencoder XAI, and Particle Filter RUL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.autoencoder_anomaly import AutoencoderAnomalyDetector
from src.models.particle_filter_rul import ParticleFilterRUL, _regime_from_temp
from src.models.soh_hybrid_nn import HYBRID_HI_FEATURES, predict_hybrid_soh_sequence
from src.physics.ekf_estimator import EKFSoCEstimator, TwoRCECM
from src.utils.config import load_config, resolve_path


class PackDigitalTwin:
    """Thread-safe coordinator for pack & cell physics + neural + SMC diagnostics."""

    def __init__(self) -> None:
        self.config = load_config()
        self.ecm = TwoRCECM.from_json()
        self.ae_detector = AutoencoderAnomalyDetector()
        self._pf_priors_path = resolve_path(
            self.config.get("paths", {}).get("particle_filter_path", "artifacts/models/particle_filter_rul.json")
        )
        self._soh_nn_path = resolve_path(
            self.config.get("paths", {}).get("soh_hybrid_nn_path", "artifacts/models/soh_hybrid_nn.pt")
        )

    def evaluate_cell_physics(
        self,
        ts_cycle: pd.DataFrame,
        cycles_history: pd.DataFrame,
        hi_history: pd.DataFrame | None = None,
        n_particles: int = 800,
        coulomb_drift_threshold_pct: float = 8.0,
    ) -> dict[str, Any]:
        """Run full 2RC-ECM + EKF + Hybrid NN + Autoencoder + Particle Filter on a single cell."""
        ts_sorted = ts_cycle.sort_values("Time").reset_index(drop=True)
        cyc_sorted = cycles_history.sort_values("cycle_idx").reset_index(drop=True)
        latest = cyc_sorted.iloc[-1]

        if "cycle_capacity_Ah" in ts_sorted.columns and pd.notna(ts_sorted["cycle_capacity_Ah"].iloc[0]):
            cap_obs = float(ts_sorted["cycle_capacity_Ah"].iloc[0])
        elif pd.notna(latest["capacity_Ah"]):
            cap_obs = float(latest["capacity_Ah"])
        else:
            cap_obs = 1.85
        soh_obs = float(latest["soh_initial_pct"]) if pd.notna(latest["soh_initial_pct"]) else 100.0
        amb_temp = float(latest["ambient_temperature"])
        q_eff = max(cap_obs, 1.40) if amb_temp > 10.0 else max(cap_obs, 1.85)
        r_scale = max(1.0, 100.0 / max(soh_obs, 55.0))
        init_soc = (
            float(ts_sorted["soc_cycle_pct"].iloc[0]) / 100.0
            if "soc_cycle_pct" in ts_sorted.columns and pd.notna(ts_sorted["soc_cycle_pct"].iloc[0])
            else None
        )

        ekf = EKFSoCEstimator(ecm=self.ecm, q_eff_ah=q_eff, r_scale=r_scale)
        ekf_steps = ekf.run_trajectory(
            t_s=ts_sorted["Time"].to_numpy(dtype=float),
            voltage_v=ts_sorted["Voltage_measured"].to_numpy(dtype=float),
            current_a=ts_sorted["Current_measured"].to_numpy(dtype=float),
            temp_c=ts_sorted["Temperature_measured"].to_numpy(dtype=float),
            discharge_negative=True,
            initial_soc=init_soc,
            coulomb_drift_threshold_pct=coulomb_drift_threshold_pct,
        )

        last_step = ekf_steps[-1]
        mid_step = ekf_steps[len(ekf_steps) // 2]
        max_abs_drift = max(abs(s.coulomb_drift_pct) for s in ekf_steps)
        drift_flagged = any(s.coulomb_drift_detected for s in ekf_steps)
        mean_abs_innov_mv = float(np.mean([abs(s.innovation_v) for s in ekf_steps]) * 1000.0)

        # Hybrid SoH NN prediction (if HI sequence provided)
        hybrid_soh_pred = None
        if hi_history is not None and not hi_history.empty:
            hybrid_soh_pred = round(
                predict_hybrid_soh_sequence(hi_history[HYBRID_HI_FEATURES], checkpoint_path=self._soh_nn_path),
                2,
            )

        # Unsupervised Autoencoder anomaly & XAI channel attribution
        ae_res = self.ae_detector.score_telemetry(ts_sorted)

        # Sequential Particle Filter RUL update across cell's observed cycles
        reg = _regime_from_temp(amb_temp)
        pf = ParticleFilterRUL.from_json(regime=reg, n_particles=n_particles, path=self._pf_priors_path)
        first_re = (
            float(cyc_sorted["last_Re_Ohm"].dropna().iloc[0])
            if "last_Re_Ohm" in cyc_sorted.columns and cyc_sorted["last_Re_Ohm"].notna().any()
            else None
        )
        for row in cyc_sorted.itertuples(index=False):
            r_ratio = None
            if first_re and hasattr(row, "last_Re_Ohm") and pd.notna(row.last_Re_Ohm):
                r_ratio = float(row.last_Re_Ohm) / max(first_re, 1e-4)
            pf.update(int(row.cycle_idx), float(row.soh_initial_pct), observed_resistance_ratio=r_ratio)
        pf_rul = pf.predict_rul(eol_soh_pct=float(self.config["modeling"]["eol_soh_initial_threshold_pct"]))

        return {
            "ecm_ekf": {
                "soc_ekf_mid_pct": mid_step.soc_ekf_pct,
                "soc_ekf_end_pct": last_step.soc_ekf_pct,
                "soc_coulomb_end_pct": last_step.soc_coulomb_pct,
                "coulomb_drift_end_pct": last_step.coulomb_drift_pct,
                "max_abs_coulomb_drift_pct": round(max_abs_drift, 3),
                "coulomb_drift_detected": drift_flagged,
                "mean_abs_innovation_mV": round(mean_abs_innov_mv, 2),
                "sop_discharge_mid_w": mid_step.sop_discharge_w,
                "sop_charge_mid_w": mid_step.sop_charge_w,
                "sop_max_discharge_a": mid_step.sop_max_discharge_a,
                "ekf_soc_std_pct": last_step.ekf_soc_std_pct,
            },
            "hybrid_soh_nn_pct": hybrid_soh_pred,
            "autoencoder_xai": ae_res,
            "particle_filter_rul": pf_rul,
        }

    def evaluate_pack(
        self,
        cell_timeseries_map: dict[str, pd.DataFrame],
        cell_cycles_map: dict[str, pd.DataFrame],
        n_particles: int = 800,
        coulomb_drift_threshold_pct: float = 8.0,
    ) -> dict[str, Any]:
        """Evaluate an N-cell series UAV pack (e.g. 12S C1..C12) with pack-level SoC, SoP, RUL & XAI."""
        cell_outputs: dict[str, dict[str, Any]] = {}
        for cid in sorted(cell_timeseries_map.keys()):
            cell_outputs[cid] = self.evaluate_cell_physics(
                ts_cycle=cell_timeseries_map[cid],
                cycles_history=cell_cycles_map[cid],
                n_particles=n_particles,
                coulomb_drift_threshold_pct=coulomb_drift_threshold_pct,
            )

        ae_pack = self.ae_detector.score_pack(cell_timeseries_map)

        # Pack-level series aggregation (weakest-cell limited)
        mid_socs = [v["ecm_ekf"]["soc_ekf_mid_pct"] for v in cell_outputs.values()]
        sops_w = [v["ecm_ekf"]["sop_discharge_mid_w"] for v in cell_outputs.values()]
        ruls = [v["particle_filter_rul"]["rul_median_cycles"] for v in cell_outputs.values()]
        drifts = [v["ecm_ekf"]["max_abs_coulomb_drift_pct"] for v in cell_outputs.values()]
        drift_cells = [cid for cid, v in cell_outputs.items() if v["ecm_ekf"]["coulomb_drift_detected"]]

        weakest_rul_cell = min(cell_outputs.keys(), key=lambda c: cell_outputs[c]["particle_filter_rul"]["rul_median_cycles"])
        weakest_sop_cell = min(cell_outputs.keys(), key=lambda c: cell_outputs[c]["ecm_ekf"]["sop_discharge_mid_w"])

        n_series = len(cell_outputs)
        # Series pack SoP = N_series * weakest cell SoP
        pack_sop_kw = round((min(sops_w) * n_series) / 1000.0, 3)

        # Pack-level voltage imbalance (dV) & thermal gradient (dT) Amber/Red rules (Section 5)
        mid_voltages = [
            float(df.sort_values("Time")["Voltage_measured"].iloc[len(df) // 2])
            for df in cell_timeseries_map.values()
        ]
        max_temps = [
            float(df["Temperature_measured"].max())
            for df in cell_timeseries_map.values()
        ]
        pack_dv_mv = round((max(mid_voltages) - min(mid_voltages)) * 1000.0, 1) if mid_voltages else 0.0
        pack_dt_c = round(max(max_temps) - min(max_temps), 2) if max_temps else 0.0

        pack_alerts: list[dict[str, str]] = []
        if pack_dv_mv >= 200.0:
            pack_alerts.append({"severity": "critical", "code": "PACK_IMBALANCE_RED", "detail": f"Pack voltage imbalance ΔV = {pack_dv_mv:.1f} mV (>= 200 mV critical threshold)."})
        elif pack_dv_mv >= 120.0:
            pack_alerts.append({"severity": "warning", "code": "PACK_IMBALANCE_AMBER", "detail": f"Pack voltage imbalance ΔV = {pack_dv_mv:.1f} mV (>= 120 mV load warning threshold)."})

        if pack_dt_c >= 12.0:
            pack_alerts.append({"severity": "critical", "code": "PACK_THERMAL_GRADIENT_RED", "detail": f"Pack thermal gradient ΔT = {pack_dt_c:.1f} °C (>= 12 °C critical threshold)."})
        elif pack_dt_c >= 5.0:
            pack_alerts.append({"severity": "warning", "code": "PACK_THERMAL_GRADIENT_AMBER", "detail": f"Pack thermal gradient ΔT = {pack_dt_c:.1f} °C (>= 5 °C warning threshold)."})

        if drift_cells:
            pack_alerts.append({"severity": "critical", "code": "COULOMB_DRIFT_FAULT", "detail": f"EKF vs Coulomb counting divergence detected on cell(s): {', '.join(drift_cells)}."})
        if ae_pack["pack_anomalous"]:
            pack_alerts.append({"severity": "critical", "code": "AUTOENCODER_XAI_ANOMALY", "detail": ae_pack["xai_summary"]})

        return {
            "pack_cells_count": n_series,
            "pack_soc_ekf_pct": round(float(min(mid_socs)), 2),
            "pack_sop_discharge_kw": pack_sop_kw,
            "pack_rul_median_cycles": round(float(min(ruls)), 2),
            "pack_voltage_imbalance_mv": pack_dv_mv,
            "pack_thermal_gradient_c": pack_dt_c,
            "pack_alerts": pack_alerts,
            "weakest_rul_cell": weakest_rul_cell,
            "weakest_sop_cell": weakest_sop_cell,
            "max_coulomb_drift_pct": round(float(max(drifts)), 3),
            "coulomb_drift_cells": drift_cells,
            "autoencoder_pack_xai": ae_pack,
            "cells": cell_outputs,
        }
