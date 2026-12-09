"""2RC-ECM + Extended Kalman Filter (EKF) for Per-Cell & Pack SoC, SoP, and Coulomb Drift."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EKFStepResult:
    soc_ekf_pct: float
    soc_coulomb_pct: float
    coulomb_drift_pct: float
    coulomb_drift_detected: bool
    innovation_v: float
    v_pred_v: float
    sop_discharge_w: float
    sop_charge_w: float
    sop_max_discharge_a: float
    v1_v: float
    v2_v: float
    ekf_soc_std_pct: float


class TwoRCECM:
    """Temperature-interpolated 2RC Equivalent Circuit Model backed by ecm_params.json."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.soc_grid = np.asarray(params["soc_grid"], dtype=float)
        self.temp_bins = sorted(float(k) for k in params["temperature_tables"].keys())
        self.tables = {float(k): v for k, v in params["temperature_tables"].items()}
        self.nominal_capacity_ah = float(params.get("nominal_capacity_Ah", 2.0))
        self._interp_cache: dict[int, dict[str, Any]] = {}

    @classmethod
    def from_json(cls, path: str | Path) -> "TwoRCECM":
        p = Path(path)
        with open(p, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def interpolate_params(self, temp_c: float) -> dict[str, Any]:
        """Linearly interpolate (R0, R1, C1, tau1, R2, C2, tau2, OCV) across calibrated bins."""
        cache_key = int(round(float(temp_c) * 2.0))  # 0.5 degC cache granularity
        cached = self._interp_cache.get(cache_key)
        if cached is not None:
            return cached

        t = float(np.clip(temp_c, self.temp_bins[0], self.temp_bins[-1]))
        lo = max(b for b in self.temp_bins if b <= t)
        hi = min(b for b in self.temp_bins if b >= t)

        if lo == hi:
            tb = self.tables[lo]
            out = {
                "R0_ohm": float(tb["R0_ohm"]),
                "R1_ohm": float(tb["R1_ohm"]),
                "C1_F": float(tb["C1_F"]),
                "tau1_s": float(tb["tau1_s"]),
                "R2_ohm": float(tb["R2_ohm"]),
                "C2_F": float(tb["C2_F"]),
                "tau2_s": float(tb["tau2_s"]),
                "ocv_table": np.asarray(tb["ocv_voltage_V"], dtype=float),
            }
        else:
            w = (t - lo) / (hi - lo)
            t_lo = self.tables[lo]
            t_hi = self.tables[hi]

            def lerp(key: str) -> float:
                return (1.0 - w) * float(t_lo[key]) + w * float(t_hi[key])

            r1 = lerp("R1_ohm")
            tau1 = lerp("tau1_s")
            r2 = lerp("R2_ohm")
            tau2 = lerp("tau2_s")
            ocv_tbl = (1.0 - w) * np.asarray(t_lo["ocv_voltage_V"], dtype=float) + w * np.asarray(
                t_hi["ocv_voltage_V"], dtype=float
            )
            out = {
                "R0_ohm": lerp("R0_ohm"),
                "R1_ohm": r1,
                "C1_F": tau1 / max(r1, 1e-6),
                "tau1_s": tau1,
                "R2_ohm": r2,
                "C2_F": tau2 / max(r2, 1e-6),
                "tau2_s": tau2,
                "ocv_table": ocv_tbl,
            }

        if len(self._interp_cache) < 256:
            self._interp_cache[cache_key] = out
        return out

    def ocv(self, soc: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        return float(np.interp(float(np.clip(soc, 0.0, 1.0)), self.soc_grid, p["ocv_table"]))

    def docv_dsoc(self, soc: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        s = float(np.clip(soc, 0.02, 0.98))
        dz = 0.015
        v_hi = float(np.interp(min(1.0, s + dz), self.soc_grid, p["ocv_table"]))
        v_lo = float(np.interp(max(0.0, s - dz), self.soc_grid, p["ocv_table"]))
        return max((v_hi - v_lo) / (2.0 * dz), 0.12)

    def invert_ocv(self, ocv_v: float, temp_c: float) -> float:
        p = self.interpolate_params(temp_c)
        tbl = p["ocv_table"]
        return float(np.clip(np.interp(ocv_v, tbl, self.soc_grid), 0.0, 1.0))

    def estimate_sop(
        self,
        soc: float,
        v1: float,
        v2: float,
        temp_c: float,
        q_eff_ah: float = 2.0,
        r_scale: float = 1.0,
        horizon_s: float = 10.0,
        v_min_limit: float = 2.85,
        v_max_limit: float = 4.20,
        i_max_cell_a: float = 6.0,
        soc_min_limit: float = 0.05,
        soc_max_limit: float = 0.98,
    ) -> dict[str, float]:
        p = self.interpolate_params(temp_c)
        r0 = p["R0_ohm"] * r_scale
        r1 = p["R1_ohm"] * r_scale
        r2 = p["R2_ohm"] * r_scale
        a1 = float(np.exp(-horizon_s / max(p["tau1_s"], 0.1)))
        a2 = float(np.exp(-horizon_s / max(p["tau2_s"], 0.5)))

        r_eff = r0 + r1 * (1.0 - a1) + r2 * (1.0 - a2)
        ocv_now = self.ocv(soc, temp_c)
        docv = self.docv_dsoc(soc, temp_c)
        v_rc_decay = a1 * v1 + a2 * v2

        dsoc_denom = horizon_s / (3600.0 * max(q_eff_ah, 0.2))
        i_dsg_v = max(0.0, (ocv_now - v_rc_decay - v_min_limit) / max(r_eff + docv * dsoc_denom, 1e-4))
        i_dsg_soc = max(0.0, (soc - soc_min_limit) / max(dsoc_denom, 1e-6))
        i_dsg_max = min(i_max_cell_a, i_dsg_v, i_dsg_soc)
        p_dsg_max = max(0.0, i_dsg_max * v_min_limit)

        i_chg_v = max(0.0, (v_max_limit - ocv_now + v_rc_decay) / max(r_eff + docv * dsoc_denom, 1e-4))
        i_chg_soc = max(0.0, (soc_max_limit - soc) / max(dsoc_denom, 1e-6))
        i_chg_max = min(i_max_cell_a * 0.75, i_chg_v, i_chg_soc)
        p_chg_max = max(0.0, i_chg_max * v_max_limit)

        return {
            "sop_discharge_w": round(float(p_dsg_max), 2),
            "sop_charge_w": round(float(p_chg_max), 2),
            "sop_max_discharge_a": round(float(i_dsg_max), 3),
        }


class EKFSoCEstimator:
    """3-state Extended Kalman Filter [SoC, V1, V2] with parallel Coulomb counter."""

    def __init__(
        self,
        ecm: TwoRCECM,
        q_eff_ah: float = 2.0,
        r_scale: float = 1.0,
        coulomb_eta: float = 1.0,
        q_proc: tuple[float, float, float] = (3e-7, 2e-6, 1e-6),
        r_meas: float = 6e-4,
    ) -> None:
        self.ecm = ecm
        self.q_eff_ah = float(max(q_eff_ah, 0.2))
        self.r_scale = float(max(r_scale, 0.5))
        self.coulomb_eta = float(coulomb_eta)
        self.Q = np.diag(q_proc).astype(float)
        self.R = float(r_meas)
        self.x = np.array([1.0, 0.0, 0.0], dtype=float)
        self.P = np.diag([2.5e-3, 1e-4, 1e-4]).astype(float)
        self._I3 = np.eye(3, dtype=float)
        self._F = np.eye(3, dtype=float)
        self._H = np.zeros((1, 3), dtype=float)
        self.soc_coulomb = 1.0
        self.initialized = False

    def reset(
        self,
        initial_voltage_v: float,
        temp_c: float,
        initial_i_dis_a: float = 0.0,
        initial_soc: float | None = None,
    ) -> None:
        if initial_soc is None:
            p = self.ecm.interpolate_params(temp_c)
            ocv_est = float(initial_voltage_v) + float(initial_i_dis_a) * p["R0_ohm"] * self.r_scale
            soc0 = self.ecm.invert_ocv(ocv_est, temp_c)
            if ocv_est >= 4.15:
                soc0 = max(soc0, 0.985)
        else:
            soc0 = float(np.clip(initial_soc, 0.0, 1.0))

        self.x = np.array([soc0, 0.0, 0.0], dtype=float)
        self.P = np.diag([2.5e-3, 1e-4, 1e-4]).astype(float)
        self.soc_coulomb = soc0
        self.initialized = True

    def step(
        self,
        voltage_v: float,
        i_dis_a: float,
        dt_s: float,
        temp_c: float,
        coulomb_drift_threshold_pct: float = 12.0,
        i_max_cell_a: float = 6.0,
    ) -> EKFStepResult:
        if not self.initialized:
            self.reset(voltage_v, temp_c, i_dis_a)

        dt = max(float(dt_s), 1e-3)
        p = self.ecm.interpolate_params(temp_c)
        r0 = p["R0_ohm"] * self.r_scale
        r1 = p["R1_ohm"] * self.r_scale
        r2 = p["R2_ohm"] * self.r_scale
        a1 = float(np.exp(-dt / max(p["tau1_s"], 0.1)))
        a2 = float(np.exp(-dt / max(p["tau2_s"], 0.5)))

        dsoc_cc = (self.coulomb_eta * float(i_dis_a) * dt) / (3600.0 * self.q_eff_ah)
        self.soc_coulomb = float(np.clip(self.soc_coulomb - dsoc_cc, 0.0, 1.0))

        soc_prev, v1_prev, v2_prev = self.x
        soc_pred = float(np.clip(soc_prev - dsoc_cc, 0.0, 1.0))
        v1_pred = a1 * v1_prev + r1 * (1.0 - a1) * float(i_dis_a)
        v2_pred = a2 * v2_prev + r2 * (1.0 - a2) * float(i_dis_a)
        x_pred = np.array([soc_pred, v1_pred, v2_pred], dtype=float)

        self._F[1, 1] = a1
        self._F[2, 2] = a2
        P_pred = self._F @ self.P @ self._F.T + self.Q

        v_model = self.ecm.ocv(soc_pred, temp_c) - float(i_dis_a) * r0 - v1_pred - v2_pred
        innov = float(voltage_v) - v_model
        docv = self.ecm.docv_dsoc(soc_pred, temp_c)
        self._H[0, 0] = docv
        self._H[0, 1] = -1.0
        self._H[0, 2] = -1.0

        S = float((self._H @ P_pred @ self._H.T)[0, 0] + self.R)
        K = (P_pred @ self._H.T) / max(S, 1e-9)
        x_upd = x_pred + (K[:, 0] * innov)
        x_upd[0] = float(np.clip(x_upd[0], 0.0, 1.0))
        IKH = self._I3 - K @ self._H
        self.P = IKH @ P_pred @ IKH.T + (K @ K.T) * self.R
        self.x = x_upd

        soc_ekf_pct = float(self.x[0] * 100.0)
        soc_cc_pct = float(self.soc_coulomb * 100.0)
        drift_pct = soc_ekf_pct - soc_cc_pct
        drift_detected = bool(abs(drift_pct) >= float(coulomb_drift_threshold_pct))

        sop = self.ecm.estimate_sop(
            soc=float(self.x[0]),
            v1=float(self.x[1]),
            v2=float(self.x[2]),
            temp_c=temp_c,
            q_eff_ah=self.q_eff_ah,
            r_scale=self.r_scale,
            i_max_cell_a=i_max_cell_a,
        )

        return EKFStepResult(
            soc_ekf_pct=round(soc_ekf_pct, 3),
            soc_coulomb_pct=round(soc_cc_pct, 3),
            coulomb_drift_pct=round(drift_pct, 3),
            coulomb_drift_detected=drift_detected,
            innovation_v=round(innov, 4),
            v_pred_v=round(v_model, 4),
            sop_discharge_w=sop["sop_discharge_w"],
            sop_charge_w=sop["sop_charge_w"],
            sop_max_discharge_a=sop["sop_max_discharge_a"],
            v1_v=round(float(self.x[1]), 4),
            v2_v=round(float(self.x[2]), 4),
            ekf_soc_std_pct=round(float(np.sqrt(max(self.P[0, 0], 0.0)) * 100.0), 3),
        )


class PackEKFManager:
    """Manages per-cell 2RC-ECM + EKF estimators across an N-cell series UAV pack."""

    def __init__(
        self,
        ecm: TwoRCECM,
        nominal_capacity_ah: float = 2.0,
        i_max_cell_a: float = 6.0,
        coulomb_drift_threshold_pct: float = 12.0,
    ) -> None:
        self.ecm = ecm
        self.nominal_capacity_ah = float(nominal_capacity_ah)
        self.i_max_cell_a = float(i_max_cell_a)
        self.coulomb_drift_threshold_pct = float(coulomb_drift_threshold_pct)
        self._estimators: list[EKFSoCEstimator] = []

    def reset(self) -> None:
        self._estimators.clear()

    def step_pack(
        self,
        cell_voltages_v: list[float],
        pack_current_a: float,
        dt_s: float,
        cell_temps_c: list[float],
        r_scale_per_cell: list[float] | None = None,
    ) -> dict[str, Any]:
        n_cells = len(cell_voltages_v)
        if len(self._estimators) != n_cells:
            self._estimators = [
                EKFSoCEstimator(ecm=self.ecm, q_eff_ah=self.nominal_capacity_ah)
                for _ in range(n_cells)
            ]

        n_temps = len(cell_temps_c)
        cell_results: list[EKFStepResult] = []
        for idx, v_cell in enumerate(cell_voltages_v):
            t_idx = min(n_temps - 1, int(idx * n_temps / max(n_cells, 1)))
            temp_c = float(cell_temps_c[t_idx])
            est = self._estimators[idx]
            if r_scale_per_cell is not None and idx < len(r_scale_per_cell):
                est.r_scale = max(0.8, float(r_scale_per_cell[idx]))
            cell_results.append(
                est.step(
                    voltage_v=float(v_cell),
                    i_dis_a=float(pack_current_a),
                    dt_s=dt_s,
                    temp_c=temp_c,
                    coulomb_drift_threshold_pct=self.coulomb_drift_threshold_pct,
                    i_max_cell_a=self.i_max_cell_a,
                )
            )

        soc_list = [r.soc_ekf_pct for r in cell_results]
        cc_list = [r.soc_coulomb_pct for r in cell_results]
        drift_list = [r.coulomb_drift_pct for r in cell_results]
        innov_list = [r.innovation_v for r in cell_results]

        pack_soc = min(soc_list)
        pack_cc = min(cc_list)
        max_abs_drift = max(abs(d) for d in drift_list)
        max_abs_innov = max(abs(v) for v in innov_list)
        pack_sop_dsg_w = min(r.sop_discharge_w for r in cell_results) * n_cells
        pack_sop_chg_w = min(r.sop_charge_w for r in cell_results) * n_cells

        i_eff = max(float(pack_current_a), 0.5)
        remaining_ah = (pack_soc / 100.0) * self.nominal_capacity_ah
        endurance_min = (remaining_ah / i_eff) * 60.0

        return {
            "pack_soc_ekf_pct": round(pack_soc, 2),
            "pack_soc_coulomb_pct": round(pack_cc, 2),
            "max_abs_coulomb_drift_pct": round(max_abs_drift, 2),
            "coulomb_drift_detected": any(r.coulomb_drift_detected for r in cell_results),
            "max_abs_innovation_v": round(max_abs_innov, 4),
            "pack_sop_discharge_kw": round(pack_sop_dsg_w / 1000.0, 3),
            "pack_sop_charge_kw": round(pack_sop_chg_w / 1000.0, 3),
            "estimated_endurance_min": round(endurance_min, 1),
            "per_cell_soc_ekf_pct": [round(s, 2) for s in soc_list],
            "per_cell_soc_coulomb_pct": [round(c, 2) for c in cc_list],
            "per_cell_coulomb_drift_pct": [round(d, 2) for d in drift_list],
            "per_cell_innovation_v": [round(v, 4) for v in innov_list],
        }
