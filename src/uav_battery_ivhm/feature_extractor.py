"""Online Feature & Cell-to-Pack Metric Extractor for uav_battery_ivhm.

Extracts:
  - Online DCIR (Rdc = dV_cell / dI_pack) during throttle climb/step transitions
  - Instantaneous cell voltage imbalance (dV = Vmax - Vmin in mV) and jump detection
  - Pack thermal gradient (dT_pack = Tmax - Tmin) and per-sensor heating rate (dT/dt)
  - Weakest-cell isolation and ranking
  - Coulomb throughput (Q_acc Ah) and energy (Wh)
  - Per-cell active balancing duty cycle (BAL_STAT tracking)
  - Cycle-level Health Indicator (HI) summary compatible with HybridSoHTCN
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uav_battery_ivhm.daq_reader import DAQFrame


@dataclass
class ExtractedFeatures:
    """Real-time cell-to-pack metrics derived from a single DAQFrame."""

    timestamp_s: float
    n_cells: int
    v_min_v: float
    v_max_v: float
    v_mean_v: float
    dv_imbalance_mv: float
    dv_jump_mv: float
    weakest_cell_idx: int
    weakest_cell_id: str
    cell_deltas_mv: list[float]

    t_min_c: float
    t_max_c: float
    t_avg_c: float
    dt_pack_c: float
    tfet_c: float
    tfet_above_cell_c: float
    dt_dt_c_per_min_per_sensor: list[float]
    max_dt_dt_c_per_min: float

    rdc_per_cell_ohm: list[float]
    rdc_mean_ohm: float
    rdc_max_ohm: float
    rdc_growth_pct_per_cell: list[float]
    rdc_max_growth_pct: float
    rdc_step_updated: bool

    q_acc_ah: float
    energy_wh: float
    vpack_vload_diff_v: float
    bal_duty_cycle_pct: list[float]
    bal_excess_pct: list[float]
    active_balancing_cells: list[str]
    is_charging: bool
    is_resting: bool
    cycle_hi_vector: dict[str, float] = field(default_factory=dict)


class FeatureExtractor:
    """Stateful O(N_cells) online feature extractor for UAV battery DAQ streams."""

    def __init__(
        self,
        baseline_rdc_ohm: float = 0.085,
        dcir_min_step_a: float = 0.5,
        dcir_min_ohm: float = 0.005,
        dcir_max_ohm: float = 2.0,
        dcir_ema_alpha: float = 0.30,
        bal_duty_window_frames: int = 200,
        rest_current_threshold_a: float = 0.25,
    ) -> None:
        self.baseline_rdc_ohm = float(baseline_rdc_ohm)
        self.dcir_min_step_a = float(dcir_min_step_a)
        self.dcir_min_ohm = float(dcir_min_ohm)
        self.dcir_max_ohm = float(dcir_max_ohm)
        self.dcir_ema_alpha = float(dcir_ema_alpha)
        self.bal_duty_window_frames = int(bal_duty_window_frames)
        self.rest_current_threshold_a = float(rest_current_threshold_a)

        self._prev_raw_vc: np.ndarray | None = None
        self._prev_raw_i: float | None = None
        self._prev_dv_mv: float | None = None
        self._temp_history: deque[tuple[float, np.ndarray]] = deque(maxlen=64)
        self._rdc_cells: np.ndarray | None = None
        self._bal_history: deque[int] = deque(maxlen=self.bal_duty_window_frames)

        # Cycle accumulators for Hybrid SoH NN HI extraction
        self._cycle_idx: int = 1
        self._cycle_start_ts: float | None = None
        self._cycle_start_v: float | None = None
        self._cycle_t_start: float | None = None
        self._cycle_t_sum: float = 0.0
        self._cycle_i_sum: float = 0.0
        self._cycle_n: int = 0
        self._q_acc_ah: float = 0.0
        self._energy_wh: float = 0.0
        self._cc_charge_s: float = 0.0
        self._cv_charge_s: float = 0.0

    def reset(self) -> None:
        self._prev_raw_vc = None
        self._prev_raw_i = None
        self._prev_dv_mv = None
        self._temp_history.clear()
        self._rdc_cells = None
        self._bal_history.clear()
        self.reset_cycle_accumulators(1)

    def reset_cycle_accumulators(self, cycle_idx: int) -> None:
        self._cycle_idx = int(cycle_idx)
        self._cycle_start_ts = None
        self._cycle_start_v = None
        self._cycle_t_start = None
        self._cycle_t_sum = 0.0
        self._cycle_i_sum = 0.0
        self._cycle_n = 0
        self._q_acc_ah = 0.0
        self._energy_wh = 0.0
        self._cc_charge_s = 0.0
        self._cv_charge_s = 0.0

    def step(self, frame: DAQFrame) -> ExtractedFeatures:
        vc = np.asarray(frame.cell_voltages_v, dtype=float)
        raw_vc = np.asarray(frame.raw_cell_voltages_v or frame.cell_voltages_v, dtype=float)
        tc = np.asarray(frame.cell_temps_c, dtype=float)
        n_cells = len(vc)

        if self._rdc_cells is None or len(self._rdc_cells) != n_cells:
            self._rdc_cells = np.full(n_cells, self.baseline_rdc_ohm, dtype=float)

        if frame.cycle_idx != self._cycle_idx:
            self.reset_cycle_accumulators(frame.cycle_idx)

        # 1. Voltage & imbalance metrics
        v_min = float(np.min(vc))
        v_max = float(np.max(vc))
        v_mean = float(np.mean(vc))
        dv_mv = (v_max - v_min) * 1000.0
        dv_jump_mv = (dv_mv - self._prev_dv_mv) if self._prev_dv_mv is not None else 0.0
        self._prev_dv_mv = dv_mv

        weakest_idx = int(np.argmin(vc))
        weakest_id = f"C{weakest_idx + 1}"
        cell_deltas_mv = [round(float((v - v_mean) * 1000.0), 2) for v in vc]

        # 2. Online DCIR (Rdc = dV / dI) on throttle step transitions
        raw_i = float(frame.raw_pack_current_a if frame.raw_cell_voltages_v else frame.pack_current_a)
        rdc_step_updated = False
        if self._prev_raw_i is not None and self._prev_raw_vc is not None and len(self._prev_raw_vc) == n_cells:
            di = raw_i - self._prev_raw_i
            if abs(di) >= self.dcir_min_step_a:
                dv_step = np.abs(raw_vc - self._prev_raw_vc)
                rdc_inst = dv_step / abs(di)
                valid_mask = (rdc_inst >= self.dcir_min_ohm) & (rdc_inst <= self.dcir_max_ohm)
                if np.any(valid_mask):
                    a = self.dcir_ema_alpha
                    self._rdc_cells[valid_mask] = (
                        a * rdc_inst[valid_mask] + (1.0 - a) * self._rdc_cells[valid_mask]
                    )
                    rdc_step_updated = True

        self._prev_raw_vc = raw_vc.copy()
        self._prev_raw_i = raw_i

        rdc_list = [round(float(r), 5) for r in self._rdc_cells]
        rdc_mean = float(np.mean(self._rdc_cells))
        rdc_max = float(np.max(self._rdc_cells))
        rdc_growth_pct = [
            round(float(((r / max(self.baseline_rdc_ohm, 1e-4)) - 1.0) * 100.0), 2)
            for r in self._rdc_cells
        ]
        rdc_max_growth_pct = max(rdc_growth_pct) if rdc_growth_pct else 0.0

        # 3. Thermal spread & dT/dt (degC/min over >= 1.0s baseline to reject high-rate ADC jitter)
        t_min = float(np.min(tc))
        t_max = float(np.max(tc))
        t_avg = float(np.mean(tc))
        dt_pack = t_max - t_min
        tfet_above = float(frame.fet_temp_c) - t_max

        dt_s = max(float(frame.dt_s), 1e-3)
        self._temp_history.append((frame.timestamp_s, tc.copy()))
        ref_entry = None
        for ts_old, tc_old in self._temp_history:
            if len(tc_old) == len(tc):
                ref_entry = (ts_old, tc_old)
                if (frame.timestamp_s - ts_old) >= 1.0:
                    break
        if ref_entry is not None and (frame.timestamp_s - ref_entry[0]) >= 0.5:
            span_s = frame.timestamp_s - ref_entry[0]
            dt_rates = ((tc - ref_entry[1]) / span_s) * 60.0
            dt_rate_list = [round(float(x), 3) for x in dt_rates]
        else:
            dt_rate_list = [0.0] * len(tc)
        max_dt_rate = max(dt_rate_list) if dt_rate_list else 0.0

        # 4. Coulomb throughput, energy & cycle HI stats
        i_pack = float(frame.pack_current_a)
        is_charging = i_pack < -self.rest_current_threshold_a
        is_resting = abs(i_pack) <= self.rest_current_threshold_a

        if self._cycle_start_ts is None:
            self._cycle_start_ts = frame.timestamp_s
            self._cycle_start_v = v_mean
            self._cycle_t_start = t_avg

        if i_pack > self.rest_current_threshold_a:
            self._q_acc_ah += (i_pack * dt_s) / 3600.0
            self._energy_wh += (frame.pack_voltage_v * i_pack * dt_s) / 3600.0
        elif is_charging:
            if v_max < 4.18:
                self._cc_charge_s += dt_s
            else:
                self._cv_charge_s += dt_s

        self._cycle_t_sum += t_avg
        self._cycle_i_sum += abs(i_pack)
        self._cycle_n += 1

        elapsed_s = max(frame.timestamp_s - (self._cycle_start_ts or frame.timestamp_s), dt_s)
        v_drop_slope = max(0.0, ((self._cycle_start_v or v_mean) - v_mean) / elapsed_s)
        temp_rise = max(0.0, t_avg - (self._cycle_t_start or t_avg))

        # 5. Stack vs Load difference
        vpack_vload_diff = (
            abs(float(frame.pack_voltage_v) - float(frame.load_voltage_v))
            if frame.load_voltage_v is not None
            else 0.0
        )

        # 6. Balancing duty cycle per cell
        self._bal_history.append(int(frame.bal_stat_mask))
        hist_len = max(len(self._bal_history), 1)
        bal_duty_pct: list[float] = []
        active_bal_cells: list[str] = []
        for idx in range(n_cells):
            bit = 1 << idx
            cnt = sum(1 for m in self._bal_history if (m & bit) != 0)
            bal_duty_pct.append(round(100.0 * cnt / hist_len, 2))
            if (frame.bal_stat_mask & bit) != 0:
                active_bal_cells.append(f"C{idx + 1}")
        mean_bal_duty = sum(bal_duty_pct) / max(len(bal_duty_pct), 1)
        bal_excess_pct = [round(d - mean_bal_duty, 2) for d in bal_duty_pct]

        # 7. Hybrid SoH NN 12-feature vector (scaled to single-cell NASA HI feature domain)
        cycle_hi = {
            "rdc_ohm": round(rdc_max, 5),
            "cc_charge_duration_s": round(self._cc_charge_s if self._cc_charge_s > 0 else 1800.0, 2),
            "cv_charge_duration_s": round(self._cv_charge_s if self._cv_charge_s > 0 else 1200.0, 2),
            "voltage_drop_slope_V_per_s": round(v_drop_slope, 6),
            "temp_rise_degC": round(temp_rise, 3),
            "discharge_duration_s": round(elapsed_s, 2),
            "mean_discharge_current_A": round(self._cycle_i_sum / max(self._cycle_n, 1), 4),
            "ambient_temperature": round(float(frame.ambient_temp_c), 2),
            "start_voltage_V": round(float(self._cycle_start_v or v_mean), 4),
            "end_voltage_V": round(v_min, 4),
            "mean_temp_degC": round(self._cycle_t_sum / max(self._cycle_n, 1), 3),
            "total_energy_Wh": round(self._energy_wh / max(n_cells, 1), 4),
        }

        return ExtractedFeatures(
            timestamp_s=frame.timestamp_s,
            n_cells=n_cells,
            v_min_v=round(v_min, 5),
            v_max_v=round(v_max, 5),
            v_mean_v=round(v_mean, 5),
            dv_imbalance_mv=round(dv_mv, 2),
            dv_jump_mv=round(dv_jump_mv, 2),
            weakest_cell_idx=weakest_idx,
            weakest_cell_id=weakest_id,
            cell_deltas_mv=cell_deltas_mv,
            t_min_c=round(t_min, 2),
            t_max_c=round(t_max, 2),
            t_avg_c=round(t_avg, 2),
            dt_pack_c=round(dt_pack, 2),
            tfet_c=round(float(frame.fet_temp_c), 2),
            tfet_above_cell_c=round(tfet_above, 2),
            dt_dt_c_per_min_per_sensor=dt_rate_list,
            max_dt_dt_c_per_min=round(max_dt_rate, 3),
            rdc_per_cell_ohm=rdc_list,
            rdc_mean_ohm=round(rdc_mean, 5),
            rdc_max_ohm=round(rdc_max, 5),
            rdc_growth_pct_per_cell=rdc_growth_pct,
            rdc_max_growth_pct=round(rdc_max_growth_pct, 2),
            rdc_step_updated=rdc_step_updated,
            q_acc_ah=round(self._q_acc_ah, 5),
            energy_wh=round(self._energy_wh, 4),
            vpack_vload_diff_v=round(vpack_vload_diff, 4),
            bal_duty_cycle_pct=bal_duty_pct,
            bal_excess_pct=bal_excess_pct,
            active_balancing_cells=active_bal_cells,
            is_charging=is_charging,
            is_resting=is_resting,
            cycle_hi_vector=cycle_hi,
        )
