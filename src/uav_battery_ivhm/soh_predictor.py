"""Hybrid Physics-NN State of Health (SoH) Predictor for uav_battery_ivhm.

Loads pre-trained `soh_hybrid_nn.pt` (HybridSoHTCN) and computes:
  - Capacity-based SoH (%) via causal 1D-TCN + MLP neural inference
  - Resistance-based SoH (%) from online derived DCIR (Rdc) growth
  - Combined conservative pack SoH (%)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


HYBRID_HI_FEATURES = [
    "rdc_ohm",
    "cc_charge_duration_s",
    "cv_charge_duration_s",
    "voltage_drop_slope_V_per_s",
    "temp_rise_degC",
    "discharge_duration_s",
    "mean_discharge_current_A",
    "ambient_temperature",
    "start_voltage_V",
    "end_voltage_V",
    "mean_temp_degC",
    "total_energy_Wh",
]


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (output at t depends only on <= t)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=self.pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out[:, :, : -self.pad] if self.pad > 0 else out


class HybridSoHTCN(nn.Module):
    """Lightweight Hybrid 1D-TCN + Physics-HI MLP matching soh_hybrid_nn.pt."""

    def __init__(self, n_features: int, hidden_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.tcn1 = CausalConv1d(n_features, hidden_dim, kernel_size=3, dilation=1)
        self.tcn2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.tcn_norm = nn.LayerNorm(hidden_dim)
        self.mlp_branch = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        xt = x_seq.transpose(1, 2)
        h = self.drop(self.act(self.tcn1(xt)))
        h = self.tcn2(h)
        h_last = self.tcn_norm(h[:, :, -1])

        x_curr = x_seq[:, -1, :]
        h_mlp = self.mlp_branch(x_curr)
        out = self.head(torch.cat([h_last, h_mlp], dim=-1))
        return out.squeeze(-1)


class HybridSoHPredictor:
    """Online SoH estimator combining HybridSoHTCN weights with physics-based DCIR SoH."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        baseline_rdc_ohm: float = 0.085,
        eval_interval_steps: int = 25,
    ) -> None:
        self.baseline_rdc_ohm = float(baseline_rdc_ohm)
        self.eval_interval_steps = max(1, int(eval_interval_steps))
        self.model: HybridSoHTCN | None = None
        self.feature_cols: list[str] = list(HYBRID_HI_FEATURES)
        self.seq_len: int = 5
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
            self.feature_cols = list(ckpt.get("feature_cols", HYBRID_HI_FEATURES))
            self.seq_len = int(ckpt.get("seq_len", 5))
            self.mu = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
            self.sd = np.maximum(np.asarray(ckpt["scaler_std"], dtype=np.float32), 1e-6)
            self.model = HybridSoHTCN(
                n_features=len(self.feature_cols),
                hidden_dim=int(ckpt.get("hidden_dim", 32)),
            )
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()

        self._history: deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._step_counter: int = 0
        self._last_cycle_idx: int = -1
        self._cached_nn_soh: float = 100.0

    def reset(self) -> None:
        self._history.clear()
        self._step_counter = 0
        self._last_cycle_idx = -1
        self._cached_nn_soh = 100.0

    def _run_nn_inference(self, hi_vec: np.ndarray) -> float:
        if self.model is None or self.mu is None or self.sd is None:
            return self._cached_nn_soh

        norm_row = (hi_vec - self.mu) / self.sd
        if len(self._history) == 0:
            seq = np.repeat(norm_row[None, :], self.seq_len, axis=0)
        else:
            rows = list(self._history)
            rows[-1] = norm_row
            if len(rows) < self.seq_len:
                pad = [rows[0]] * (self.seq_len - len(rows))
                seq = np.asarray(pad + rows, dtype=np.float32)
            else:
                seq = np.asarray(rows[-self.seq_len :], dtype=np.float32)

        with torch.inference_mode():
            pred = float(self.model(torch.from_numpy(seq[None, ...])).item())
        return float(np.clip(pred, 35.0, 105.0))

    def step(
        self,
        cycle_idx: int,
        cycle_hi_vector: dict[str, float],
        rdc_max_ohm: float,
        bms_soh_pct: float | None = None,
    ) -> dict[str, Any]:
        # Resistance-based SoH: 0% growth -> 100%, +100% growth -> 60% SoH (2.5x ratio => EoL)
        r_ratio = max(1.0, float(rdc_max_ohm) / max(self.baseline_rdc_ohm, 1e-4))
        soh_res = float(np.clip(100.0 - 40.0 * (r_ratio - 1.0), 30.0, 100.0))

        hi_arr = np.asarray([float(cycle_hi_vector.get(c, 0.0)) for c in self.feature_cols], dtype=np.float32)
        if self.mu is not None and self.sd is not None:
            norm_arr = (hi_arr - self.mu) / self.sd
        else:
            norm_arr = hi_arr

        cycle_changed = cycle_idx != self._last_cycle_idx
        if cycle_changed:
            self._history.append(norm_arr)
            self._last_cycle_idx = cycle_idx
        elif len(self._history) == 0:
            self._history.append(norm_arr)

        if self.model is not None and (cycle_changed or (self._step_counter % self.eval_interval_steps == 0)):
            self._cached_nn_soh = self._run_nn_inference(hi_arr)
        elif self.model is None:
            self._cached_nn_soh = soh_res

        self._step_counter += 1
        soh_cap = self._cached_nn_soh if self.model is not None else soh_res
        soh_combined = float(min(soh_cap, soh_res) if r_ratio > 1.25 else (0.65 * soh_cap + 0.35 * soh_res))
        if bms_soh_pct is not None:
            soh_bms_diff = round(soh_combined - float(bms_soh_pct), 2)
        else:
            soh_bms_diff = None

        return {
            "soh_capacity_pct": round(float(soh_cap), 2),
            "soh_resistance_pct": round(float(soh_res), 2),
            "soh_combined_pct": round(float(soh_combined), 2),
            "rdc_ratio_vs_baseline": round(float(r_ratio), 3),
            "soh_bms_diff_pct": soh_bms_diff,
            "nn_model_loaded": self.model is not None,
        }
