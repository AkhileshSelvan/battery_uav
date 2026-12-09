"""Sequential Monte Carlo Particle Filter for RUL Prognostics (95% Confidence Bounds)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _regime_from_temp(temp_c: float | None) -> str:
    if temp_c is None or np.isnan(temp_c):
        return "room"
    t = float(temp_c)
    if t <= 10.0:
        return "cold"
    if t >= 35.0:
        return "hot"
    return "room"


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


class ParticleFilterRUL:
    """Bayesian Particle Filter (500-1,000 particles) for cycle-level RUL + 95% CI."""

    def __init__(
        self,
        priors: dict[str, Any],
        regime: str = "room",
        n_particles: int = 800,
        seed: int = 42,
    ) -> None:
        if not (500 <= int(n_particles) <= 1000):
            raise ValueError(f"n_particles must be in [500, 1000], got {n_particles}")
        self.priors = priors
        self.regime = regime if regime in priors.get("regimes", {}) else "global"
        self.n_particles = int(n_particles)
        self.seed = int(seed)
        self._init_particles()

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        regime: str = "room",
        n_particles: int = 800,
        seed: int = 42,
    ) -> "ParticleFilterRUL":
        with open(Path(path), "r", encoding="utf-8") as fh:
            priors = json.load(fh)
        return cls(priors=priors, regime=regime, n_particles=n_particles, seed=seed)

    def _init_particles(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        reg_p = self.priors["regimes"][self.regime]
        self.c_knee = float(self.priors.get("c_knee", 0.25))
        self.sigma_q_obs = float(self.priors.get("sigma_q_obs", 0.022))
        self.sigma_r_obs = float(self.priors.get("sigma_r_obs", 0.08))
        self.sigma_q_proc = float(self.priors.get("sigma_q_proc", 0.0045))
        self.sigma_r_proc = float(self.priors.get("sigma_r_proc", 0.012))

        log_a_mu = float(reg_p.get("log_a_mean", np.log(max(reg_p["a_pow_mean"], 2e-4))))
        log_a_sd = float(np.clip(reg_p.get("log_a_std", 0.90), 0.60, 1.35))
        b_mu = float(reg_p["b_pow_mean"])
        b_sd = float(np.clip(reg_p["b_pow_std"], 0.10, 0.25))
        corr_ab = float(np.clip(reg_p.get("corr_log_a_b", -0.65), -0.90, 0.20))

        mean_2d = np.array([log_a_mu, b_mu], dtype=float)
        cov_2d = np.array([
            [log_a_sd ** 2, corr_ab * log_a_sd * b_sd],
            [corr_ab * log_a_sd * b_sd, b_sd ** 2],
        ])
        samples_2d = self.rng.multivariate_normal(mean_2d, cov_2d, size=self.n_particles)
        self.a_p = np.clip(np.exp(samples_2d[:, 0]), 5e-5, 0.15)
        self.b_p = np.clip(samples_2d[:, 1], 0.55, 1.45)

        lam_mu = float(max(reg_p.get("lambda_r_mean", 0.002), 5e-4))
        lam_sd = float(max(reg_p.get("lambda_r_std", 0.0015), 5e-4))
        self.lam_r_p = np.clip(self.rng.normal(lam_mu, lam_sd, self.n_particles), 1e-4, 0.03)

        self.q_p = np.ones(self.n_particles, dtype=float)
        self.r_p = np.ones(self.n_particles, dtype=float)
        self.w = np.full(self.n_particles, 1.0 / self.n_particles, dtype=float)
        self.current_cycle = 0
        self.last_soh_pct = 100.0
        self._cached_projection: dict[str, Any] | None = None

    def reset(self, regime: str | None = None) -> None:
        if regime is not None and regime in self.priors.get("regimes", {}):
            self.regime = regime
        self._init_particles()

    def update(
        self,
        cycle_idx: int,
        observed_soh_pct: float,
        observed_resistance_ratio: float | None = None,
    ) -> None:
        k = max(int(cycle_idx), 1)
        dk = max(1, k - self.current_cycle) if self.current_cycle > 0 else k
        q_obs = float(np.clip(observed_soh_pct / 100.0, 0.2, 1.1))
        self.last_soh_pct = float(observed_soh_pct)

        k_prev = np.full(self.n_particles, max(self.current_cycle, 0), dtype=float)
        k_now = k_prev + dk

        dfade = self.a_p * (np.power(np.maximum(k_now, 1.0), self.b_p) - np.power(np.maximum(k_prev, 0.0), self.b_p))
        r_next = np.clip(self.r_p * np.exp(self.lam_r_p * dk) + self.rng.normal(0.0, self.sigma_r_proc * np.sqrt(dk), self.n_particles), 0.8, 6.0)
        knee_mult = 1.0 + self.c_knee * np.maximum(r_next - 1.0, 0.0)
        q_next = np.clip(self.q_p - dfade * knee_mult + self.rng.normal(0.0, self.sigma_q_proc * np.sqrt(dk), self.n_particles), 0.2, 1.08)

        self.q_p = q_next
        self.r_p = r_next
        self.current_cycle = k

        log_lik = -0.5 * ((q_obs - self.q_p) / self.sigma_q_obs) ** 2
        if observed_resistance_ratio is not None and np.isfinite(observed_resistance_ratio):
            r_obs = float(np.clip(observed_resistance_ratio, 0.7, 5.0))
            log_lik = log_lik - 0.5 * ((r_obs - self.r_p) / self.sigma_r_obs) ** 2

        log_w = np.log(np.maximum(self.w, 1e-300)) + log_lik
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        self.w = w / np.sum(w)

        ess = 1.0 / np.sum(self.w ** 2)
        if ess < 0.55 * self.n_particles:
            idx = _systematic_resample(self.w, self.rng)
            self.a_p = np.clip(self.a_p[idx] * np.exp(self.rng.normal(0.0, 0.03, self.n_particles)), 5e-5, 0.18)
            self.b_p = np.clip(self.b_p[idx] + self.rng.normal(0.0, 0.015, self.n_particles), 0.55, 1.45)
            self.lam_r_p = np.clip(self.lam_r_p[idx] + self.rng.normal(0.0, 2e-4, self.n_particles), 1e-4, 0.035)
            self.q_p = np.clip(self.q_p[idx] + self.rng.normal(0.0, 0.002, self.n_particles), 0.2, 1.08)
            self.r_p = np.clip(self.r_p[idx] + self.rng.normal(0.0, 0.005, self.n_particles), 0.8, 6.0)
            self.w = np.full(self.n_particles, 1.0 / self.n_particles, dtype=float)

        self._cached_projection = None

    def predict_rul(
        self,
        eol_soh_pct: float = 80.0,
        max_horizon_cycles: int = 300,
    ) -> dict[str, Any]:
        if self._cached_projection is not None:
            return self._cached_projection

        q_eol = float(eol_soh_pct) / 100.0
        k0 = max(self.current_cycle, 1)

        if float(np.average(self.q_p, weights=self.w)) <= q_eol:
            proj = {
                "current_cycle": k0,
                "eol_threshold_pct": float(eol_soh_pct),
                "rul_median_cycles": 0.0,
                "rul_mean_cycles": 0.0,
                "rul_lower_95_cycles": 0.0,
                "rul_upper_95_cycles": 0.0,
                "rul_lower_p05_cycles": 0.0,
                "rul_upper_p95_cycles": 0.0,
                "estimated_soh_pct": round(float(np.average(self.q_p, weights=self.w) * 100.0), 2),
                "n_particles": self.n_particles,
                "regime": self.regime,
            }
            self._cached_projection = proj
            return proj

        # Vectorized forward rollout across all particles and horizon steps
        steps = np.arange(1, max_horizon_cycles + 1, dtype=float)[None, :]  # (1, H)
        k_future = k0 + steps
        k0_pow = np.power(float(k0), self.b_p)[:, None]
        dfade_cum = self.a_p[:, None] * (np.power(k_future, self.b_p[:, None]) - k0_pow)
        r_future = self.r_p[:, None] * np.exp(self.lam_r_p[:, None] * steps)
        knee_mult = 1.0 + self.c_knee * np.maximum(0.5 * (r_future + self.r_p[:, None]) - 1.0, 0.0)
        q_future = self.q_p[:, None] - dfade_cum * knee_mult

        crossed = q_future <= q_eol
        has_crossed = np.any(crossed, axis=1)
        first_cross = np.argmax(crossed, axis=1) + 1
        rul_particles = np.where(has_crossed, first_cross.astype(float), float(max_horizon_cycles))

        order = np.argsort(rul_particles)
        r_sorted = rul_particles[order]
        w_cum = np.cumsum(self.w[order])

        q025 = float(np.interp(0.025, w_cum, r_sorted))
        q05 = float(np.interp(0.05, w_cum, r_sorted))
        q50 = float(np.interp(0.50, w_cum, r_sorted))
        q95 = float(np.interp(0.95, w_cum, r_sorted))
        q975 = float(np.interp(0.975, w_cum, r_sorted))
        mean_rul = float(np.average(rul_particles, weights=self.w))

        proj = {
            "current_cycle": k0,
            "eol_threshold_pct": float(eol_soh_pct),
            "rul_median_cycles": round(q50, 1),
            "rul_mean_cycles": round(mean_rul, 1),
            "rul_lower_95_cycles": round(q025, 1),
            "rul_upper_95_cycles": round(q975, 1),
            "rul_lower_p05_cycles": round(q05, 1),
            "rul_upper_p95_cycles": round(q95, 1),
            "estimated_soh_pct": round(float(np.average(self.q_p, weights=self.w) * 100.0), 2),
            "n_particles": self.n_particles,
            "regime": self.regime,
        }
        self._cached_projection = proj
        return proj
