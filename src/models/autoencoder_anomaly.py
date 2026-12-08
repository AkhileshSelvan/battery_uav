"""Unsupervised Multi-Sensor Autoencoder for Battery Anomaly Detection & XAI Attribution.

Trained strictly on healthy early-life cycles from NASA PCoE (and optional CALCE/Oxford)
without any fault labels. Sets the anomaly threshold at the 99th percentile (p99) of
healthy reconstruction MSE. At runtime, identifies both the faulty cell (in a pack) and
the sensor channel with the highest reconstruction error for Explainable AI (XAI).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.config import load_config, resolve_path


WINDOW_LEN = 16
AE_CHANNELS = [
    "voltage_V",
    "current_A",
    "temp_degC",
    "temp_above_ambient_degC",
    "dv_dt_V_per_s",
    "dT_dt_degC_per_s",
]


class MultiSensorAutoencoder(nn.Module):
    """1D-Conv + Latent Bottleneck Autoencoder for (B, C=6, T=16) sensor windows."""

    def __init__(self, n_channels: int = 6, window_len: int = 16, latent_dim: int = 16) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.window_len = window_len
        half_len = window_len // 2

        self.encoder_conv = nn.Sequential(
            nn.Conv1d(n_channels, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 8, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.encoder_fc = nn.Sequential(
            nn.Linear(8 * half_len, latent_dim),
            nn.GELU(),
        )
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 8 * half_len),
            nn.GELU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(8, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(16, n_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> transpose to (B, C, T)
        xc = x.transpose(1, 2)
        z = self.encoder_conv(xc)
        b, c, t_half = z.shape
        latent = self.encoder_fc(z.reshape(b, c * t_half))
        dec = self.decoder_fc(latent).reshape(b, c, t_half)
        rec = self.decoder_conv(dec)
        return rec.transpose(1, 2)


def extract_window_channels(df_or_dict: pd.DataFrame | dict[str, Any]) -> np.ndarray:
    """Convert raw telemetry samples into (N, 6) channel array matching AE_CHANNELS."""
    if isinstance(df_or_dict, dict):
        df = pd.DataFrame(df_or_dict)
    else:
        df = df_or_dict

    t = df["Time"].to_numpy(dtype=float) if "Time" in df.columns else np.arange(len(df), dtype=float) * 10.0
    v = df["Voltage_measured"].to_numpy(dtype=float)
    i_a = df["Current_measured"].to_numpy(dtype=float)
    temp = df["Temperature_measured"].to_numpy(dtype=float)
    amb = (
        df["ambient_temperature"].to_numpy(dtype=float)
        if "ambient_temperature" in df.columns
        else np.full(len(df), float(temp[0]), dtype=float)
    )
    dt = np.diff(t, prepend=t[0])
    dt = np.where(dt <= 0.5, 1.0, dt)
    dv_dt = np.diff(v, prepend=v[0]) / dt
    dtemp_dt = np.diff(temp, prepend=temp[0]) / dt

    mat = np.column_stack([
        v,
        i_a,
        temp,
        temp - amb,
        np.clip(dv_dt, -0.5, 0.5),
        np.clip(dtemp_dt, -0.5, 0.5),
    ])
    return mat.astype(np.float32)


def _slice_windows(mat: np.ndarray, window_len: int = WINDOW_LEN, stride: int = 8) -> np.ndarray:
    if len(mat) < window_len:
        pad = np.repeat(mat[-1:], window_len - len(mat), axis=0)
        return np.vstack([mat, pad])[None, ...]
    wins = [mat[s : s + window_len] for s in range(0, len(mat) - window_len + 1, stride)]
    return np.asarray(wins, dtype=np.float32)


def _regime_label(temp_c: float | None) -> str:
    if temp_c is None or np.isnan(temp_c):
        return "room"
    t = float(temp_c)
    if t <= 10.0:
        return "cold"
    if t >= 35.0:
        return "hot"
    return "room"


def _collect_healthy_early_life_windows(
    ts_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    split: str = "dev",
    window_len: int = WINDOW_LEN,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Collect multi-sensor windows ONLY from healthy early-life cycles (SoH >= 90%, cycle <= 25)."""
    healthy_cycles = cycles_df[
        (cycles_df["split"] == split)
        & cycles_df["is_clean_cycle"]
        & (~cycles_df["is_crashed_cohort"])
        & (~cycles_df["has_voltage_excursion"])
        & (cycles_df["soh_initial_pct"] >= 90.0)
        & (cycles_df["cycle_idx"] >= 2)
        & (cycles_df["cycle_idx"] <= 25)
    ][["battery_id", "cycle_idx", "ambient_temperature"]].drop_duplicates()

    merged = ts_df.merge(
        healthy_cycles[["battery_id", "cycle_idx"]],
        on=["battery_id", "cycle_idx"],
        how="inner",
    )

    all_wins: list[np.ndarray] = []
    win_bats: list[str] = []
    win_regs: list[str] = []
    for (bid, _), grp in merged.sort_values(["battery_id", "cycle_idx", "Time"]).groupby(["battery_id", "cycle_idx"]):
        if len(grp) < window_len:
            continue
        mat = extract_window_channels(grp)
        wins = _slice_windows(mat, window_len=window_len, stride=8)
        reg = _regime_label(float(grp["ambient_temperature"].iloc[0]))
        all_wins.append(wins)
        win_bats.extend([str(bid)] * len(wins))
        win_regs.extend([reg] * len(wins))

    if not all_wins:
        raise RuntimeError("No healthy early-life windows found for Autoencoder training.")
    return np.concatenate(all_wins, axis=0), win_bats, win_regs


def _fit_ae(
    X_train: np.ndarray,
    epochs: int = 50,
    lr: float = 2e-3,
    batch_size: int = 128,
    seed: int = 42,
    latent_dim: int = 8,
) -> MultiSensorAutoencoder:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiSensorAutoencoder(n_channels=X_train.shape[-1], window_len=X_train.shape[1], latent_dim=latent_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X_train))
    loader = DataLoader(ds, batch_size=min(batch_size, max(16, len(ds))), shuffle=True)

    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad()
            rec = model(xb)
            loss = loss_fn(rec, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def train_autoencoder_anomaly(
    window_len: int = WINDOW_LEN,
    epochs: int = 50,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Train unsupervised Autoencoder on healthy early-life cycles and set 99th percentile MSE threshold."""
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    out_path = output_path or resolve_path(cfg.get("paths", {}).get("autoencoder_path", "artifacts/models/autoencoder_anomaly.pt"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ts_df = pd.read_parquet(proc_dir / "nasa_discharge_timeseries.parquet")
    cycles_df = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")

    raw_dev_wins, dev_bats, dev_regs = _collect_healthy_early_life_windows(ts_df, cycles_df, split="dev", window_len=window_len)
    raw_test_wins, _, test_regs = _collect_healthy_early_life_windows(ts_df, cycles_df, split="test", window_len=window_len)

    # Stratified healthy window split (80% fit / 20% calibration) across all dev regimes so p99 is unbiased
    rng = np.random.default_rng(seed)
    unique_dev = sorted(set(dev_bats))
    cal_mask = np.zeros(len(raw_dev_wins), dtype=bool)
    for bid in unique_dev:
        idx = np.where(np.asarray(dev_bats) == bid)[0]
        n_c = max(1, int(round(0.20 * len(idx))))
        chosen = rng.choice(idx, size=n_c, replace=False)
        cal_mask[chosen] = True
    fit_mask = ~cal_mask

    fit_wins = raw_dev_wins[fit_mask]
    cal_wins = raw_dev_wins[cal_mask]
    cal_regs = np.asarray(dev_regs)[cal_mask]

    # Per-channel mean & std on healthy fit windows only
    mu = fit_wins.mean(axis=(0, 1))
    sd = fit_wins.std(axis=(0, 1))
    sd = np.where(sd < 1e-5, 1.0, sd)

    X_fit = ((fit_wins - mu) / sd).astype(np.float32)
    X_cal = ((cal_wins - mu) / sd).astype(np.float32)
    X_dev_all = ((raw_dev_wins - mu) / sd).astype(np.float32)
    X_test_healthy = ((raw_test_wins - mu) / sd).astype(np.float32)

    latent_dim = 8
    # Calibrate unbiased p99 threshold on held-out healthy dev windows (global + per ambient regime)
    cal_model = _fit_ae(X_fit, epochs=35, seed=seed, latent_dim=latent_dim)
    with torch.no_grad():
        rec_cal = cal_model(torch.from_numpy(X_cal)).numpy()
    cal_sq_err = (rec_cal - X_cal) ** 2  # (N, T, C)
    cal_win_mse = cal_sq_err.mean(axis=(1, 2))
    threshold_mse_p99 = float(np.percentile(cal_win_mse, 99.0))
    regime_thresholds_p99 = {"global": round(threshold_mse_p99, 6)}
    for reg_name in ("cold", "room", "hot"):
        rm = cal_regs == reg_name
        if np.sum(rm) >= 25:
            regime_thresholds_p99[reg_name] = round(float(np.percentile(cal_win_mse[rm], 99.0)), 6)
        else:
            regime_thresholds_p99[reg_name] = round(threshold_mse_p99, 6)
    channel_healthy_mean_mse = cal_sq_err.mean(axis=(0, 1)).tolist()

    # Train final production Autoencoder on ALL healthy early-life dev windows
    final_model = _fit_ae(X_dev_all, epochs=epochs, seed=seed, latent_dim=latent_dim)
    with torch.no_grad():
        rec_test = final_model(torch.from_numpy(X_test_healthy)).numpy()
    test_win_mse = ((rec_test - X_test_healthy) ** 2).mean(axis=(1, 2))
    test_thrs = np.asarray([regime_thresholds_p99.get(r, threshold_mse_p99) for r in test_regs], dtype=float)
    test_healthy_fpr = float(np.mean(test_win_mse > test_thrs))

    checkpoint = {
        "model_class": "MultiSensorAutoencoder",
        "dataset_source": "nasa_pcoe_healthy_early_life",
        "channels": AE_CHANNELS,
        "window_len": int(window_len),
        "latent_dim": latent_dim,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "threshold_percentile": 99.0,
        "threshold_mse_p99": round(threshold_mse_p99, 6),
        "regime_thresholds_p99": regime_thresholds_p99,
        "channel_healthy_mean_mse": [round(float(x), 6) for x in channel_healthy_mean_mse],
        "state_dict": final_model.state_dict(),
        "calibration_stats": {
            "n_dev_healthy_windows": int(len(X_dev_all)),
            "n_dev_cells": int(len(unique_dev)),
            "n_cal_windows": int(len(X_cal)),
            "cal_mse_median": round(float(np.median(cal_win_mse)), 6),
            "cal_mse_p99": round(threshold_mse_p99, 6),
            "regime_thresholds_p99": regime_thresholds_p99,
            "test_healthy_windows": int(len(X_test_healthy)),
            "test_healthy_fpr_at_p99": round(test_healthy_fpr, 4),
        },
    }
    torch.save(checkpoint, out_path)
    print(
        f"[Autoencoder] Saved {out_path.name} | Healthy dev windows={len(X_dev_all)} ({len(unique_dev)} cells) | "
        f"p99 threshold={threshold_mse_p99:.5f} | Held-out healthy FPR={test_healthy_fpr*100:.2f}%"
    )
    return checkpoint


class AutoencoderAnomalyDetector:
    """Runtime Unsupervised Autoencoder with XAI Channel & Cell Attribution."""

    def __init__(self, checkpoint_path: Path | None = None) -> None:
        cfg = load_config()
        p = checkpoint_path or resolve_path(cfg.get("paths", {}).get("autoencoder_path", "artifacts/models/autoencoder_anomaly.pt"))
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        self.channels: list[str] = list(ckpt["channels"])
        self.window_len: int = int(ckpt["window_len"])
        self.mu = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        self.sd = np.asarray(ckpt["scaler_std"], dtype=np.float32)
        self.threshold_mse: float = float(ckpt["threshold_mse_p99"])
        self.regime_thresholds: dict[str, float] = dict(ckpt.get("regime_thresholds_p99", {"global": self.threshold_mse}))
        self.channel_baseline_mse = np.asarray(ckpt["channel_healthy_mean_mse"], dtype=np.float32)
        self.model = MultiSensorAutoencoder(
            n_channels=len(self.channels),
            window_len=self.window_len,
            latent_dim=int(ckpt.get("latent_dim", 16)),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def score_telemetry(self, df_or_dict: pd.DataFrame | dict[str, Any]) -> dict[str, Any]:
        """Score a telemetry trajectory or window and return reconstruction MSE + XAI channel attribution."""
        amb_temp = None
        if isinstance(df_or_dict, pd.DataFrame) and "ambient_temperature" in df_or_dict.columns:
            amb_temp = float(df_or_dict["ambient_temperature"].iloc[0])
        elif isinstance(df_or_dict, dict) and "ambient_temperature" in df_or_dict:
            amb_temp = float(np.mean(df_or_dict["ambient_temperature"]))
        active_thr = float(self.regime_thresholds.get(_regime_label(amb_temp), self.threshold_mse)) if amb_temp is not None else self.threshold_mse

        mat = extract_window_channels(df_or_dict)
        wins = _slice_windows(mat, window_len=self.window_len, stride=max(1, self.window_len // 2))
        X_norm = ((wins - self.mu) / self.sd).astype(np.float32)

        with torch.no_grad():
            rec = self.model(torch.from_numpy(X_norm)).numpy()

        sq_err = (rec - X_norm) ** 2  # (W, T, C)
        win_mses = sq_err.mean(axis=(1, 2))
        worst_idx = int(np.argmax(win_mses))
        max_mse = float(win_mses[worst_idx])
        mean_mse = float(np.mean(win_mses))

        # Channel error breakdown on the highest-error window
        chan_mse = sq_err[worst_idx].mean(axis=0)  # (C,)
        chan_ratios = chan_mse / np.maximum(self.channel_baseline_mse, 1e-3)

        # Rank by raw MSE, and also expose normalized excess ratio vs healthy baseline
        ranked_indices = np.argsort(-chan_mse)
        ranked_by_ratio = np.argsort(-chan_ratios)
        channel_attribution = [
            {
                "channel": self.channels[idx],
                "reconstruction_mse": round(float(chan_mse[idx]), 5),
                "excess_ratio_vs_healthy": round(float(chan_ratios[idx]), 2),
                "share_of_total_error_pct": round(float(100.0 * chan_mse[idx] / max(np.sum(chan_mse), 1e-9)), 1),
            }
            for idx in ranked_indices
        ]

        is_anomaly = bool(max_mse > active_thr)
        top_channel = self.channels[int(ranked_indices[0])]
        top_excess_channel = self.channels[int(ranked_by_ratio[0])]

        return {
            "is_anomalous": is_anomaly,
            "max_window_mse": round(max_mse, 5),
            "mean_window_mse": round(mean_mse, 5),
            "threshold_mse_p99": round(active_thr, 5),
            "anomaly_score_ratio": round(max_mse / max(active_thr, 1e-9), 3),
            "top_faulty_channel": top_channel,
            "top_excess_channel": top_excess_channel,
            "channel_attribution": channel_attribution,
            "worst_window_index": worst_idx,
            "n_windows_evaluated": int(len(wins)),
            "xai_summary": (
                f"Autoencoder reconstruction MSE ({max_mse:.4f}) exceeded 99th-percentile healthy threshold "
                f"({active_thr:.4f}); primary fault channel: {top_channel} "
                f"({channel_attribution[0]['share_of_total_error_pct']:.1f}% of window error)."
                if is_anomaly
                else f"Normal reconstruction MSE ({max_mse:.4f} <= p99 threshold {active_thr:.4f})."
            ),
        }

    def score_pack(self, cell_windows: dict[str, pd.DataFrame | dict[str, Any]]) -> dict[str, Any]:
        """Score all cells in a multi-cell pack and identify faulty cell + sensor channel for XAI."""
        per_cell: dict[str, dict[str, Any]] = {}
        for cell_id, data in cell_windows.items():
            per_cell[cell_id] = self.score_telemetry(data)

        ranked_cells = sorted(per_cell.items(), key=lambda kv: kv[1]["max_window_mse"], reverse=True)
        worst_cell_id, worst_res = ranked_cells[0]
        anomalous_cells = [cid for cid, res in ranked_cells if res["is_anomalous"]]

        return {
            "pack_anomalous": len(anomalous_cells) > 0,
            "anomalous_cells": anomalous_cells,
            "faulty_cell_id": worst_cell_id,
            "faulty_sensor_channel": worst_res["top_faulty_channel"],
            "highest_cell_mse": worst_res["max_window_mse"],
            "threshold_mse_p99": round(self.threshold_mse, 5),
            "per_cell_results": per_cell,
            "xai_summary": (
                f"Fault localized to cell {worst_cell_id}, sensor channel '{worst_res['top_faulty_channel']}' "
                f"(MSE={worst_res['max_window_mse']:.4f} vs p99={self.threshold_mse:.4f})."
                if len(anomalous_cells) > 0
                else f"All {len(per_cell)} pack cells within 99th-percentile healthy reconstruction envelope."
            ),
        }


if __name__ == "__main__":
    train_autoencoder_anomaly()
