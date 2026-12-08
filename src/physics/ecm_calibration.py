"""2RC Equivalent Circuit Model (2RC-ECM) Physics Calibration via Nonlinear Least Squares.

Calibrates Open-Circuit Voltage OCV(SoC) and 2RC parameters (R0, R1, C1, R2, C2)
across temperature bins (0 degC, 25 degC, 45 degC) using scipy.optimize.least_squares
on NASA PCoE pulse-discharge and multi-load curves (or optional CALCE US06/FUDS CSVs).

Exports lookup tables and validation diagnostics to artifacts/models/ecm_params.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.utils.config import load_config, resolve_path


SOC_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)  # 0.00, 0.05, ..., 1.00
TEMP_BINS_C = [0.0, 25.0, 45.0]
SOC_BANDS = [
    ("low", 0.0, 0.30),
    ("mid", 0.30, 0.70),
    ("high", 0.70, 1.01),
]


OCV_KNOT_SOC = np.round(np.linspace(0.0, 1.0, 11), 2)  # 0.0, 0.1, ..., 1.0


def _ocv_from_knots(knot_params: np.ndarray) -> np.ndarray:
    """Build strictly increasing 21-point OCV(SoC) table from base voltage + 10 positive increments."""
    v0 = knot_params[0]
    deltas = np.maximum(knot_params[1:], 0.008)
    knots_v = np.concatenate([[v0], v0 + np.cumsum(deltas)])
    return np.interp(SOC_GRID, OCV_KNOT_SOC, knots_v)


def _enforce_monotone_ocv(ocv_vals: np.ndarray, v_min: float = 2.95, v_max: float = 4.21) -> np.ndarray:
    """Project OCV lookup table onto smooth strictly increasing grid for EKF observability."""
    clipped = np.clip(ocv_vals, v_min, v_max)
    mono = np.maximum.accumulate(clipped)
    for i in range(1, len(mono)):
        if mono[i] <= mono[i - 1] + 2e-3:
            mono[i] = min(v_max, mono[i - 1] + 5e-3)
    return mono


def simulate_2rc_voltage(
    t_s: np.ndarray,
    i_dis_a: np.ndarray,
    ocv_arr: np.ndarray,
    r0: float,
    r1: float,
    tau1: float,
    r2: float,
    tau2: float,
) -> np.ndarray:
    """Simulate discrete-time 2RC-ECM terminal voltage along a current trajectory.

    Sign convention: i_dis_a >= 0 during discharge, V = OCV(SoC) - I*R0 - V1 - V2.
    """
    n = len(t_s)
    v_pred = np.empty(n, dtype=float)
    v1 = 0.0
    v2 = 0.0
    v_pred[0] = ocv_arr[0] - i_dis_a[0] * r0

    for k in range(1, n):
        dt = max(float(t_s[k] - t_s[k - 1]), 1e-3)
        a1 = float(np.exp(-dt / max(tau1, 0.1)))
        a2 = float(np.exp(-dt / max(tau2, 0.5)))
        i_prev = float(i_dis_a[k - 1])
        v1 = a1 * v1 + r1 * (1.0 - a1) * i_prev
        v2 = a2 * v2 + r2 * (1.0 - a2) * i_prev
        v_pred[k] = ocv_arr[k] - float(i_dis_a[k]) * r0 - v1 - v2
    return v_pred


def _load_optional_calce_curves(calce_dir: Path, temp_c: float) -> list[dict[str, Any]]:
    """Optionally load CALCE US06/FUDS/DST CSV files if placed in data/external/calce/."""
    if not calce_dir.exists():
        return []
    curves: list[dict[str, Any]] = []
    for p in sorted(calce_dir.glob("*.csv")):
        try:
            df = pd.read_csv(p)
            cols = {c.lower(): c for c in df.columns}
            t_col = next((cols[k] for k in cols if "time" in k), None)
            v_col = next((cols[k] for k in cols if "volt" in k), None)
            i_col = next((cols[k] for k in cols if "curr" in k), None)
            if not (t_col and v_col and i_col):
                continue
            temp_val = 25.0
            for k in cols:
                if "temp" in k:
                    temp_val = float(df[cols[k]].median())
                    break
            if abs(temp_val - temp_c) > 12.0:
                continue
            t = df[t_col].to_numpy(dtype=float)
            v = df[v_col].to_numpy(dtype=float)
            i_raw = df[i_col].to_numpy(dtype=float)
            i_dis = -i_raw if np.nanmean(i_raw) < 0 else i_raw
            dt = np.diff(t, prepend=t[0])
            q_cum = np.cumsum(0.5 * (i_dis + np.roll(i_dis, 1)) * dt) / 3600.0
            q_cum[0] = 0.0
            q_tot = max(float(np.max(q_cum)), 1.5)
            soc = np.clip(1.0 - q_cum / q_tot, 0.0, 1.0)
            curves.append({
                "source": f"calce:{p.name}",
                "battery_id": p.stem,
                "cycle_idx": 1,
                "ambient_temperature": temp_val,
                "t": t,
                "v": v,
                "i_dis": i_dis,
                "soc": soc,
                "q_ref_ah": q_tot,
            })
        except Exception:
            continue
    return curves


def _extract_nasa_calibration_curves(
    ts_df: pd.DataFrame,
    temp_bin_c: float,
    split: str = "dev",
    max_curves: int = 8,
) -> list[dict[str, Any]]:
    """Select representative early-life clean NASA pulse & CC+relaxation curves for a temperature bin."""
    if temp_bin_c <= 10.0:
        t_lo, t_hi = -5.0, 12.0
        min_cap = 0.85
    elif temp_bin_c <= 32.0:
        t_lo, t_hi = 18.0, 30.0
        min_cap = 1.50
    else:
        t_lo, t_hi = 38.0, 52.0
        min_cap = 1.30

    cfg = load_config()
    test_bats = set(cfg["splits"]["test_batteries"])
    if split == "dev":
        sub = ts_df[~ts_df["battery_id"].isin(test_bats)]
    else:
        sub = ts_df[ts_df["battery_id"].isin(test_bats)]

    sub = sub[
        sub["is_clean_cycle"]
        & (sub["ambient_temperature"] >= t_lo)
        & (sub["ambient_temperature"] <= t_hi)
        & (sub["cycle_idx"] <= 20)
        & (sub["cycle_capacity_Ah"] >= min_cap)
    ].copy()

    if sub.empty:
        return []

    stats = (
        sub.groupby(["battery_id", "cycle_idx"])
        .agg(
            n=("Time", "count"),
            i_std=("Current_measured", "std"),
            n_rest=("Current_measured", lambda s: int((s.abs() < 0.05).sum())),
            cap=("cycle_capacity_Ah", "first"),
        )
        .reset_index()
    )
    stats = stats[stats["n"] >= 80].copy()
    # Balance dynamic pulsed waveforms and CC+relaxation waveforms
    stats["score"] = stats["i_std"].fillna(0.0) * 5.0 + np.minimum(stats["n_rest"], 80) * 0.15 + stats["cap"] * 2.0
    stats = stats.sort_values("score", ascending=False)

    selected_rows: list[tuple[str, int]] = []
    per_bat_count: dict[str, int] = {}
    for row in stats.itertuples(index=False):
        cnt = per_bat_count.get(row.battery_id, 0)
        if cnt >= 2:
            continue
        selected_rows.append((row.battery_id, int(row.cycle_idx)))
        per_bat_count[row.battery_id] = cnt + 1
        if len(selected_rows) >= max_curves:
            break

    curves: list[dict[str, Any]] = []
    for bid, cyc in selected_rows:
        cdf = sub[(sub["battery_id"] == bid) & (sub["cycle_idx"] == cyc)].sort_values("Time").reset_index(drop=True)
        t = cdf["Time"].to_numpy(dtype=float)
        v = cdf["Voltage_measured"].to_numpy(dtype=float)
        i_raw = cdf["Current_measured"].to_numpy(dtype=float)
        i_dis = np.maximum(-i_raw, 0.0)
        dt = np.diff(t, prepend=t[0])
        i_mid = 0.5 * (i_dis + np.roll(i_dis, 1))
        i_mid[0] = 0.0
        q_cum = np.cumsum(i_mid * dt) / 3600.0
        cap_obs = float(cdf["cycle_capacity_Ah"].iloc[0])
        # Cold 4C cells hit voltage cutoff early (~1.1-1.3 Ah) while true chemical capacity is ~1.85-1.90 Ah
        q_eff = max(cap_obs, 1.88) if temp_bin_c <= 10.0 else max(cap_obs, 1.80)
        # Anchor initial SoC when cell starts slightly below 4.20V
        v0 = float(v[0]) if i_dis[0] < 0.05 else float(v[0] + 0.06 * i_dis[0])
        soc0 = float(np.clip(0.88 + (v0 - 4.05) * (0.12 / 0.14), 0.78, 1.0)) if v0 < 4.18 else 1.0
        soc = np.clip(soc0 - q_cum / q_eff, 0.01, 1.0)
        curves.append({
            "source": "nasa_pcoe",
            "battery_id": str(bid),
            "cycle_idx": int(cyc),
            "ambient_temperature": float(cdf["ambient_temperature"].iloc[0]),
            "t": t,
            "v": v,
            "i_dis": i_dis,
            "soc": soc,
            "q_ref_ah": q_eff,
        })
    return curves


def _fit_joint_25c_ocv_and_ecm(curves_25c: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    """Jointly calibrate strictly monotonic OCV(SoC) knots and 2RC parameters at 25 degC via least_squares."""
    # Joint parameter vector: [v0, d1..d10 (10 OCV increments), r0, r1, tau1, r2, tau2]
    p0 = np.array(
        [3.22, 0.20, 0.12, 0.09, 0.08, 0.07, 0.07, 0.08, 0.08, 0.08, 0.07, 0.065, 0.025, 12.0, 0.035, 180.0],
        dtype=float,
    )
    lb = np.array(
        [3.05] + [0.02] * 10 + [0.015, 0.005, 1.5, 0.005, 60.0],
        dtype=float,
    )
    ub = np.array(
        [3.45] + [0.30] * 10 + [0.220, 0.150, 50.0, 0.200, 900.0],
        dtype=float,
    )

    def residuals(p: np.ndarray) -> np.ndarray:
        knot_p = p[:11]
        r0, r1, tau1, r2, tau2 = p[11:]
        ocv_grid = _ocv_from_knots(knot_p)
        errs = []
        for c in curves_25c:
            ocv_traj = np.interp(c["soc"], SOC_GRID, ocv_grid)
            v_sim = simulate_2rc_voltage(c["t"], c["i_dis"], ocv_traj, r0, r1, tau1, r2, tau2)
            errs.append(v_sim - c["v"])
        # Soft physical anchors: OCV(1.0) near 4.19V, OCV(0.0) near 3.22V, smooth increments
        smooth_pen = np.diff(knot_p[1:]) * 0.8
        anchor_pen = np.array([(ocv_grid[-1] - 4.19) * 8.0, (ocv_grid[0] - 3.22) * 4.0])
        errs.append(smooth_pen)
        errs.append(anchor_pen)
        return np.concatenate(errs)

    opt = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=0.03,
        max_nfev=350,
    )
    ocv_grid = _enforce_monotone_ocv(_ocv_from_knots(opt.x[:11]), v_min=2.95, v_max=4.215)
    bin_fit = _fit_bin_parameters(curves_25c, ocv_grid, temp_bin_c=25.0, allow_ocv_shift=False)
    return ocv_grid, bin_fit


def _fit_bin_parameters(
    curves: list[dict[str, Any]],
    base_ocv_grid: np.ndarray,
    temp_bin_c: float,
    allow_ocv_shift: bool = True,
) -> dict[str, Any]:
    """Fit (R0, R1, tau1, R2, tau2) and optional mild OCV shift via scipy.optimize.least_squares."""
    if not curves:
        raise ValueError(f"No calibration curves available for temperature bin {temp_bin_c} degC.")

    if temp_bin_c <= 5.0:
        p0 = np.array([0.16, 0.06, 10.0, 0.07, 180.0, 0.0, 0.0], dtype=float)
        lb = np.array([0.04, 0.008, 1.5, 0.008, 60.0, -0.06, -0.06], dtype=float)
        ub = np.array([0.35, 0.250, 50.0, 0.300, 900.0, 0.06, 0.06], dtype=float)
    elif temp_bin_c <= 30.0:
        p0 = np.array([0.065, 0.025, 12.0, 0.035, 180.0, 0.0, 0.0], dtype=float)
        lb = np.array([0.015, 0.005, 1.5, 0.005, 60.0, -0.02, -0.02], dtype=float)
        ub = np.array([0.220, 0.150, 50.0, 0.200, 900.0, 0.02, 0.02], dtype=float)
    else:
        p0 = np.array([0.045, 0.018, 10.0, 0.025, 160.0, 0.0, 0.0], dtype=float)
        lb = np.array([0.010, 0.003, 1.5, 0.004, 50.0, -0.06, -0.06], dtype=float)
        ub = np.array([0.180, 0.120, 50.0, 0.180, 900.0, 0.06, 0.06], dtype=float)

    if not allow_ocv_shift:
        lb[5:] = -1e-6
        ub[5:] = 1e-6

    def residuals(p: np.ndarray) -> np.ndarray:
        r0, r1, tau1, r2, tau2, d_v0, d_v1 = p
        ocv_adj = _enforce_monotone_ocv(base_ocv_grid + d_v0 + d_v1 * (SOC_GRID - 0.5), 2.95, 4.215)
        errs = []
        for c in curves:
            ocv_traj = np.interp(c["soc"], SOC_GRID, ocv_adj)
            v_sim = simulate_2rc_voltage(c["t"], c["i_dis"], ocv_traj, r0, r1, tau1, r2, tau2)
            errs.append(v_sim - c["v"])
        return np.concatenate(errs)

    opt = least_squares(
        residuals,
        p0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=0.03,
        max_nfev=300,
    )
    r0, r1, tau1, r2, tau2, d_v0, d_v1 = [float(x) for x in opt.x]
    c1 = tau1 / max(r1, 1e-6)
    c2 = tau2 / max(r2, 1e-6)
    ocv_table = _enforce_monotone_ocv(base_ocv_grid + d_v0 + d_v1 * (SOC_GRID - 0.5), 2.95, 4.215)

    # SoC-band refinement for R0 and R1
    soc_band_params: dict[str, dict[str, Any]] = {}
    for band_name, s_lo, s_hi in SOC_BANDS:
        def band_res(pb: np.ndarray) -> np.ndarray:
            br0, br1, bt1, br2, bt2 = pb
            errs = []
            for c in curves:
                ocv_traj = np.interp(c["soc"], SOC_GRID, ocv_table)
                v_sim = simulate_2rc_voltage(c["t"], c["i_dis"], ocv_traj, br0, br1, bt1, br2, bt2)
                mask = (c["soc"] >= s_lo) & (c["soc"] < s_hi)
                if np.any(mask):
                    errs.append((v_sim - c["v"])[mask])
            return np.concatenate(errs) if errs else np.zeros(1)

        pb0 = np.clip([r0, r1, tau1, r2, tau2], lb[:5], ub[:5])
        b_opt = least_squares(
            band_res,
            pb0,
            bounds=(lb[:5], ub[:5]),
            method="trf",
            loss="soft_l1",
            f_scale=0.03,
            max_nfev=120,
        )
        br0, br1, bt1, br2, bt2 = [float(x) for x in b_opt.x]
        soc_band_params[band_name] = {
            "soc_range": [s_lo, min(s_hi, 1.0)],
            "R0_ohm": round(br0, 6),
            "R1_ohm": round(br1, 6),
            "C1_F": round(bt1 / max(br1, 1e-6), 2),
            "tau1_s": round(bt1, 3),
            "R2_ohm": round(br2, 6),
            "C2_F": round(bt2 / max(br2, 1e-6), 2),
            "tau2_s": round(bt2, 3),
        }

    all_errs = []
    for c in curves:
        ocv_traj = np.interp(c["soc"], SOC_GRID, ocv_table)
        v_sim = simulate_2rc_voltage(c["t"], c["i_dis"], ocv_traj, r0, r1, tau1, r2, tau2)
        all_errs.append(v_sim - c["v"])
    cat_err = np.concatenate(all_errs)
    rmse_mv = float(np.sqrt(np.mean(cat_err ** 2)) * 1000.0)
    mae_mv = float(np.mean(np.abs(cat_err)) * 1000.0)

    return {
        "temp_bin_degC": float(temp_bin_c),
        "R0_ohm": round(r0, 6),
        "R1_ohm": round(r1, 6),
        "C1_F": round(c1, 2),
        "tau1_s": round(tau1, 3),
        "R2_ohm": round(r2, 6),
        "C2_F": round(c2, 2),
        "tau2_s": round(tau2, 3),
        "ocv_soc_grid": [round(float(x), 2) for x in SOC_GRID],
        "ocv_voltage_V": [round(float(x), 4) for x in ocv_table],
        "soc_bands": soc_band_params,
        "calibration_metrics": {
            "n_curves": len(curves),
            "n_samples": int(len(cat_err)),
            "batteries": sorted({c["battery_id"] for c in curves}),
            "voltage_rmse_mV": round(rmse_mv, 2),
            "voltage_mae_mV": round(mae_mv, 2),
            "optimizer_nfev": int(opt.nfev),
            "optimizer_success": bool(opt.success),
        },
    }


def calibrate_2rc_ecm(output_path: Path | None = None) -> dict[str, Any]:
    """Run full multi-temperature 2RC-ECM calibration and export ecm_params.json."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_path or resolve_path(cfg.get("paths", {}).get("ecm_params_path", "artifacts/models/ecm_params.json"))

    ts_df = pd.read_parquet(proc_dir / "nasa_discharge_timeseries.parquet")
    calce_dir = resolve_path("data/external/calce")

    dev_curves_by_temp: dict[float, list[dict[str, Any]]] = {}
    for temp_c in TEMP_BINS_C:
        curves = _load_optional_calce_curves(calce_dir, temp_c)
        if not curves:
            curves = _extract_nasa_calibration_curves(ts_df, temp_bin_c=temp_c, split="dev", max_curves=8)
        dev_curves_by_temp[temp_c] = curves

    base_ocv_grid, bin_25_fit = _fit_joint_25c_ocv_and_ecm(dev_curves_by_temp[25.0])

    bins_payload: dict[str, Any] = {}
    test_eval: dict[str, Any] = {}

    for temp_c in TEMP_BINS_C:
        key = str(int(temp_c))
        if int(temp_c) == 25:
            bin_fit = bin_25_fit
        else:
            bin_fit = _fit_bin_parameters(dev_curves_by_temp[temp_c], base_ocv_grid, temp_c, allow_ocv_shift=True)
        bins_payload[key] = bin_fit

        test_curves = _extract_nasa_calibration_curves(ts_df, temp_bin_c=temp_c, split="test", max_curves=6)
        if test_curves:
            ocv_tbl = np.asarray(bin_fit["ocv_voltage_V"], dtype=float)
            test_errs = []
            for tc in test_curves:
                ocv_traj = np.interp(tc["soc"], SOC_GRID, ocv_tbl)
                v_sim = simulate_2rc_voltage(
                    tc["t"],
                    tc["i_dis"],
                    ocv_traj,
                    bin_fit["R0_ohm"],
                    bin_fit["R1_ohm"],
                    bin_fit["tau1_s"],
                    bin_fit["R2_ohm"],
                    bin_fit["tau2_s"],
                )
                test_errs.append(v_sim - tc["v"])
            cat_te = np.concatenate(test_errs)
            test_eval[key] = {
                "n_curves": len(test_curves),
                "batteries": sorted({c["battery_id"] for c in test_curves}),
                "test_voltage_rmse_mV": round(float(np.sqrt(np.mean(cat_te ** 2)) * 1000.0), 2),
                "test_voltage_mae_mV": round(float(np.mean(np.abs(cat_te)) * 1000.0), 2),
            }

    payload = {
        "model_type": "2RC-ECM",
        "calibration_method": "scipy.optimize.least_squares (TRF + soft_l1)",
        "dataset_source": "nasa_pcoe",
        "nominal_capacity_Ah": float(cfg["modeling"]["nominal_capacity_nasa_Ah"]),
        "temperature_bins_degC": [int(t) for t in TEMP_BINS_C],
        "soc_grid": [round(float(x), 2) for x in SOC_GRID],
        "temperature_tables": bins_payload,
        "held_out_test_validation": test_eval,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(
        "[2RC-ECM] Exported ecm_params.json -> "
        + ", ".join(
            f"{k}C: R0={v['R0_ohm']*1000:.1f}mOhm, R1={v['R1_ohm']*1000:.1f}mOhm, R2={v['R2_ohm']*1000:.1f}mOhm (train RMSE={v['calibration_metrics']['voltage_rmse_mV']:.1f}mV)"
            for k, v in bins_payload.items()
        )
    )
    return payload


if __name__ == "__main__":
    calibrate_2rc_ecm()
