"""NASA SHAP Explainability & Evaluation Figure Generation.

Computes global and local SHAP explanations for selected NASA tree-based pipelines.
Distinguishes learned statistical feature contributions from physical causation.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.utils.config import load_config, resolve_path


def _extract_tree_model_and_transformed_X(artifact: dict[str, Any], df: pd.DataFrame) -> tuple[Any, pd.DataFrame]:
    """Run imputer step from Pipeline and return inner tree estimator + imputed DataFrame."""
    pipe = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    imputer = pipe.named_steps["imputer"]
    model = pipe.named_steps["model"]
    X_imp = pd.DataFrame(imputer.transform(df[feature_cols]), columns=feature_cols, index=df.index)
    return model, X_imp


def explain_single_prediction(
    artifact: dict[str, Any],
    features: dict[str, Any],
    top_k: int = 6,
) -> dict[str, Any]:
    """Compute local SHAP contributions for one prediction instance."""
    feature_cols = artifact["feature_cols"]
    row_df = pd.DataFrame([{c: features.get(c, np.nan) for c in feature_cols}], columns=feature_cols)
    model, X_imp = _extract_tree_model_and_transformed_X(artifact, row_df)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_imp)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    vals = np.asarray(shap_vals, dtype=float).ravel()
    base_val = float(np.atleast_1d(explainer.expected_value)[0])

    order = np.argsort(np.abs(vals))[::-1][:top_k]
    factors = []
    for idx in order:
        col = feature_cols[idx]
        sv = float(vals[idx])
        fv = float(X_imp.iloc[0, idx])
        factors.append({
            "feature": col,
            "feature_value": round(fv, 4),
            "shap_contribution": round(sv, 4),
            "direction": "increases_prediction" if sv >= 0 else "decreases_prediction",
            "attribution_note": "model_contribution_not_proven_causation",
        })

    return {
        "base_value": round(base_val, 4),
        "top_factors": factors,
        "main_factor": factors[0]["feature"] if factors else None,
    }


def compute_global_shap_and_plots(
    artifact_stem: str,
    df_test: pd.DataFrame,
    title_prefix: str,
    unit: str,
    max_samples: int = 500,
) -> list[dict[str, Any]]:
    """Compute global SHAP values on held-out NASA test set and save summary/residual plots."""
    config = load_config()
    models_dir = resolve_path(config["paths"]["models_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(models_dir / f"{artifact_stem}.joblib")
    sample_df = df_test.sample(min(len(df_test), max_samples), random_state=42)
    model, X_imp = _extract_tree_model_and_transformed_X(artifact, sample_df)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_imp)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_arr = np.asarray(shap_vals, dtype=float)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    importance = [
        {"feature": col, "mean_abs_shap": round(float(val), 4)}
        for col, val in sorted(zip(artifact["feature_cols"], mean_abs), key=lambda x: x[1], reverse=True)
    ]

    artifact["global_shap_importance"] = importance[:15]
    joblib.dump(artifact, models_dir / f"{artifact_stem}.joblib")
    (meta_dir / f"{artifact_stem}_shap_global.json").write_text(json.dumps(importance, indent=2), encoding="utf-8")

    # 1. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_arr, X_imp, max_display=12, show=False)
    plt.title(f"{title_prefix} — Global SHAP Summary ({artifact['model_name']})")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Top-10 SHAP Bar Plot
    top10 = importance[:10][::-1]
    plt.figure(figsize=(8, 4.5))
    plt.barh([x["feature"] for x in top10], [x["mean_abs_shap"] for x in top10], color="#1f6c9f")
    plt.xlabel(f"Mean |SHAP contribution| ({unit})")
    plt.title(f"{title_prefix} — Top Feature Contributions ({artifact['model_name']})")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_feature_importance.png", dpi=150)
    plt.close()

    # 3. Actual vs Predicted & Residuals from saved test predictions
    pred_df = pd.read_parquet(meta_dir / f"{artifact_stem}_test_preds.parquet")
    y_t = pred_df["y_true"].to_numpy()
    y_p = pred_df["y_pred"].to_numpy()
    residuals = y_t - y_p

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_t, y_p, alpha=0.35, s=12, color="#0284c7", edgecolors="none")
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal y = x")
    axes[0].set_xlabel(f"Actual ({unit})")
    axes[0].set_ylabel(f"Predicted ({unit})")
    axes[0].set_title(f"{title_prefix}: Actual vs Predicted (Test)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(residuals, bins=30, color="#6b9b76", edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.2)
    axes[1].set_xlabel(f"Residual = Actual - Predicted ({unit})")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"{title_prefix}: Test Residual Distribution")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / f"{artifact_stem}_actual_vs_pred_residuals.png", dpi=150)
    plt.close()

    return importance


def generate_nasa_summary_plots() -> None:
    """Generate NASA battery degradation, impedance growth, and operational profile plots."""
    config = load_config()
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    fig_dir = resolve_path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    cycles = pd.read_parquet(proc_dir / "nasa_cycle_features.parquet")
    test_bats = sorted(cycles[(cycles["split"] == "test") & cycles["is_clean_cycle"]]["battery_id"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for bid in test_bats:
        g = cycles[(cycles["battery_id"] == bid) & cycles["is_clean_cycle"]].sort_values("cycle_idx")
        axes[0].plot(g["cycle_idx"], g["soh_initial_pct"], marker=".", markersize=3, alpha=0.85, label=bid)
        if g["re_growth_pct"].notna().any():
            axes[1].plot(g["cycle_idx"], g["re_growth_pct"], marker=".", markersize=3, alpha=0.85, label=bid)
    axes[0].axhline(80.0, color="red", linestyle="--", lw=1.2, label="80% Initial SoH EoL")
    axes[0].set_xlabel("Cycle Index")
    axes[0].set_ylabel("SoH (% of Initial Capacity)")
    axes[0].set_title("Held-Out NASA Test Cells — SoH Degradation")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Cycle Index")
    axes[1].set_ylabel("Electrolyte Resistance Re Growth (%)")
    axes[1].set_title("Held-Out NASA Test Cells — EIS Re Growth")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "battery_degradation_curves.png", dpi=150)
    plt.close()

    nasa_ts = pd.read_parquet(proc_dir / "nasa_discharge_timeseries.parquet")
    if len(test_bats) > 0:
        b0 = test_bats[0]
        b_df = nasa_ts[nasa_ts["battery_id"] == b0]
        cycs = sorted(b_df["cycle_idx"].unique())
        sample_cycs = [cycs[0], cycs[len(cycs) // 2], cycs[-1]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for c in sample_cycs:
            sub = b_df[b_df["cycle_idx"] == c].sort_values("Time")
            axes[0].plot(sub["Time"], sub["power_discharge_W"], label=f"Cycle {c} (SoH {sub['cycle_soh_initial_pct'].iloc[0]:.1f}%)")
            axes[1].plot(sub["Time"], sub["cum_energy_Wh"], label=f"Cycle {c}")
        axes[0].set_xlabel("Elapsed Discharge Time (s)")
        axes[0].set_ylabel("Discharge Power (W)")
        axes[0].set_title(f"NASA Test Cell {b0} — Discharge Power Curves")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)

        axes[1].set_xlabel("Elapsed Discharge Time (s)")
        axes[1].set_ylabel("Cumulative Energy Delivered (Wh)")
        axes[1].set_title(f"NASA Test Cell {b0} — Integrated Energy")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(fig_dir / "nasa_power_energy_profiles.png", dpi=150)
        plt.close()
