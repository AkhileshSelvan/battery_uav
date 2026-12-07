# Final Model Evaluation & Explainability Report

## 1. Evaluation Methodology & Leakage Prevention

- **Primary Aging Generalization (Kaggle Result Data V2 — 228 cells)**:
  - Battery-wise non-overlapping split via `GroupShuffleSplit` on `cell_key`: **159 train cells / 34 validation cells / 35 unseen test cells**.
  - All lag, rolling, and fade-rate features are strictly causal (`<= t`).
  - Hyperparameter tuning (`RandomizedSearchCV` with `GroupKFold`) ran strictly inside `train`; model selection used strictly `val_mae`.
- **RUL Censoring Handling**:
  - Supervised RUL model (`rul_efc` to 80% of initial capacity) trained strictly on uncensored cells that crossed EoL (`169` cells).
  - `59` right-censored cells (still >80% SoH at experiment end) were excluded from regression targets and verified separately for lower-bound consistency (`96.2%` conformal upper-bound >= observed remaining EFC).
- **Operational Power & Energy Generalization (NASA PCoE — 34 cells, 2,714 discharge cycles)**:
  - Evaluated under BOTH **unseen-battery generalization** (23 train / 5 val / 6 test batteries) and **chronological within-battery future-cycle validation** (first 70% cycles train, next 15% val, last 15% test).

## 2. Full Model Comparison Table

| task                                          | model_name   | target_variable            |   train_mae |   val_mae |   test_mae |   test_rmse |   test_r2 |   training_duration_s | selected   |
|:----------------------------------------------|:-------------|:---------------------------|------------:|----------:|-----------:|------------:|----------:|----------------------:|:-----------|
| SoH Forecasting                               | XGBoost      | target_future_soh_pct      |      0.5    |    1.1005 |     1.1115 |      2.6473 |    0.9176 |                 29.21 | True       |
| SoH Forecasting                               | LightGBM     | target_future_soh_pct      |      0.8068 |    1.1415 |     1.1305 |      2.7002 |    0.9143 |                 12.5  | False      |
| SoH Forecasting                               | RandomForest | target_future_soh_pct      |      0.6884 |    1.183  |     1.127  |      2.8739 |    0.9029 |                 16.09 | False      |
| Capacity Degradation                          | XGBoost      | target_future_cap_Ah       |      0.0147 |    0.0325 |     0.034  |      0.0773 |    0.9198 |                 33.06 | True       |
| Capacity Degradation                          | LightGBM     | target_future_cap_Ah       |      0.0238 |    0.0347 |     0.0348 |      0.0807 |    0.9124 |                 13.56 | False      |
| Capacity Degradation                          | RandomForest | target_future_cap_Ah       |      0.0204 |    0.0344 |     0.0347 |      0.0846 |    0.904  |                 15.32 | False      |
| RUL Prediction (EFC to 80% SoH)               | XGBoost      | rul_efc                    |     12.0272 |  114.664  |   114.62   |    190.228  |    0.8587 |                 23.2  | False      |
| RUL Prediction (EFC to 80% SoH)               | LightGBM     | rul_efc                    |     20.3142 |  112.194  |   118.779  |    189.362  |    0.86   |                  5.63 | True       |
| RUL Prediction (EFC to 80% SoH)               | RandomForest | rul_efc                    |     69.418  |  131.838  |   119.117  |    187.965  |    0.862  |                  3.45 | False      |
| Operational Power Forecasting (Unseen Cells)  | XGBoost      | target_future_power_W      |      0.1877 |    0.3767 |     0.294  |      0.8314 |    0.9558 |                 25.92 | False      |
| Operational Power Forecasting (Unseen Cells)  | LightGBM     | target_future_power_W      |      0.0584 |    0.3007 |     0.2202 |      0.8588 |    0.9528 |                  9.82 | False      |
| Operational Power Forecasting (Unseen Cells)  | RandomForest | target_future_power_W      |      0.041  |    0.2761 |     0.2361 |      0.8439 |    0.9544 |                 76.8  | True       |
| Operational Power Forecasting (Chronological) | XGBoost      | target_future_power_W      |      0.1012 |    0.1306 |     0.1837 |      0.5894 |    0.9728 |                 33.14 | False      |
| Operational Power Forecasting (Chronological) | LightGBM     | target_future_power_W      |      0.0677 |    0.1158 |     0.1876 |      0.6143 |    0.9705 |                 13.39 | False      |
| Operational Power Forecasting (Chronological) | RandomForest | target_future_power_W      |      0.0638 |    0.1095 |     0.1484 |      0.5736 |    0.9743 |                 79.76 | True       |
| Remaining Cycle Energy Forecasting (Wh)       | XGBoost      | target_remaining_energy_Wh |      0.055  |    0.163  |     0.1467 |      0.2381 |    0.9753 |                 33.04 | False      |
| Remaining Cycle Energy Forecasting (Wh)       | LightGBM     | target_remaining_energy_Wh |      0.0404 |    0.1428 |     0.147  |      0.255  |    0.9716 |                 13.76 | True       |
| Remaining Cycle Energy Forecasting (Wh)       | RandomForest | target_remaining_energy_Wh |      0.0297 |    0.1895 |     0.1401 |      0.285  |    0.9645 |                 79.32 | False      |

## 3. Prediction Uncertainty (Split Conformal Calibration)

Split conformal prediction intervals (`alpha = 0.10`, nominal 90% coverage) were calibrated strictly on validation residuals and evaluated on unseen test batteries:

| Model | Selected Estimator | Conformal Half-Width | Empirical Test Coverage | Mean Interval Width |
|---|---|---:|---:|---:|
| SoH Forecasting | `XGBoost` | +/- 2.996 % | 91.0% | 5.991 % |
| Capacity Degradation | `XGBoost` | +/- 0.0888 Ah | 91.0% | 0.1775 Ah |
| RUL Prediction | `LightGBM` | +/- 365.6 EFC | 94.6% | 672.8 EFC |
| Operational Power (Unseen Cells) | `RandomForest` | +/- 0.219 W | 84.0% | 0.389 W |
| Remaining Cycle Energy | `LightGBM` | +/- 0.244 Wh | 82.5% | 0.443 Wh |

## 4. Global SHAP Explainability Findings (Top 5 Model Contributions)

> **Scientific Note**: SHAP values quantify each input feature's contribution to the trained model's prediction; they reflect learned statistical associations and do not independently prove physical causation.

- **SoH Forecasting**: `delta_e_dischg_Wh` (2.497), `soh_init_pct` (1.7598), `capacity_fade_Ah` (1.3376), `horizon_efc` (1.0557), `horizon_days` (0.6459)
- **Capacity Degradation**: `delta_e_dischg_Wh` (0.0922), `soh_init_pct` (0.0424), `horizon_efc` (0.0326), `cap_aged_est_Ah` (0.0285), `horizon_days` (0.0188)
- **Remaining Useful Life (RUL)**: `z_growth_rate_per_100efc` (144.4559), `capacity_fade_Ah` (96.1688), `age_chg_rate` (79.0462), `energy_efficiency` (56.9961), `age_temp` (51.7699)
- **Operational Power Forecasting**: `power_discharge_W` (0.8766), `soc_cycle_pct` (0.6749), `power_lag2_W` (0.4591), `power_roll5_mean_W` (0.4161), `Current_measured` (0.3913)
- **Remaining Cycle Energy**: `soc_cycle_pct` (1.4152), `voltage_roll5_mean_V` (0.2845), `cycle_soh_pct` (0.1176), `power_roll5_mean_W` (0.0798), `power_discharge_W` (0.0677)

## 5. Hybrid Anomaly Detection Summary

- **Model**: Isolation Forest (`contamination=0.05`, 200 trees) fitted strictly on normal training check-ups + deterministic engineering/data-quality rules.
- **Test Statistical Anomaly Rate**: 3.69% across 624 test check-up observations.
- **Test Rule Findings Breakdown**: `{"Data Quality Error": 2, "Statistical Anomaly": 139, "Confirmed Engineering Fault": 133}`

## 6. Generated Figures (`reports/figures/`)

- `soh_model_shap_summary.png`, `soh_model_feature_importance.png`, `soh_model_actual_vs_pred_residuals.png`
- `capacity_model_shap_summary.png`, `capacity_model_actual_vs_pred_residuals.png`
- `rul_model_shap_summary.png`, `rul_model_actual_vs_pred_residuals.png`
- `power_model_shap_summary.png`, `power_model_actual_vs_pred_residuals.png`
- `energy_model_shap_summary.png`, `energy_model_actual_vs_pred_residuals.png`
- `battery_degradation_curves.png`, `nasa_power_energy_profiles.png`
