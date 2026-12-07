# NASA PCoE Battery Intelligence — Final Model Evaluation Report

## 1. Dataset & Validation Design (NASA-Only)

- **Exclusive Dataset**: NASA PCoE Li-ion Battery Aging Dataset (`B0005`–`B0056`, 34 cells, 2,714 valid discharge cycles, 759,023 operational samples).
- **Battery-Wise Validation Strategy**:
  - **Untouched Held-Out Test Batteries (7 cells)**: `['B0007', 'B0018', 'B0028', 'B0032', 'B0044', 'B0048', 'B0055']` spanning 4 °C, 22 °C, 24 °C, and 43 °C ambient regimes and CC, pulsed, and multi-load profiles.
  - **5-Fold Battery-Wise `GroupKFold` CV (27 development cells)**: Used strictly inside `dev` for hyperparameter tuning (`RandomizedSearchCV`), model selection (`XGBoost` vs `LightGBM` vs `RandomForest` by out-of-fold CV MAE), and split conformal residual calibration.
  - **Chronological Within-Battery Validation**: Operational time-series models (`Voltage`, `Current`, `Power`, `Energy`, `Temperature`) are additionally evaluated on the final 15% chronological cycles of each battery, plus a naive `+10-step` Persistence Baseline (`y(t+10 steps) = y(t)`, `~93–203 s` depending on cell sampling rate).
  - **Censoring & Crash-Cohort Safeguards**: Software-crash cells (`B0049`–`B0052`) and conditioning dips are excluded from clean regression fitting; RUL supervision uses strictly uncensored run-to-failure cells (`16` cells), with `14` right-censored cells verified separately (`75.7%` conformal upper-bound consistency).

## 2. Model Comparison Table (XGBoost vs. LightGBM vs. Random Forest + Persistence Baseline)

| task                                                | validation_mode                                       | model_name                         | target_variable               |   train_mae |   val_mae |   test_mae |   test_rmse |   test_r2 | selected   |
|:----------------------------------------------------|:------------------------------------------------------|:-----------------------------------|:------------------------------|------------:|----------:|-----------:|------------:|----------:|:-----------|
| NASA Future SoH Forecasting                         | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_soh_initial_pct |      1.3785 |    3.4477 |     1.8504 |      2.4092 |    0.9108 | True       |
| NASA Future SoH Forecasting                         | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_soh_initial_pct |      1.1055 |    3.7614 |     1.7976 |      2.3788 |    0.913  | False      |
| NASA Future SoH Forecasting                         | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_soh_initial_pct |      1.4462 |    4.0961 |     1.9089 |      2.4641 |    0.9067 | False      |
| NASA Capacity Degradation Forecasting               | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_cap_Ah          |      0.0234 |    0.0745 |     0.0355 |      0.0453 |    0.9657 | False      |
| NASA Capacity Degradation Forecasting               | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_cap_Ah          |      0.0184 |    0.0892 |     0.0396 |      0.0503 |    0.9577 | False      |
| NASA Capacity Degradation Forecasting               | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_cap_Ah          |      0.023  |    0.0729 |     0.0344 |      0.0441 |    0.9676 | True       |
| NASA Voltage Forecasting (V) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_voltage_V       |      0.0258 |    0.0403 |     0.0311 |      0.1072 |    0.8181 | True       |
| NASA Voltage Forecasting (V) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_voltage_V       |      0.018  |    0.0411 |     0.0276 |      0.1082 |    0.8147 | False      |
| NASA Voltage Forecasting (V) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_voltage_V       |      0.0079 |    0.0434 |     0.0362 |      0.1225 |    0.7625 | False      |
| NASA Voltage Forecasting (V) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | XGBoost                            | target_future_voltage_V       |      0.021  |    0.0252 |     0.0274 |      0.087  |    0.9152 | False      |
| NASA Voltage Forecasting (V) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | LightGBM                           | target_future_voltage_V       |      0.0188 |    0.0231 |     0.0251 |      0.0824 |    0.924  | False      |
| NASA Voltage Forecasting (V) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | RandomForest                       | target_future_voltage_V       |      0.0074 |    0.0149 |     0.0188 |      0.0647 |    0.953  | True       |
| NASA Current Forecasting (A) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_current_A       |      0.0128 |    0.0835 |     0.0885 |      0.2665 |    0.8606 | False      |
| NASA Current Forecasting (A) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_current_A       |      0.0196 |    0.104  |     0.0532 |      0.2031 |    0.9191 | False      |
| NASA Current Forecasting (A) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_current_A       |      0.0099 |    0.0794 |     0.0977 |      0.2759 |    0.8506 | True       |
| NASA Current Forecasting (A) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | XGBoost                            | target_future_current_A       |      0.0297 |    0.0361 |     0.0385 |      0.1743 |    0.9737 | False      |
| NASA Current Forecasting (A) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | LightGBM                           | target_future_current_A       |      0.0151 |    0.0256 |     0.0396 |      0.1784 |    0.9725 | True       |
| NASA Current Forecasting (A) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | RandomForest                       | target_future_current_A       |      0.0134 |    0.0261 |     0.0336 |      0.1618 |    0.9773 | False      |
| NASA Power Forecasting (W) (Unseen Cells)           | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_power_W         |      0.0492 |    0.2335 |     0.2428 |      0.6768 |    0.9248 | False      |
| NASA Power Forecasting (W) (Unseen Cells)           | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_power_W         |      0.0331 |    0.1989 |     0.1902 |      0.6165 |    0.9376 | True       |
| NASA Power Forecasting (W) (Unseen Cells)           | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_power_W         |      0.0314 |    0.209  |     0.3134 |      0.849  |    0.8817 | False      |
| NASA Power Forecasting (W) (Chronological)          | Chronological (70% train / 15% val / 15% test cycles) | XGBoost                            | target_future_power_W         |      0.0532 |    0.083  |     0.1033 |      0.3792 |    0.9883 | False      |
| NASA Power Forecasting (W) (Chronological)          | Chronological (70% train / 15% val / 15% test cycles) | LightGBM                           | target_future_power_W         |      0.0779 |    0.0991 |     0.1076 |      0.3856 |    0.9879 | False      |
| NASA Power Forecasting (W) (Chronological)          | Chronological (70% train / 15% val / 15% test cycles) | RandomForest                       | target_future_power_W         |      0.0351 |    0.0748 |     0.0995 |      0.3703 |    0.9889 | True       |
| NASA Remaining Cycle Energy (Wh) (Unseen Cells)     | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_remaining_energy_Wh    |      0.0357 |    0.1404 |     0.0783 |      0.1129 |    0.9952 | False      |
| NASA Remaining Cycle Energy (Wh) (Unseen Cells)     | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_remaining_energy_Wh    |      0.0273 |    0.1375 |     0.0682 |      0.0916 |    0.9969 | True       |
| NASA Remaining Cycle Energy (Wh) (Unseen Cells)     | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_remaining_energy_Wh    |      0.0227 |    0.2161 |     0.1124 |      0.1536 |    0.9912 | False      |
| NASA Remaining Cycle Energy (Wh) (Chronological)    | Chronological (70% train / 15% val / 15% test cycles) | XGBoost                            | target_remaining_energy_Wh    |      0.0369 |    0.06   |     0.0785 |      0.105  |    0.9951 | True       |
| NASA Remaining Cycle Energy (Wh) (Chronological)    | Chronological (70% train / 15% val / 15% test cycles) | LightGBM                           | target_remaining_energy_Wh    |      0.04   |    0.0657 |     0.0808 |      0.1118 |    0.9945 | False      |
| NASA Remaining Cycle Energy (Wh) (Chronological)    | Chronological (70% train / 15% val / 15% test cycles) | RandomForest                       | target_remaining_energy_Wh    |      0.0243 |    0.0679 |     0.0929 |      0.1418 |    0.9911 | False      |
| NASA Temperature Forecasting (degC) (Unseen Cells)  | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | target_future_temp_degC       |      0.2186 |    0.4418 |     0.2545 |      0.4179 |    0.9988 | True       |
| NASA Temperature Forecasting (degC) (Unseen Cells)  | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | target_future_temp_degC       |      0.1748 |    0.4564 |     0.2421 |      0.4093 |    0.9989 | False      |
| NASA Temperature Forecasting (degC) (Unseen Cells)  | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | target_future_temp_degC       |      0.1032 |    0.883  |     0.3022 |      0.5052 |    0.9983 | False      |
| NASA Temperature Forecasting (degC) (Chronological) | Chronological (70% train / 15% val / 15% test cycles) | XGBoost                            | target_future_temp_degC       |      0.1698 |    0.218  |     0.2783 |      0.4601 |    0.999  | False      |
| NASA Temperature Forecasting (degC) (Chronological) | Chronological (70% train / 15% val / 15% test cycles) | LightGBM                           | target_future_temp_degC       |      0.1569 |    0.2104 |     0.2728 |      0.4562 |    0.999  | True       |
| NASA Temperature Forecasting (degC) (Chronological) | Chronological (70% train / 15% val / 15% test cycles) | RandomForest                       | target_future_temp_degC       |      0.0965 |    0.2479 |     0.4177 |      0.8957 |    0.9961 | False      |
| NASA RUL Prediction (Cycles to 80% Initial Cap)     | 5-Fold Battery GroupKFold + Held-Out Test             | XGBoost                            | rul_cycles                    |      4.5142 |   23.4242 |    16.6587 |     20.2451 |    0.6222 | False      |
| NASA RUL Prediction (Cycles to 80% Initial Cap)     | 5-Fold Battery GroupKFold + Held-Out Test             | LightGBM                           | rul_cycles                    |      3.2542 |   23.8522 |    17.0667 |     20.2313 |    0.6227 | False      |
| NASA RUL Prediction (Cycles to 80% Initial Cap)     | 5-Fold Battery GroupKFold + Held-Out Test             | RandomForest                       | rul_cycles                    |      6.0713 |   21.5304 |    16.8026 |     19.9407 |    0.6334 | True       |
| NASA Voltage Forecasting (V) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | Persistence Baseline y(t+10 steps)=y(t) | target_future_voltage_V       |      0.0632 |    0.0632 |     0.0605 |      0.1411 |    0.6849 | False      |
| NASA Voltage Forecasting (V) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | Persistence Baseline y(t+10 steps)=y(t) | target_future_voltage_V       |      0.0602 |    0.0661 |     0.0692 |      0.1606 |    0.7108 | False      |
| NASA Current Forecasting (A) (Unseen Cells)         | 5-Fold Battery GroupKFold + Held-Out Test             | Persistence Baseline y(t+10 steps)=y(t) | target_future_current_A       |      0.0617 |    0.0617 |     0.0549 |      0.3237 |    0.7944 | False      |
| NASA Current Forecasting (A) (Chronological)        | Chronological (70% train / 15% val / 15% test cycles) | Persistence Baseline y(t+10 steps)=y(t) | target_future_current_A       |      0.0582 |    0.0637 |     0.0635 |      0.4079 |    0.8561 | False      |
| NASA Power Forecasting (W) (Unseen Cells)           | 5-Fold Battery GroupKFold + Held-Out Test             | Persistence Baseline y(t+10 steps)=y(t) | target_future_power_W         |      0.2476 |    0.2476 |     0.224  |      0.9042 |    0.8658 | False      |
| NASA Power Forecasting (W) (Chronological)          | Chronological (70% train / 15% val / 15% test cycles) | Persistence Baseline y(t+10 steps)=y(t) | target_future_power_W         |      0.2371 |    0.2509 |     0.25   |      1.0927 |    0.9031 | False      |
| NASA Temperature Forecasting (degC) (Unseen Cells)  | 5-Fold Battery GroupKFold + Held-Out Test             | Persistence Baseline y(t+10 steps)=y(t) | target_future_temp_degC       |      0.7885 |    0.7885 |     0.5863 |      0.7427 |    0.9963 | False      |
| NASA Temperature Forecasting (degC) (Chronological) | Chronological (70% train / 15% val / 15% test cycles) | Persistence Baseline y(t+10 steps)=y(t) | target_future_temp_degC       |      0.705  |    0.7864 |     0.8081 |      1.1549 |    0.9935 | False      |

## 3. Prediction Uncertainty (Out-of-Fold Split Conformal Calibration, alpha = 0.10)

| Task | Selected Model | Conformal Half-Width | Empirical Test Coverage | Mean Interval Width |
|---|---|---:|---:|---:|
| Future SoH Forecasting | `XGBoost` | +/- 7.4915 % | 99.4% | 14.8655 % |
| Capacity Degradation | `RandomForest` | +/- 0.1531 Ah | 99.8% | 0.3063 Ah |
| RUL Prediction (Cycles) | `RandomForest` | +/- 38.4162 cycles | 94.1% | 66.2644 cycles |
| Voltage Forecasting | `XGBoost` | +/- 0.0606 V | 92.3% | 0.1213 V |
| Current Forecasting | `RandomForest` | +/- 0.1326 A | 86.9% | 0.2653 A |
| Power Forecasting | `LightGBM` | +/- 0.2792 W | 86.9% | 0.5439 W |
| Remaining Cycle Energy | `LightGBM` | +/- 0.3844 Wh | 99.9% | 0.7440 Wh |
| Temperature Forecasting | `XGBoost` | +/- 1.0111 degC | 96.0% | 2.0222 degC |

## 4. Global SHAP Explainability Summary (Top 5 Contributions on Held-Out Test Set)

> **Scientific Note**: SHAP attributions quantify learned statistical feature contributions in the trained tree ensemble and do not prove physical causation independently.

- **Future SoH Forecasting**: `soh_initial_pct` (2.8755), `capacity_fade_initial_Ah` (1.9145), `horizon_cycles` (1.5576), `last_Re_mOhm` (1.088), `rolling3_soh_mean` (0.8168)
- **Capacity Degradation**: `capacity_fade_nominal_Ah` (0.0332), `soh_nominal_pct` (0.0326), `capacity_Ah` (0.032), `ambient_temperature` (0.0224), `mean_temp_degC` (0.0206)
- **Remaining Useful Life (RUL)**: `soh_initial_pct` (3.8491), `elapsed_days` (3.3748), `last_Rct_mOhm` (3.2924), `mean_discharge_current_A` (2.7593), `rolling3_soh_mean` (2.3089)
- **Voltage Forecasting**: `Voltage_measured` (0.1701), `voltage_roll5_mean_V` (0.0248), `dV_dt_V_per_s` (0.0121), `dP_dt_W_per_s` (0.0042), `voltage_lag1_V` (0.0039)
- **Current Forecasting**: `power_roll5_mean_W` (0.1423), `soc_cycle_pct` (0.1022), `Current_measured` (0.0901), `power_discharge_W` (0.0861), `power_lag2_W` (0.0543)
- **Power Forecasting**: `power_discharge_W` (1.7037), `soc_cycle_pct` (0.1427), `Voltage_measured` (0.0812), `power_roll5_std_W` (0.0733), `Current_measured` (0.0661)
- **Remaining Cycle Energy**: `soc_cycle_pct` (1.2181), `voltage_roll5_mean_V` (0.251), `cycle_soh_nominal_pct` (0.1744), `power_roll5_mean_W` (0.0262), `voltage_lag1_V` (0.0229)
- **Temperature Forecasting**: `Temperature_measured` (6.0492), `temp_lag1_degC` (1.3646), `temp_roll5_mean_degC` (1.0736), `ambient_temperature` (1.068), `Voltage_measured` (0.186)

## 5. Hybrid Anomaly Detection Summary

- **ML Outlier Detector**: Isolation Forest (`200` trees, `contamination=0.05`) fitted on dynamic step/thermal/power deviations across clean development NASA cycles, with 5th-percentile score thresholds calibrated **per ambient thermal regime on dev cells only**: `{"global": -0.0, "cold": -0.032665, "hot": -0.028834, "room": 0.04707}`.
- **Held-Out Test Isolation Forest Outliers**: **32 / 643 cycles (4.98%)**.
- **Deterministic Engineering & Monitoring Rule Triggers (separate from Isolation Forest)**: `{"Data Quality Error": 0, "Statistical Anomaly": 77, "Confirmed Engineering Fault": 78}` (the 77 monitoring triggers are deterministic `MON_RE_RESISTANCE_GROWTH` threshold alerts where `Re` grew `25%–50%`, separate from the 4.98% ML outlier count).
