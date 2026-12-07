# Dataset Comparison & Workspace Consolidation Audit: NASA PCoE vs. Kaggle KIT Result Data V2

## 1. Complete Workspace Dependency Audit

Before modifying any production code, the entire repository (`c:\Users\HP\Desktop\kc`) was audited across data, ML training, artifacts, backend APIs, database schemas, and frontend UI components:

### A. Data Assets (`data/`)
- **NASA PCoE Li-ion Battery Aging Dataset (`data/raw/nasa_battery/cleaned_dataset/`)**:
  - `metadata.csv` (7,565 cycle runs across 34 batteries `B0005`–`B0056`), `data/*.csv` (7,565 time-series files totaling 7,376,834 rows), and `extra_infos/README_*.txt` (9 official experimental protocol documents).
  - Processed parquets (`data/processed/`): `nasa_cycle_summaries.parquet` (2,714 cycles × 20 cols), `nasa_discharge_timeseries.parquet` (759,023+ samples), `nasa_power_features.parquet`.
- **Kaggle KIT Result Data V2 (`data/raw/kaggle_result_v2/` & `data/interim/kaggle_unpacked/`)**:
  - 240 `cell_eocv2`, 240 `cell_eisv2`, 228 `cell_plsv2`, 265 `cfg` files (228 active NMC/C-SiO 3.0 Ah cells + 12 empty `P000_0_S20_*` placeholders).
  - Processed parquets (`data/processed/`): `kaggle_checkup_panel.parquet`, `kaggle_features_panel.parquet`, `kaggle_horizon_dataset.parquet`, `kaggle_rul_dataset.parquet`.

### B. Coexisting ML Pipelines & Artifacts (`src/`, `ml/`, `artifacts/`)
1. **Modular Pipeline (`src/` + `artifacts/` + `reports/`)**:
   - `src/data/` (`loader.py`, `preprocessing.py`, `validation.py`, `explore_datasets.py`), `src/features/engineering.py`, `src/models/` (`soh_model.py`, `capacity_model.py`, `rul_model.py`, `power_model.py`, `anomaly_model.py`, `model_registry.py`, `trainer.py`, `train_all.py`, `maintenance_engine.py`), `src/evaluation/` (`metrics.py`, `validation.py`, `explainability.py`), `src/nlp/` (`explanation_engine.py`, `templates.py`, `response_validator.py`).
   - `artifacts/models/`:
     - KIT-trained: `soh_model.joblib` (XGBoost), `capacity_model.joblib` (XGBoost), `rul_model.joblib` (LightGBM), `anomaly_model.joblib` (IsolationForest).
     - NASA-trained: `power_model.joblib` (RandomForest), `power_chrono_model.joblib` (RandomForest), `energy_model.joblib` (LightGBM).
   - `artifacts/battery_platform.db`: SQLite database (`batteries`: 262 rows = 228 KIT + 34 NASA; `prediction_history`: 74; `model_versions`: 6; `maintenance_recommendations`: 12).
   - **Critical Gap Identified**: Under `src/`, NASA cells have **no** SoH, Capacity, RUL, Voltage, Current, Temperature, Efficiency, or ML Anomaly models — only Power & Remaining Cycle Energy. Meanwhile, `src/data/preprocessing.py` lacks upper-bound plausibility filtering on NASA EIS `Re`/`Rct`, leaving divergent circuit-fit values (`-9.69e17 mOhm` in `B0050`, `448,229 mOhm` in `B0052`) unflagged.
2. **IVHM Pipeline (`ml/` + `backend/` + `frontend/`)**:
   - `ml/train_pipeline.py` trains `LightGBM`, `RandomForest`, and `GRU` jointly on **180 KIT cells (307,875 rows)** + **26 NASA cells (1,895 rows)** (`ml/artifacts/soh_model.joblib`, `rul_model.joblib`, `feature_metadata.json`, `pack_trajectories.json`, `pack_variants.json`, `model_report.json`).
   - `backend/main.py` + `backend/engine.py` currently serve a synthetic 12S UAV digital twin (`pack_trajectories.json` mixing 8 KIT + 4 NASA cells, plus `kaggle` / `nasa` variants) using the mixed KIT+NASA models and TreeSHAP.
   - `frontend/` (Next.js 15 App Router + TypeScript + Tailwind + Recharts) renders the UAV Battery IVHM layout (`ControlBar`, `KpiRow`, `TelemetryRow`, `CellGrid`, `Diagnostics`, `Maintenance`, `Mission`, `ModelMetrics`, `InspectionReport`) and exposes KIT-based pack options alongside NASA.
   - **Critical Findings in `ml/` Mixed Training**:
     - KIT has ~162× more rows than NASA (`307,875` vs `1,895`) and ~10× longer cycle lives (`500–2,000+` vs `30–196` cycles), creating severe scale & domain mismatch.
     - On `ml/artifacts/model_report.json`, the mixed `GRU` benchmark collapses on the NASA RUL slice (`test R² = -986.55`, `MAE = 542.7` cycles), while mixed `LightGBM` SoH MAE degrades to `4.03%` on NASA (`R² = 0.757`).
     - In `backend/engine.py`, the 12S pack twin mixes 3.0 Ah KIT cells and 2.0 Ah NASA cells into a synthetic 60 Ah pack with injected scenarios rather than native NASA per-cell operational analytics, conformal uncertainty, and full NLP/diagnostic intelligence.

---

## 2. Dataset Comparison: NASA PCoE vs. Kaggle KIT Result Data V2

| Dimension | Dataset A: NASA PCoE Li-ion Battery Aging | Dataset B: Kaggle KIT Result Data V2 |
|---|---|---|
| **1. Battery Cells** | **34** 18650 Li-ion cells (`B0005`–`B0056`), 2.0 Ah rated | **228** active NMC/C-SiO cells (3.0 Ah nominal) + 12 empty `S20` placeholders |
| **2. Observations** | **7,565** cycle runs (`2,815` charge, `2,794` discharge, `1,956` impedance) and **7,376,834** continuous time-series samples (`6,512,876` charge, `770,070` discharge, `93,888` impedance) | `1,286,612` EOC rows (`8,004` check-up rows, `3,999` check-up discharges), `1,177,835` EIS rows (`40,536` valid snapshots), `2,475,563` PLS rows |
| **3. Usable Features** | Continuous `Time`, `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Current_load`/`Voltage_load`, `Current_charge`/`Voltage_charge`, `Capacity`, EIS `Re` & `Rct`, full complex impedance spectrum (`Battery_impedance`, `Rectified_Impedance`), `ambient_temperature`, `start_time` | End-of-cycle summaries (`cap_aged_est_Ah`, `delta_q_*`, `delta_e_*`, `coulomb_efficiency`, `energy_efficiency`, `ocv_est_*`, `t_start/end`), EIS spectra, 10ms/1s pulse resistance (`r_ref_10ms_mOhm`, `r_ref_1s_mOhm`) |
| **4. Measurement Types** | Continuous intra-cycle **charge** profiles, **discharge** profiles (CC, pulsed square-wave, multi-load), and **EIS sweeps** (0.1 Hz–5 kHz) | End-of-cycle summary statistics, periodic check-up discharges, EIS snapshots, pulse tests (**no** continuous operational `V(t), I(t), T(t)` profiles) |
| **5. Temporal Resolution** | High-resolution intra-cycle sampling: median **`4.80 s`** (charge) and **`11.47 s`** (discharge) across complete waveforms | Cycle-level / multi-week check-up resolution (~21 days between check-ups over 597.2 days; no intra-cycle operational waveforms) |
| **6. Capacity Info** | Measured `Capacity` (Ah) on **2,714** valid discharge cycles (`Capacity > 0.05 Ah`); 80 aborted/corrupt (`<= 0.05 Ah` or `NaN`) | Standardized 1/3 C check-up capacity (`cap_aged_est_Ah`) on 3,999 check-up discharges; noisy/missing on 708,933 operational rows |
| **7. Voltage Info** | Full continuous `Voltage_measured(t)` & `Voltage_load(t)` / `Voltage_charge(t)` waveforms (`0.19–4.54 V` discharge; `-0.001–8.39 V` charge with crash artifacts in `B0050`) | Only start/end OCV estimates (`ocv_est_start_V`, `ocv_est_end_V`) and pulse waveform snippets |
| **8. Current Info** | Full continuous `Current_measured(t)` (`-4.51 A` to `+1.54 A`), `Current_load`, `Current_charge` | Only cycle-level target/max cutoffs (`age_chg_rate`, `age_dischg_rate`, `i_chg_max_A`, `i_dischg_min_A`) |
| **9. Temperature Info** | Continuous cell surface `Temperature_measured(t)` (`2.85–69.87 °C`) + chamber `ambient_temperature` (`4, 22, 24, 43, 44 °C`) | Only start/end cycle temperatures (`t_start_degC`, `t_end_degC`) + aging setpoint (`age_temp`) |
| **10. Impedance Info** | **1,956** EIS frequency sweeps (0.1 Hz–5 kHz) with fitted `Re` & `Rct` (`1,947` non-null; `Re`/`Rct` divergent in `B0050`, `B0052`; 1,888 at 24 °C vs 68 at 43 °C) | **40,536** valid EIS snapshots (10%–90% SoC, RT) with `z_ref_now_mOhm`, `z_amp_comp_mOhm` |
| **11. Resistance Info** | Fitted electrolyte resistance `Re` (Ohms) and charge-transfer resistance `Rct` (Ohms) across aging cycles | 10 ms and 1 s DC pulse resistance (`r_ref_10ms_mOhm`, `r_ref_1s_mOhm`) at 50% SoC |
| **12. Complete Trajectories** | Multi-condition aging across 24 °C, 43 °C, 22 °C, and 4 °C; some groups stopped early (`B0025–32`: 28–40 cycles; `B0049–52`: control software crash) | 228 cells up to 597 days across calendar, cyclic, and WLTP driving regimes |
| **13. Run-to-Failure (EoL)** | **Documented NASA EoL criteria** in `extra_infos`: 30% fade (`1.4 Ah`) for `B0005–07, 18, 41–48, 53–56`; 20% fade (`1.6 Ah`) for `B0033–40` | 169/228 cells cross 80% of initial capacity; 59 right-censored |
| **14. Supported Targets** | **All operational + prognostic targets**: SoH, Remaining Capacity, RUL (on valid run-to-failure cells), **Voltage forecasting**, **Current forecasting**, **Instantaneous Power (`P=V×I`) & Power forecasting**, **Numerical Energy (`∫P dt`) & Remaining Cycle Energy**, **Temperature forecasting**, **EIS Re/Rct analysis**, **Coulombic & Energy Efficiency** (2,492 matched pairs), **Anomaly Detection** | Aging summary targets only: SoH, Capacity, RUL, Check-up Anomaly. **Cannot** support intra-cycle Voltage, Current, Power, Energy, or Temperature time-series forecasting |
| **15. Data Quality** | Real testbed anomalies documented in READMEs: 80 zero/aborted capacities, `B0050`/`B0052` crash & EIS fit divergence, `B0033–40` partial conditioning cycles, mixed EIS ambient temperatures (`24 °C` vs `43 °C`), `0` duplicate timestamps, `0` discharge NaNs | 12 empty `S20` files, 79 invalid EIS rows, 3 known BMS thermal/overcharge shutoff faults (`P012_1`, `P015_3`, `P016_1`), negative author `soh_cap` scaling |
| **16. Existing Test Perf.** | `src/` NASA models: Power (Unseen `R²=0.954`, `MAE=0.236 W`; Chrono `R²=0.974`, `MAE=0.148 W`), Energy (`R²=0.972`, `MAE=0.147 Wh`). Mixed `ml/` NASA slice: SoH `MAE=4.03%` (`R²=0.757`), RUL `MAE=7.75 cycles` (`R²=0.753`), GRU RUL `R²=-986.5` | `src/` KIT models: SoH `MAE=1.11%` (`R²=0.918`), Cap `MAE=0.034 Ah` (`R²=0.920`), RUL `MAE=118.8 EFC` (`R²=0.860`). Mixed `ml/` KIT slice: SoH `MAE=1.78%` (`R²=0.906`), RUL `MAE=188.9 cycles` (`R²=0.770`) |

---

## 3. Consolidation Decision: Why NASA Is Retained & KIT Is Excluded

1. **Full-Spectrum Operational + Prognostic Coverage**:
   - The project requires **Battery Health, RUL, Voltage Forecasting, Current Forecasting, Power Analytics (`P = V × I`), Energy Analytics (`E = ∫ P dt`), Temperature Forecasting, Resistance/Impedance Analysis, Efficiency Analytics, and Anomaly Detection**.
   - **NASA PCoE** contains **7.38 million continuous intra-cycle waveform rows** (`Voltage_measured`, `Current_measured`, `Temperature_measured`, `Time`) alongside cycle-level `Capacity` and `EIS` (`Re`, `Rct`). It natively supports **every single operational and prognostic KPI** without cross-dataset synthesis.
   - **Kaggle KIT Result Data V2** only logs end-of-cycle summaries and periodic check-ups; it **cannot** support intra-cycle Voltage, Current, Power, Energy, or Temperature forecasting.
2. **Elimination of Cross-Dataset Scale & Chemistry Distortion**:
   - Mixing 3.0 Ah NMC/C-SiO cells (`500–2,000+` cycles, `~19 mΩ` 1s pulse resistance) with 2.0 Ah NASA 18650 cells (`30–196` cycles, `~100–250 mΩ` EIS `Re+Rct`) forced compromise feature mapping and caused severe instability (e.g., mixed `GRU` RUL `R² = -986.5` on NASA, and mixed `LightGBM` SoH `MAE = 4.03%` on NASA).
3. **Single Source of Truth**:
   - Consolidating exclusively on NASA eliminates artificial 12S mixed-cell twin assumptions, removes KIT model/endpoint dependencies, and lets every model, conformal uncertainty interval, SHAP attribution, NLP brief, and dashboard chart trace directly to real NASA experimental records.
   - All raw KIT data (`data/raw/kaggle_result_v2/`) and legacy KIT artifacts (`artifacts/`, `ml/artifacts/`) will be preserved/archived rather than deleted without approval, while being completely disconnected from production training, registry, APIs, and UI.
