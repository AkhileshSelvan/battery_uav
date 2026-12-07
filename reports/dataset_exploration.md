# Phase 1: Dataset Exploration Report

## 1. Executive Summary & Data Sources

Two real, verified datasets were acquired into `data/raw/` without modification:

1. **Primary Aging & Degradation Dataset — Kaggle: Battery Aging Dataset - Result Data V2** (`matthiasluh/battery-aging-dataset-result-data-v2`, DOI `10.35097/1969`)
   - **Chemistry & Nominal Rating**: Commercial lithium-ion NMC/C-SiO cylindrical cells, nominal capacity **3.0 Ah** (2.5 V – 4.2 V).
   - **Active Cells**: **228 active cells** across 76 aging parameter sets (3 cells per set; 12 additional `S20` files are empty placeholders from a 2.5-day reversible-loss side experiment).
   - **Experiment Span**: **597.2 days** (Oct 2022 – Jun 2024, up to 29 periodic check-ups).
   - **Structure**: Periodic check-up & end-of-cycle result summaries (`cell_eocv2`, `cell_eisv2`, `cell_plsv2`, `cfg`), **not** continuous per-second operational logs.
   - **Supported Tasks**: State of Health (SoH) estimation, Capacity Degradation forecasting, Remaining Useful Life (RUL) modeling with right-censoring awareness, Impedance/Resistance growth tracking, and Aging Anomaly Detection.

2. **Operational Time-Series Dataset — NASA PCoE Li-ion Battery Aging Dataset** (`catalog.data.gov/dataset/li-ion-battery-aging-datasets`, mirrored via `patrickfleith/nasa-battery-dataset`)
   - **Cells**: **34 18650 Li-ion cells** (`B0005` – `B0056`), tested at ambient temperatures of 4°C, 22°C, 24°C, and 43°C.
   - **Observations**: **7,565 cycle runs** (2,815 charge, 2,794 discharge, 1,956 impedance) and **7,376,834 time-series sample rows** across `7,565` individual CSV logs.
   - **Supported Tasks**: Instantaneous Power (`P = V × I`), Numerical Energy Integration (`E = ∫ P dt / 3600` Wh), Chronological Power & Energy Forecasting, SoC proxy estimation, and Operational Time-Series Anomaly Detection.

---

## 2. Kaggle Result Data V2 — Detailed Breakdown

| Table | Files (Total / Non-Empty) | Rows | Columns | Primary Measurements |
|---|---:|---:|---:|---|
| `cell_eocv2` | 240 / 228 | 1,286,612 | 57 | `cap_aged_est_Ah`, `soh_cap`, `delta_q_*`, `delta_e_*`, `t_start_degC`, `t_end_degC`, `num_cycles_op`, `total_q_*` |
| `cell_eisv2` | 240 / 228 | 1,177,835 (40,615 snapshots) | 22 | `z_ref_init_mOhm`, `z_ref_now_mOhm`, `soh_imp`, `freq_Hz`, `z_amp_comp_mOhm`, `z_re_comp_mOhm`, `z_im_comp_mOhm` |
| `cell_plsv2` | 228 / 228 | 2,475,563 (2,475,563 snapshots) | 19 | `r_ref_10ms_mOhm`, `r_ref_1s_mOhm`, `v_raw_V`, `i_raw_A`, `t_avg_degC` |
| `cfg` | 265 / 265 | 265 | 28 | `parameter_id`, `age_type`, `age_temp`, `age_soc`, `age_chg_rate`, `age_dischg_rate`, `age_profile`, limits |

### Critical Domain Findings in Kaggle Result Data V2
1. **Check-Up (`cyc_condition == 2`) vs Operational Cycling (`cyc_condition == 1`)**:
   - `cyc_condition == 0` has **0** capacity/SoH measurements (`cap_aged_est_Ah` is `NaN`).
   - `cyc_condition == 1` (1,225,340 rows) reflects operational cycling under varying SoC windows (e.g., 10–90%) and C-rates, producing noisy/partial `soh_cap` estimates (`-10.0%` to `129.9%`).
   - `cyc_condition == 2` (8,004 rows; 3,999 discharge check-ups) represents standardized room-temperature 1/3 C (1.0 A) CC-CV check-ups (4.2 V – 2.5 V).
   - **Check-up Capacity**: Min `0.9734 Ah`, Median `2.6262 Ah`, Max `2.9706 Ah`. Initial capacities across the 228 cells span `2.9263 Ah` – `2.9706 Ah` (median `2.9499 Ah`).
2. **Author's `soh_cap` Formula vs Standard Capacity SoH**:
   - In the raw CSV, `soh_cap = (cap_aged_est_Ah - 1.5) / 1.5 × 100` (where 1.5 Ah = 50% of 3.0 Ah nominal maps to `0%`), which causes negative `soh_cap` when capacity drops below 1.5 Ah!
   - Following Section 6 of the project specification, we compute **Standard Capacity SoH**:
     `SoH (%) = (Current usable check-up capacity / Cell initial check-up capacity) × 100`.
3. **End-of-Life (80% Capacity) Coverage for RUL**:
   - Using 80% of initial check-up capacity as the default EoL threshold, **169 of 228 cells** reach or cross 80% SoH during the experiment, while **59 cells are right-censored** (still above 80% SoH at the end of the 595-day test).
   - This enables genuine supervised RUL training on uncensored cycles of cells with observed EoL, plus survival/censoring-aware reporting!
4. **Aging Modalities (`age_type`)**:
   - `1`: Calendar aging (20,442 EOC rows)
   - `2`: Cyclic aging (556,586 EOC rows)
   - `3`: Driving profile aging — WLTP Class 3b (709,584 EOC rows)

---

## 3. NASA PCoE Operational Time-Series Dataset — Detailed Breakdown

- **Total Batteries**: 34 (`B0005` to `B0056`)
- **Discharge Cycles**: 2,794 total (2,714 valid with Capacity > 0.05 Ah; 80 zero/aborted capacity cycles)
- **Continuous Time-Series Rows**:
  - Charge profiles: 6,512,876 rows
  - Discharge profiles: 770,070 rows
  - Impedance sweeps: 93,888 rows
- **Sampling Interval**: Median `9.375 s`
- **Measured Ranges**:
  - Voltage: `-0.001 V` to `8.393 V`
  - Current: `-4.509 A` to `1.536 A` (negative = discharging, positive = charging)
  - Temperature: `2.85 °C` to `69.87 °C`
- **Cell-Level Telemetry Availability**: Both datasets test single cells individually in multi-channel testbeds (no multi-cell series/parallel BMS pack voltage/cell-balancing logs exist). Therefore, pack-level SoP and multi-cell pack balancing are explicitly marked as unavailable/single-cell-equivalent unless grouped by parameter cohort.
