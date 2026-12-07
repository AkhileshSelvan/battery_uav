# Phase 1: Data Quality Audit Report

## 1. Kaggle Result Data V2 — Quality Findings

1. **Empty Slot Files**:
   - 12 files in `cell_eocv2` and `cell_eisv2` (`P000_0_S20_C00` – `P000_0_S20_C11`) contain header rows only (0 observations). These correspond to slave `S20` reversible-loss side-experiment slots whose main lifecycle records live under their primary `Pxxx` cell files.
2. **Missing Values (`cell_eocv2`)**:
   - `cap_aged_est_Ah`, `soh_cap`, `coulomb_efficiency`, `energy_efficiency` are `NaN` on `cyc_condition == 0` (53,268 rows, non-full/pause transitions) and on partial operational cycles lacking full capacity estimation (total missing `cap_aged_est_Ah`: 708,933).
3. **Duplicates (`cell_eocv2`)**:
   - Exact duplicate rows: **0**
   - Duplicate `(cell_key, timestamp_s, sd_block_id)` keys: **0**
4. **Invalid / Out-of-Range & Fault Records**:
   - Raw `soh_cap < 0%`: 114 rows (artifact of author's `(cap - 1.5)/1.5` scaling when capacity falls below 1.5 Ah, **not** invalid measurements — genuine severe degradation!).
   - Raw `soh_cap > 105%`: 10 rows (all occur during noisy `cyc_condition == 1` operational cycles or check-up anomalies; verified against `cyc_condition == 2`).
   - Temperature out of plausible limits (`[-5, 48.5] °C`): 0 rows.
   - Known BMS permanent shutoff faults documented in `Readme v2.pdf`: `P012_1`, `P015_3`, `P016_1` experienced ~10 K abnormal temperature rise and overcharge cutoff in CU 24. Preserved for anomaly detection!
5. **EIS Validity (`cell_eisv2`)**:
   - Out of 40,615 unique EIS snapshots, **40,536** have `valid == 1` and **79** have `valid == 0` (must be filtered for clean impedance modeling while flagged in quality checks).
6. **Pulse Resistance (`cell_plsv2`)**:
   - Missing `r_ref_10ms_mOhm`: 0; Missing `r_ref_1s_mOhm`: 0.
   - Observed range: `r_ref_10ms_mOhm` = [14.58, 73.75] mOhm; `r_ref_1s_mOhm` = [14.80, 104.62] mOhm.

## 2. NASA PCoE Dataset — Quality Findings

1. **Unsorted `metadata.csv`**:
   - Rows in `metadata.csv` are NOT strictly ordered chronologically within each battery; sorting by `uid` (and parsed `start_time`) is mandatory before computing cycle numbers or lag features.
2. **Corrupt / Aborted Discharge Capacities**:
   - 80 discharge entries have `Capacity <= 0.05 Ah` or `NaN` (e.g., premature cutoff/aborted tests in `B0042`–`B0054`). These must be excluded from capacity degradation targets and flagged as data-quality/incomplete-cycle events rather than blindly interpolated.
3. **Time-Series Integrity**:
   - Zero-length CSV files: 0
   - Files with non-monotonic `Time`: 0
   - Total missing values in time-series CSVs: 18375
4. **Sign Convention**:
   - In NASA discharge CSVs, `Current_measured < 0` (discharging) and `Current_load > 0`. Instantaneous electrical power output magnitude is `|V × I|`, while signed power `P(t) = V_measured(t) × Current_measured(t)` is negative during discharge and positive during charge.
