# NASA PCoE Li-ion Battery Dataset — Data Quality Audit Report

## 1. Executive Summary
Inspection of all **7,565** metadata records and **7,565** individual CSV time-series files (`7,376,834` rows) in `data/raw/nasa_battery/cleaned_dataset/` uncovered **6 critical data-quality phenomena** that must be handled explicitly (never fabricated or blindly deleted) in the consolidated NASA pipeline.

---

## 2. Structural & Temporal Integrity

1. **`metadata.csv` Ordering**:
   - `uid` runs monotonically `1..7565` and matches `start_time` chronological ordering within all `34/34` batteries (`0` out-of-order batteries when sorted by `uid`), though explicit sorting by `(battery_id, uid)` is enforced before any cycle indexing.
   - All `7,565` `start_time` MATLAB date-vector strings parse cleanly with `0` unparseable timestamps.
2. **Time-Series Integrity Across 7,565 CSVs**:
   - Zero-length CSV files: **0**.
   - Non-monotonic `Time` files: **0**.
   - Duplicate `Time` timestamps: **0** across all `2,815` charge files (`6,512,876` rows) and **0** across all `2,794` discharge files (`770,070` rows).
   - Sampling intervals (`dt`): uneven hardware sampling — median **`4.797 s`** (`2.672–10.922 s`) for charge and **`11.469 s`** (`9.344–18.718 s`) for discharge. Trapezoidal energy/charge integration MUST use per-sample `dt_s = diff(Time)`, never a constant assumed sample rate.

---

## 3. Missing Values Audit

| File Type | Files | Total Rows | Missing Values | Affected Columns |
|---|---:|---:|---:|---|
| `metadata.csv` | 1 | 7,565 | 25 `Capacity` (discharge), 9 `Re`, 9 `Rct` (impedance) | Expected structural nulls on non-matching operation types + 25 aborted discharges + 9 failed EIS fits (`B0049`: 8, `B0051`: 1) |
| `charge/*.csv` | 2,815 | 6,512,876 | **771** | `Voltage_measured` (257), `Current_measured` (257), `Temperature_measured` (257) |
| `discharge/*.csv` | 2,794 | 770,070 | **0** | None (`0` NaNs across all discharge waveforms) |
| `impedance/*.csv` | 1,956 | 93,888 | **17,604** | `Rectified_Impedance` only (0 missing in `Battery_impedance`, `Sense_current`, `Battery_current`, `Current_ratio`) |

---

## 4. Invalid, Aborted, and Divergent Sensor/Fit Records

1. **Zero / Aborted Discharge Capacities (`80` of `2,794` discharge runs)**:
   - `25` discharge runs have `Capacity = NaN` and `55` have `Capacity <= 0.05 Ah` (concentrated in `B0041` [35], `B0052` [21], `B0050` [6], `B0046–48` [3 each], `B0045` [2], `B0042–44, B0049, B0051, B0053, B0054` [1 each]).
   - **Action**: Flag as `Data Quality Error / Aborted Cycle`; exclude from supervised SoH/RUL target fitting while preserving raw counts in data-quality diagnostics.
2. **Corrupted EIS Circuit Fits (`B0050` and `B0052`)**:
   - `B0050`: `Re` reaches **`-9.689e17 mΩ`** and `Rct` spans **`-209,108 mΩ` to `+2.056e18 mΩ`**.
   - `B0052`: `Re` spans **`-1.272e8 mΩ` to `448,229 mΩ`** and `Rct` reaches **`+7.257e7 mΩ`**.
   - **Root Cause**: Documented in `README_49_50_51_52.txt` (*"experiments were carried out until the experiment control software crashed"*).
   - **Gap in Existing `src/data/preprocessing.py`**: Existing code did NOT filter negative/divergent `Re`/`Rct`, allowing unphysical `Re`/`Rct` values to propagate into `nasa_cycle_summaries.parquet` and `nasa_power_features.parquet`.
   - **Action**: Enforce physical plausibility bounds (`0 < Re < 1.0 Ω` and `0 < Rct < 2.0 Ω`) before causal forward-fill; flag out-of-bounds fits as `DQ_IMPEDANCE_FIT_INVALID`.
3. **Voltage / Current Crash & Deep-Cutoff Excursions**:
   - **Charge CSVs**: `37` files exceed `4.5 V` (up to `8.393 V`) and `31` fall below `1.5 V` (down to `-0.001 V`), primarily in `B0050` during control-software failure; `I` spans `-4.509 A` to `+1.536 A`.
   - **Discharge CSVs**: `3` files exceed `4.5 V` (`B0036/03792.csv` `4.519 V`, `B0050/04329.csv` `4.536 V`, `B0050/04333.csv` `4.542 V`), and `36` files drop below `1.5 V` (e.g., `B0033` deep cutoffs down to `0.193 V`).
   - **Action**: Flag `V > 4.4 V` or `V < 1.5 V` as data-quality / deep-cutoff events; exclude `B0049–B0052` crashed segments from clean supervised training while retaining anomaly test coverage.
4. **Conditioning / Low-Capacity Early Cycles & Cold-Soak Capacity Depression**:
   - In `B0033, B0034, B0036, B0038, B0039, B0040, B0041, B0049–52, B0054–56`, the initial discharge run (`cap_first` = `0.056–1.002 Ah`) is much lower than subsequent cycles (`cap_max` = `1.17–2.44 Ah`), causing naive `Capacity / Capacity[0]` normalization to produce `>120%–1900%` SoH!
   - At `4 °C` (`B0045–56`), cold electrolyte/solid-state diffusion limits initial deliverable capacity to `1.07–1.73 Ah` (`53–86%` of the `2.0 Ah` datasheet nominal rating).
   - **Action**: Compute **both** `soh_nominal_pct` (referenced strictly to `2.0 Ah` rated capacity) and `soh_initial_pct` (referenced strictly to the cell's validated first full-discharge baseline, skipping initial partial/conditioning glitches `< 0.85 * median(next 3 cycles)` and flagging `raw_soh > 110%`).
5. **Inconsistent EIS Test Temperatures**:
   - `1,888` EIS sweeps were recorded at `24 °C` (including cells cycled at `4 °C`, `22 °C`, and `44 °C`!), whereas **`68` EIS sweeps (`B0029–B0032`) were recorded at `43 °C`**.
   - **Action**: Store `imp_ambient_temp_c` alongside `last_Re_Ohm` / `last_Rct_Ohm`, compute within-cell relative resistance growth (`re_growth_pct`, `rct_growth_pct`) against that cell's own baseline, and prevent direct unconditioned raw-`Rct` comparison between `43 °C` and `24 °C` EIS runs.
6. **Efficiency Window Mismatches (`CE > 105%`)**:
   - Across `2,492` matched `charge -> discharge` pairs, 5th–95th percentile Coulombic Efficiency is `97.36%–103.58%`. Values `> 102%` occur when a discharge starts from a higher SoC or lower load after a partial prior cycle. Efficiency KPIs are reported only on full matched cycles (`0.5 Ah <= Q_chg <= 3.0 Ah`, `50% <= CE <= 105%`, `40% <= EE <= 100%`) and flagged otherwise.
