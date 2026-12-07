# NASA Li-ion Battery Aging Dataset — Complete Technical Exploration

## 1. Dataset Overview & Source Inventory
- **Source Directory**: `data/raw/nasa_battery/cleaned_dataset/`
- **Contents**:
  - `metadata.csv`: **7,565** experimental operation records (`charge`, `discharge`, `impedance`) across **34** 18650 Li-ion cells (`B0005`–`B0056`).
  - `data/`: **7,565** individual CSV waveform/sweep files (`00001.csv`–`07565.csv`), totaling **7,376,834** rows.
  - `extra_infos/`: **9** official NASA experimental protocol README files (`README_05_06_07_18.txt` through `README_53_54_55_56.txt`).
- **Rated Nominal Capacity**: **2.0 Ah** across all 34 18650 Li-ion cells (per `extra_infos/README_*.txt`).
- **Sign Convention**:
  - **Discharge CSVs**: `Current_measured < 0` (battery output current leaving cell, down to `-4.039 A`), `Current_load > 0` (load draw magnitude). Instantaneous discharge power magnitude is `P_dis(t) = Voltage_measured(t) × (-Current_measured(t))`, while signed power `V × I` is negative during discharge and positive during charge.
  - **Charge CSVs**: `Current_measured > 0` during CC-CV charging (up to `+1.536 A`), with brief pre-charge/cutoff transients.

---

## 2. File Formats, Schemas, and Measurement Units

### A. `metadata.csv` (7,565 rows × 10 columns)
| Column | Type | Unit / Format | Description |
|---|---|---|---|
| `type` | string | `charge \| discharge \| impedance` | Operation type (`2,815` charge, `2,794` discharge, `1,956` impedance) |
| `start_time` | string | `[YYYY M D H M S]` | MATLAB date vector string; all **7,565/7,565** parse cleanly to timestamps |
| `ambient_temperature` | int | `°C` | Chamber ambient temperature (`4, 22, 24, 43, 44 °C`) |
| `battery_id` | string | `B0005`–`B0056` | Cell identifier (34 distinct cells) |
| `test_id` | int | index | Test index within experiment |
| `uid` | int | `1`–`7565` | Global chronological sequence ID (`0` batteries out-of-order vs `start_time`) |
| `filename` | string | `NNNNN.csv` | Reference CSV in `data/` |
| `Capacity` | float | `Ah` | Integrated discharge capacity to cutoff voltage (discharge rows only; 25 NaNs, 55 `<= 0.05 Ah`) |
| `Re` | float | `Ohm` (`Ω`) | Estimated electrolyte resistance from EIS Nyquist fit (impedance rows only; 9 NaNs) |
| `Rct` | float | `Ohm` (`Ω`) | Estimated charge-transfer resistance from EIS Nyquist fit (impedance rows only; 9 NaNs) |

### B. Charge Waveform CSVs (`2,815` files, `6,512,876` rows, median `dt = 4.797 s`)
- Columns: `Voltage_measured` (V), `Current_measured` (A), `Temperature_measured` (°C), `Current_charge` (A), `Voltage_charge` (V), `Time` (s).

### C. Discharge Waveform CSVs (`2,794` files, `770,070` rows, median `dt = 11.469 s`)
- Columns: `Voltage_measured` (V), `Current_measured` (A), `Temperature_measured` (°C), `Current_load` (A), `Voltage_load` (V), `Time` (s).

### D. Impedance Sweep CSVs (`1,956` files, `93,888` rows, 0.1 Hz – 5 kHz)
- Columns: `Sense_current` (complex A), `Battery_current` (complex A), `Current_ratio` (complex), `Battery_impedance` (complex Ω), `Rectified_Impedance` (complex Ω).

---

## 3. Experimental Groups & Documented End-of-Life (EoL) Definitions

From `extra_infos/README_*.txt`, the 34 cells fall into **9 experimental cohorts** with distinct temperatures, load profiles, cutoff voltages, and documented EoL criteria:

| Cohort | Batteries | Ambient (°C) | Discharge Profile & Cutoffs | Documented EoL Target | Key Experimental Notes |
|---|---|---:|---|---|---|
| **1** | `B0005, B0006, B0007, B0018` | `24` | 2 A CC to `2.7, 2.5, 2.2, 2.5 V` | **30% fade (`1.4 Ah`)** | Classic complete run-to-failure room-temp trajectories (`132–168` cycles) |
| **2** | `B0025, B0026, B0027, B0028` | `24` | 0.05 Hz, 4 A 50% duty square wave to `2.0, 2.2, 2.5, 2.7 V` | Not reached | Stopped early at `28` cycles (`1.72–1.77 Ah`); right-censored |
| **3** | `B0029, B0030, B0031, B0032` | `43` | 4 A CC to `2.0, 2.2, 2.5, 2.7 V` | Not reached | Stopped early at `40` cycles (`1.56–1.67 Ah`); **EIS run at 43 °C** |
| **4** | `B0033, B0034, B0036` | `24` | 4 A (`B0033–34` to `2.0, 2.2 V`), 2 A (`B0036` to `2.7 V`) | **20% fade (`1.6 Ah`)** | `197` cycles; initial runs show conditioning/low-capacity outliers |
| **5** | `B0038, B0039, B0040` | `24 & 44` | Multiple loads (`1, 2, 4 A`) to `2.2, 2.5, 2.7 V` | **20% fade (`1.6 Ah`)** | `47` cycles; mixed `24 °C` / `44 °C` discharge, `24 °C` EIS |
| **6** | `B0041, B0042, B0043, B0044` | `4` (meta: `4 & 22`) | `4 A` & `1 A` to `2.0, 2.2, 2.5, 2.7 V` | **30% fade (`1.4 Ah`)** | Several low-capacity aborted runs documented in README |
| **7** | `B0045, B0046, B0047, B0048` | `4` | 1 A CC to `2.0, 2.2, 2.5, 2.7 V` | **30% fade (`1.4 Ah`)** | `69–70` valid cycles; `B0045` starts at `1.082 Ah` due to 4 °C cold capacity depression |
| **8** | `B0049, B0050, B0051, B0052` | `4` | 2 A CC to `2.0, 2.2, 2.5, 2.7 V` | **Software crash** | Control software crashed (`4–24` valid runs); **corrupt `V` & `Re/Rct` in `B0050`/`B0052`** |
| **9** | `B0053, B0054, B0055, B0056` | `4` | 2 A CC to `2.0, 2.2, 2.5, 2.7 V` | **30% fade (`1.4 Ah`)** | `55–102` valid cycles; cold 4 °C initial deliverable capacity `0.74–1.07 Ah` (< `1.4 Ah`) |

---

## 4. Complete 34-Battery Measurement Inventory

| Battery | Chg | Dis (Valid/Tot) | Imp (Valid/Tot) | Dis Amb (°C) | Imp Amb (°C) | Cap First → Last (Ah) | Cap Max / Min (Ah) | Re Range (mΩ) | Rct Range (mΩ) |
|---|---:|---:|---:|---|---|---|---|---|---|
| `B0005` | 170 | 168 / 168 | 278 / 278 | `[24]` | `[24]` | 1.8565 → 1.3251 | 1.8565 / 1.2875 | 43.6 – 63.5 | 64.9 – 89.8 |
| `B0006` | 170 | 168 / 168 | 278 / 278 | `[24]` | `[24]` | 2.0353 → 1.1857 | 2.0353 / 1.1538 | 59.1 – 79.1 | 78.0 – 106.7 |
| `B0007` | 170 | 168 / 168 | 278 / 278 | `[24]` | `[24]` | 1.8911 → 1.4325 | 1.8911 / 1.4005 | 35.9 – 67.3 | 60.1 – 93.6 |
| `B0018` | 134 | 132 / 132 | 53 / 53 | `[24]` | `[24]` | 1.8550 → 1.3411 | 1.8550 / 1.3411 | 59.1 – 66.1 | 83.8 – 102.3 |
| `B0025` | 31 | 28 / 28 | 21 / 21 | `[24]` | `[24]` | 1.8470 → 1.7678 | 1.8490 / 1.7678 | 46.7 – 50.6 | 65.0 – 105.9 |
| `B0026` | 31 | 28 / 28 | 21 / 21 | `[24]` | `[24]` | 1.8133 → 1.7688 | 1.8165 / 1.3863 | 88.2 – 92.7 | 104.2 – 137.9 |
| `B0027` | 31 | 28 / 28 | 21 / 21 | `[24]` | `[24]` | 1.8233 → 1.7701 | 1.8233 / 1.7701 | 85.5 – 107.2 | 109.5 – 139.3 |
| `B0028` | 31 | 28 / 28 | 21 / 21 | `[24]` | `[24]` | 1.8047 → 1.7172 | 1.8048 / 1.7172 | 78.0 – 82.0 | 97.7 – 134.4 |
| `B0029` | 40 | 40 / 40 | 17 / 17 | `[43]` | `[43]` | 1.6975 → 1.6121 | 1.8447 / 1.6121 | 27.1 – 28.9 | 39.5 – 44.7 |
| `B0030` | 40 | 40 / 40 | 17 / 17 | `[43]` | `[43]` | 1.6561 → 1.5628 | 1.7816 / 1.5628 | 63.2 – 65.3 | 74.1 – 77.3 |
| `B0031` | 40 | 40 / 40 | 17 / 17 | `[43]` | `[43]` | 1.6667 → 1.6673 | 1.8329 / 1.6667 | 39.1 – 41.7 | 50.1 – 53.8 |
| `B0032` | 40 | 40 / 40 | 17 / 17 | `[43]` | `[43]` | 1.7049 → 1.6358 | 1.8940 / 1.6358 | 69.8 – 74.6 | 77.0 – 83.7 |
| `B0033` | 197 | 197 / 197 | 92 / 92 | `[24]` | `[24]` | 0.0684 → 1.3153 | 1.8851 / 0.0684 | 74.6 – 145.6 | 96.7 – 169.7 |
| `B0034` | 197 | 197 / 197 | 92 / 92 | `[24]` | `[24]` | 0.7459 → 1.2803 | 1.8203 / 0.7459 | 119.7 – 129.3 | 140.6 – 157.8 |
| `B0036` | 197 | 197 / 197 | 92 / 92 | `[24]` | `[24]` | 1.0020 → 1.5591 | 2.4441 / 1.0020 | 100.7 – 106.6 | 121.7 – 148.8 |
| `B0038` | 47 | 47 / 47 | 28 / 28 | `[24, 44]` | `[24]` | 0.8981 → 1.5301 | 1.7864 / 0.8981 | 107.4 – 156.4 | 155.7 – 194.2 |
| `B0039` | 47 | 47 / 47 | 28 / 28 | `[24, 44]` | `[24]` | 0.1190 → 1.3153 | 1.7716 / 0.1190 | 96.5 – 118.5 | 115.0 – 148.0 |
| `B0040` | 47 | 47 / 47 | 28 / 28 | `[24, 44]` | `[24]` | 0.6735 → 0.5570 | 1.7341 / 0.4258 | 116.2 – 139.3 | 132.7 – 149.9 |
| `B0041` | 67 | 32 / 67 | 29 / 29 | `[4]` | `[24]` | 0.0556 → 0.8365 | 1.2156 / 0.0556 | 51.8 – 62.9 | 181.8 – 220.7 |
| `B0042` | 113 | 111 / 112 | 50 / 50 | `[4, 22]` | `[24]` | 1.7287 → 1.3375 | 1.7315 / 0.0622 | 73.2 – 87.0 | 109.0 – 256.6 |
| `B0043` | 113 | 111 / 112 | 50 / 50 | `[4, 22]` | `[24]` | 1.7138 → 1.2768 | 1.7138 / 0.0565 | 58.2 – 83.8 | 95.4 – 245.7 |
| `B0044` | 113 | 111 / 112 | 50 / 50 | `[4, 22]` | `[24]` | 1.6865 → 1.2486 | 1.6865 / 0.0551 | 75.0 – 90.4 | 119.1 – 265.5 |
| `B0045` | 72 | 70 / 72 | 40 / 40 | `[4]` | `[24]` | 1.0820 → 0.6069 | 1.0820 / 0.6069 | 65.0 – 79.0 | 204.0 – 268.9 |
| `B0046` | 72 | 69 / 72 | 40 / 40 | `[4]` | `[24]` | 1.7282 → 1.1538 | 1.7282 / 1.1237 | 75.6 – 91.9 | 182.7 – 250.8 |
| `B0047` | 72 | 69 / 72 | 40 / 40 | `[4]` | `[24]` | 1.6743 → 1.1567 | 1.6743 / 1.1060 | 52.8 – 75.9 | 164.7 – 247.9 |
| `B0048` | 72 | 69 / 72 | 40 / 40 | `[4]` | `[24]` | 1.6580 → 1.2231 | 1.6580 / 1.1577 | 74.9 – 85.0 | 194.7 – 254.7 |
| `B0049` | 25 | 24 / 25 | 4 / 12 | `[4]` | `[24]` | 0.8584 → 0.6914 | 2.3786 / 0.6914 | 43.3 – 75.9 | 106.8 – 161.8 |
| `B0050` | 25 | 19 / 25 | 12 / 12 | `[4]` | `[24]` | 0.8631 → 0.2781 | 2.6401 / 0.0766 | **-9.69e17** – 179.8 | -209,108 – **2.06e18** |
| `B0051` | 25 | 24 / 25 | 11 / 12 | `[4]` | `[24]` | 0.6435 → 0.6778 | 2.3309 / 0.6435 | 63.9 – 86.6 | 151.9 – 218.4 |
| `B0052` | 25 | 4 / 25 | 12 / 12 | `[4]` | `[24]` | 0.8607 → 1.3516 | 1.4183 / 0.8607 | **-1.27e8** – **448,229** | 173.4 – **7.26e7** |
| `B0053` | 55 | 55 / 56 | 26 / 26 | `[4]` | `[24]` | 1.0691 → 1.0103 | 1.1541 / 0.9801 | 99.4 – 103.8 | 150.0 – 171.1 |
| `B0054` | 102 | 102 / 103 | 48 / 48 | `[4]` | `[24]` | 0.7399 → 0.8374 | 1.1665 / 0.7399 | 98.0 – 107.3 | 162.1 – 221.9 |
| `B0055` | 102 | 102 / 102 | 48 / 48 | `[4]` | `[24]` | 0.7990 → 0.9908 | 1.3199 / 0.7990 | 94.3 – 101.6 | 148.3 – 234.7 |
| `B0056` | 102 | 102 / 102 | 48 / 48 | `[4]` | `[24]` | 0.7853 → 1.1291 | 1.3444 / 0.7853 | 100.0 – 108.9 | 167.1 – 242.4 |

---

## 5. Feasibility Assessment for Every Requested Prediction & KPI

| Category | Supported by NASA? | Scientific Basis & Constraints |
|---|---|---|
| **A. Battery Health (SoH, Cap, Fade, Trends)** | **Yes (Full)** | Track both `soh_nominal_pct = 100 * Cap / 2.0` (matches NASA's 1.4/1.6 Ah EoL definitions) and `soh_initial_pct = 100 * Cap / initial_valid_cap_Ah` (accounts for 4 °C cold capacity depression and cell-to-cell initial variance). Never interchange `2.0 Ah` nominal with measured initial capacity. |
| **B. Remaining Useful Life (RUL)** | **Yes (With Censoring & Cohort Scope)** | NASA documents run-to-failure EoL on Cohort 1 (`1.4 Ah` / 70% nominal), Cohort 4–5 (`1.6 Ah` / 80% nominal), and Cohort 6–9 (`1.4 Ah`). However, `B0025–32` are right-censored (`28–40` cycles), `B0049–52` crashed, and cold 4 °C cells (`B0045, B0053–56`) start below `1.4 Ah` due to cold polarization rather than permanent degradation. RUL supervision must use **valid uncensored trajectories** and explicitly communicate censoring & cold-test limitations! |
| **C. Voltage Forecasting** | **Yes (Full)** | Continuous `Voltage_measured(t)` across 770,070 discharge rows + 6,512,876 charge rows (`median dt = 11.47 s` discharge). Supports multi-step future voltage forecasting (`t + k` steps) with chronological & battery-wise validation. |
| **D. Current Forecasting** | **Yes (Full, With Load-Profile Context)** | Continuous `Current_measured(t)` & `Current_load(t)` across CC, square-wave (`B0025–28`), and multi-level load profiles (`B0038–44`), with uncertainty communicated for load-step transitions. |
| **E. Power Analytics (`P = V × I`)** | **Yes (Full)** | Exact instantaneous power `P_dis(t) = Voltage_measured(t) × (-Current_measured(t))` (respecting negative discharge current sign) and future power forecasting (`t + k`). Actual power displayed separately from predicted power. |
| **F. Energy Analytics (`E = ∫ P dt`)** | **Yes (Full)** | Trapezoidal numerical integration using actual uneven sampling intervals `dt_s` (`E = ∫ P(t) dt / 3600` Wh), separating charging energy (`2,815` files) and discharging energy (`2,794` files), plus Remaining Cycle Energy forecasting. |
| **G. Temperature Forecasting** | **Yes (Full)** | Continuous `Temperature_measured(t)` (`2.9–69.9 °C`) driven by `I²R` self-heating, `Voltage_measured`, `Current_measured`, `Power`, operating state, and `ambient_temperature`. |
| **H. Resistance & Impedance Analysis** | **Yes (Condition-Aware)** | Valid `Re` and `Rct` available on `1,943` clean impedance runs (excluding `B0050`/`B0052` divergence and `9` NaNs). **Crucial rule**: `B0029–32` EIS was measured at `43 °C`, while all other cells were measured at `24 °C` — condition-aware tracking (`imp_ambient_temp_c` + within-cell relative growth `%`) is mandatory. |
| **I. Efficiency Analytics** | **Yes (Cycle-Level Paired)** | **2,492** matched consecutive `charge -> discharge` pairs across all 34 cells yield trapezoidal **Coulombic Efficiency** (median `99.60%`) and **Energy Efficiency** (median `82.21%`). Partial/unmatched cycles where `Q_chg < 0.5 Ah` or `CE > 105%` (unequal prior SoC window) must be flagged rather than averaged blindly. |
| **J. Anomaly Detection** | **Yes (Hybrid ML + Rules)** | Combines Isolation Forest (trained on normal NASA training observations) with deterministic engineering rules and data-quality guards (`B0050`/`B0052` voltage/EIS crashes, aborted low-capacity cycles, thermal excursions, resistance surges, abnormal capacity drops). |
