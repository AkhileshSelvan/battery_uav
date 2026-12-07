# Battery Intelligence Platform (NASA Li-Ion Cell Prognostics)

An end-to-end **predictive battery health, remaining useful life (RUL), operational forecasting, anomaly screening, and plain-English diagnostics** web application built exclusively on the **NASA Ames PCoE Li-ion Battery Aging Dataset** (`34` 18650 cells: `B0005`–`B0056`).

> **Single-Source-of-Truth Dataset:** This platform runs exclusively on verified NASA PCoE cell measurements (`7,565` experimental runs, `2,714` valid discharges, `759,023` time-series samples). Legacy mixed-dataset experiments are archived in `archive/` and excluded from production training, inference, APIs, and UI ([`reports/dataset_comparison.md`](reports/dataset_comparison.md)).

---

## 1. What the Dashboard Does (Plain-English Overview)

1. **Cell Health & Telemetry Summary (`Recorded` vs. `Derived`):**
   - Clearly separates **Recorded** sensor values (`Usable Capacity Ah`, `Terminal Voltage V`, `Load Current A`, `Surface Temperature °C`, `Internal Resistance Re / Rct mΩ`) from **Derived** engineering metrics (`Battery Health % vs. Initial`, `Battery Health % vs. Rated 2.0 Ah`, `Instantaneous Power P = V × I`, `Energy ∫P dt`, and `Charge / Energy Efficiency %`).
2. **34-Cell Health Matrix (Safety Tiers):**
   - **Safe (Green):** `Health ≥ 85%` and clean sensor records.
   - **Medium (Amber):** `75% ≤ Health < 85%` (approaching the `80%` End-of-Life threshold).
   - **Unsafe (Red):** `Health < 75%` or quarantined due to corrupted source logs.
3. **Predictive Forecasts & 90% Expected Ranges:**
   - Forecasts **Future Battery Health (%)**, **Future Usable Capacity (Ah)** across `+5` to `+30` cycles, **Remaining Useful Life (Cycles to 80% EoL)**, and **+10-step operational profiles** (`~93–203 s` ahead depending on cell sampling rate: `Voltage`, `Current`, `Power`, `Remaining Cycle Energy`, and `Temperature`) with calibrated **90% prediction intervals** and plain-English **Key Forecast Drivers**.
4. **Mission / Load Eligibility (`READY` · `REVIEW REQUIRED` · `NO-GO`):**
   - Checks whether the selected cell meets real energy, power, temperature, and health requirements across three load profiles (`Light Duty 1 A`, `Standard Duty 2 A`, `Heavy Load 4 A`), displaying the **Safe Energy Reserve Margin (`25% READY` threshold)**, **Estimated Runtime (`min`)**, and **Limiting Factor**.
5. **Interactive Cycle Replay, Fleet Comparison & Printable Report:**
   - **Aging Cycle Replay (`Play / Pause`, `1× / 5×`):** Steps smoothly through real historical cycles with a synchronized vertical cursor moving across degradation curves.
   - **Fleet Comparison Tab:** Visualizes thermal impact (`4 °C` vs. `22–24 °C` vs. `43–44 °C`), **Health vs. Internal Resistance** correlation, and a filterable 34-cell directory.
   - **Print Report:** Generates an A4 Executive Inspection Dossier (`Print / Save PDF`).

---

## 2. Understanding Status & Data-Quality Flags (Client Guide)

The dashboard includes built-in safety guardrails so corrupted lab files or physical edge cases never produce fake or misleading predictions:

| Flag / Pill in Dashboard | Meaning & Physical Cause | How the Platform Handles It |
|---|---|---|
| **`SYSTEM ONLINE · NORMAL`** (Green) | Selected cell is above `85%` health with normal resistance and thermal behavior. | Normal operation and routine logging. |
| **`INSPECTION RECOMMENDED` / `MONITORING REQUIRED`** (Amber) | Health has reached `≤ 80%` (or `80%–85%` / `Re` growth `≥ 25%` / elevated fade rate). | Continue monitoring closely; schedule resistance/capacity checkup. |
| **`ENGINEERING REVIEW REQUIRED`** (Red) | Health fell to `≤ 75%`, resistance surged `≥ 50%`, thermal fault triggered, or cell log is quarantined. | Advises retirement or bench inspection; eligibility becomes `NO-GO`. |
| **`Testbed Software Crash Cohort`** (`B0049`, `B0050`, `B0051`, `B0052`) | **Not a bug in this dashboard.** In NASA's original lab testbed (`extra_infos/README_49_50_51_52.txt`), the experiment control software crashed on these 4 cold-chamber cells, leaving physically impossible impedance fits (`Re` down to `-9.69e17 mΩ` in `B0050`, `448,229 mΩ` in `B0052`) and discharge voltage spikes (`> 4.5 V`). | Instead of feeding corrupted sensor data into ML models and guessing fake health numbers, the system **automatically quarantines these 4 cells** (`NO-GO` + withheld Health/RUL forecasts). All other **30 cells** run normal forecasts. |
| **`Early Voltage Cutoffs`** (e.g., `B0041` — `35` events) | Genuine cold/high-load voltage collapses where terminal voltage hit cutoff (`≤ 2.8 V`) prematurely with `≤ 0.05 Ah` delivered. | Separated from slow chemical capacity fade and surfaced cleanly as reliability events (disqualifies `Heavy Load 4 A`). |
| **`Partial Lab Stops`** (`Data Verified · Audit`) | Incomplete mid-cycle stops (`> 2.8 V`, recorded as `0 Ah` in raw metadata, e.g., `1` cycle in `B0042`). | Quietly omitted from permanent capacity fade curves so Health (`%`) stays mathematically true. |
| **`Ongoing / Above 80% Limit`** (Right-Censored) | Lab test ended before the cell ever dropped below `80%` End-of-Life (`14` cells). | Never invents synthetic failure dates; RUL upper-bound consistency is verified separately (`75.7%`). |

---

## 3. Model Validation & Verified Accuracy

- **Zero-Leakage Splitting:** `27` development cells (`5-fold` battery-wise `GroupKFold` CV + OOF split conformal calibration) and **`7` untouched held-out test cells** (`B0007`, `B0018`, `B0028`, `B0032`, `B0044`, `B0048`, `B0055`), plus chronological within-battery splits (`70% / 15% / 15%`).
- **Held-Out Test Results ([`reports/nasa_final_model_evaluation.md`](reports/nasa_final_model_evaluation.md)):**
  - **Future SoH Forecasting:** `Test MAE = 1.85%`, `RMSE = 2.41%`, `R² = 0.9108` (`99.4%` conformal coverage)
  - **Capacity Degradation:** `Test MAE = 0.0344 Ah`, `RMSE = 0.0441 Ah`, `R² = 0.9676` (`99.8%` coverage)
  - **Remaining Useful Life (RUL):** `Test MAE = 16.80 cycles`, `RMSE = 19.94 cycles`, `R² = 0.6334` (`±38.42` cycles, `94.1%` coverage)
  - **Operational `+10-Step` Forecasts (`~93–203 s` ahead, vs. Persistence Baseline `y(t+10 steps)=y(t)`):**
    - Voltage: `R² = 0.8181` (vs. `0.6849` persistence; Chronological `0.9530`)
    - Current: `R² = 0.8506` (vs. `0.7944` persistence; Chronological `0.9725`)
    - Power (`P = V × I`): `R² = 0.9376` (vs. `0.8658` persistence; Chronological `0.9889`)
    - Remaining Energy: `R² = 0.9969` (Chronological `0.9951`)
    - Temperature: `R² = 0.9988` (vs. `0.9963` persistence; Chronological `0.9990`)
  - **Per-Regime Anomaly Calibration:** Calibrated strictly on clean `dev` cycles per ambient chamber (`4 °C`, `22–24 °C`, `43 °C`); held-out test statistical outlier rate is **`4.98%`** alongside deterministic engineering & data-quality rules.

---

## 4. Repository Structure & Technical Reports

- `src/data/`, `src/features/`, `src/models/`, `src/evaluation/`, `src/nlp/` — NASA ingestion, causal features, GroupKFold/conformal trainers, SHAP attribution, and validated Jinja2 NLP engine.
- `backend/` — FastAPI server (`routes/api.py`, `services/nasa_service.py`, SQLite prediction logging).
- `frontend/` — Next.js 15 + TypeScript + Tailwind + Recharts dashboard.
- `tests/` — Automated pytest verification (`tests/test_api.py`, `tests/test_data_and_leakage.py`, `tests/test_models_and_nlp.py`).
- `artifacts/models/` — All **9 pre-trained production `.joblib` models** (~`28 MB` total).
- `reports/` — Full audit & benchmark suite:
  - [`reports/dataset_comparison.md`](reports/dataset_comparison.md)
  - [`reports/nasa_dataset_exploration.md`](reports/nasa_dataset_exploration.md)
  - [`reports/nasa_data_quality.md`](reports/nasa_data_quality.md)
  - [`reports/nasa_feature_dictionary.csv`](reports/nasa_feature_dictionary.csv)
  - [`reports/nasa_model_comparison.csv`](reports/nasa_model_comparison.csv) & [`reports/nasa_final_model_evaluation.md`](reports/nasa_final_model_evaluation.md)

---

## 5. Quick Start (Run Locally)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
cd frontend; npm install; cd ..
```

### 2. Prepare Processed Data
All **9 production `.joblib` models** are already included in `artifacts/models/` (no retraining needed). Because `data/processed/nasa_ts_forecast_features.parquet` (`141.4 MB`) exceeds GitHub's `100 MB` file limit, either extract `nasa_release_assets.zip` (built via `python scripts/build_release_bundle.py`) or regenerate `data/processed/` in `< 1 min` from the NASA dataset:
```powershell
python -m src.data.preprocessing
python -m src.features.engineering
```

*(Optional — retrain all models & run tests:)*
```powershell
python -u -m src.models.train_all
pytest -v
```

### 3. Start Backend & Frontend
Terminal 1 (FastAPI Backend on port `8000`):
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 (Next.js Dashboard on port `3000`):
```powershell
cd frontend
npm run dev
```
Open **http://localhost:3000** (API docs at **http://127.0.0.1:8000/docs**).
