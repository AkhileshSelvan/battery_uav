#  PCoE Li-Ion Battery Predictive Intelligence System

A scientifically grounded, leakage-free Machine Learning, Conformal Uncertainty, SHAP Explainability, and Hybrid Validated NLP platform consolidated exclusively around the **NASA Ames PCoE Li-ion Battery Aging Dataset** (34 cells: `B0005`–`B0056`).

> **Dataset Consolidation Notice:** The Kaggle KIT Result Data V2 dataset and legacy dual-dataset/IVHM artifacts are archived in `archive/` and excluded from production training, inference, APIs, KPI calculations, and UI. See [`reports/dataset_comparison.md`](reports/dataset_comparison.md).

## 1. Key Capabilities

- **NASA-Only Truthfulness & Provenance**: Strictly separates *Direct Measurements*, *Calculated Engineering KPIs* (`SoH % initial`, `SoH % 2.0 Ah nominal`, `P = V × I`, trapezoidal discharge energy $\int P\,dt$, Coulombic & Energy Efficiency), *Conformal ML Forecasts*, and *Validated NLP Explanations*. Missing measurements (such as `B0050`–`B0052` divergent EIS fits or unavailable efficiency pairs) remain `null` and are never imputed as `0`.
- **Zero-Leakage Validation**: 27 development batteries evaluated via 5-fold battery-wise `GroupKFold` CV (`B0007`, `B0018`, `B0028`, `B0032`, `B0044`, `B0048`, `B0055` preserved in an untouched held-out test set), plus chronological time-series validation (`train <= 70%` cycle duration, `test > 70%`).
- **Trained NASA Models (`artifacts/`)**:
  - Future SoH Forecasting (`soh_model`) & Future Capacity Forecasting (`capacity_model`)
  - Right-Censoring-Aware RUL Prediction to documented 80% initial-capacity EoL (`rul_model`)
  - Operational +30s Forecasting: Voltage (`voltage_model`), Current (`current_model`), Power (`power_model`), Remaining Energy (`energy_model`), Temperature (`temperature_model`) + chronological validation benchmarks
  - Hybrid Anomaly Detection: Isolation Forest (`anomaly_model`) + deterministic data-quality vs confirmed engineering fault separation
- **Hybrid Validated NLP (`src/nlp/`)**: Jinja2 templates grounded in structured model outputs and TreeSHAP feature attributions, verified by `response_validator.py` so every number rendered matches actual payloads.

## 2. Reports & Documentation

- [`reports/dataset_comparison.md`](reports/dataset_comparison.md) — 16-point NASA vs KIT audit and exclusion justification
- [`reports/nasa_dataset_exploration.md`](reports/nasa_dataset_exploration.md) — 34-cell cohort inventory and EoL criteria
- [`reports/nasa_data_quality.md`](reports/nasa_data_quality.md) — EIS outlier bounds, aborted cycles, software crash cohort audit
- [`reports/nasa_feature_dictionary.csv`](reports/nasa_feature_dictionary.csv) — Units, definitions, and causality rules
- [`reports/nasa_model_comparison.csv`](reports/nasa_model_comparison.csv) & [`reports/nasa_final_model_evaluation.md`](reports/nasa_final_model_evaluation.md) — XGBoost vs LightGBM vs Random Forest benchmarks, conformal coverage, and SHAP analysis

## 3. Run Locally

### Pre-Trained Models & Dataset Setup
- **Pre-trained models included (`artifacts/models/`):** All **9 production `.joblib` models** (`soh`, `capacity`, `rul`, `voltage`, `current`, `power`, `energy`, `temperature`, `anomaly`, ~`28 MB` total) are committed directly in the repository so you do not need to re-run full training (`~25 min`) to start the API.
- **Processed data (`data/processed/`):** `nasa_ts_forecast_features.parquet` (`141.4 MB`) exceeds GitHub's `100 MB` file limit and is excluded from Git. Either:
  1. Download & extract the `nasa_release_assets.zip` bundle from **GitHub Releases** (built with `python scripts/build_release_bundle.py`), **or**
  2. Rebuild the processed `.parquet` tables from the NASA PCoE raw dataset in `< 1 min`:
```powershell
python -m src.data.preprocessing
python -m src.features.engineering
```

### Re-Train Models & Run Test Suite (Optional)
```powershell
python -u -m src.models.train_all
pytest -v
```

### Start FastAPI Backend (Port 8000)
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Health check: `http://127.0.0.1:8000/api/health`

### Start Next.js Dashboard Frontend (Port 3000)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.
