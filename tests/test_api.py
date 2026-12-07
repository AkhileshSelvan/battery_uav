"""End-to-end FastAPI endpoint tests for the NASA-only Battery Intelligence backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


def test_nasa_api_end_to_end() -> None:
    with TestClient(app) as client:
        # 1. Health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert "NASA" in h["dataset"]

        # 2. Battery inventory & comparison (34 NASA cells only)
        r_bat = client.get("/api/batteries")
        assert r_bat.status_code == 200
        bats = r_bat.json()["batteries"]
        assert len(bats) == 34
        assert all(b["dataset_source"] == "nasa_pcoe" for b in bats)

        r_cmp = client.get("/api/batteries/compare")
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["batteries"]) == 34

        # 3. Overview & History for a held-out test battery (B0007)
        r_ov = client.get("/api/battery/B0007/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["battery_id"] == "B0007"
        assert ov["split"] == "test"
        assert ov["direct_measurements"]["nominal_rated_cap_Ah"] == 2.0

        r_hist = client.get("/api/battery/B0007/history")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert len(hist["cycle_history"]) >= 160
        assert len(hist["cycle_timeseries"]) > 0

        # 4. Full Prediction + SHAP + Anomaly + Maintenance + Validated NLP Brief
        r_pred = client.post("/api/battery/predict", json={
            "battery_id": "B0007",
            "horizon_cycles": 10,
        })
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["dataset_source"] == "nasa_pcoe"
        assert pred["soh_forecast"]["available"] is True
        assert pred["capacity_forecast"]["available"] is True
        assert pred["operational_forecast"]["available"] is True
        assert len(pred["operational_trajectory"]) > 0
        assert all(sec["validation"]["valid"] for sec in pred["intelligence_brief"]["sections"].values())

        # 5. Standalone NLP validation endpoint
        r_nlp = client.post("/api/explanations/generate", json={
            "category": "battery_health",
            "payload": {
                "current_soh": 85.0,
                "predicted_soh": 82.0,
                "lower_bound": 75.0,
                "upper_bound": 89.0,
                "prediction_horizon": 10,
                "horizon_unit": "cycles",
                "main_factor": "soh_initial_pct",
            },
        })
        assert r_nlp.status_code == 200
        assert r_nlp.json()["validation"]["valid"] is True

        # 6. Model Performance & Predictions History
        r_perf = client.get("/api/models/performance")
        assert r_perf.status_code == 200
        perf = r_perf.json()
        assert perf["dataset_source"] == "nasa_pcoe"
        assert len(perf["comparison_table"]) >= 20

        r_log = client.get("/api/predictions/history", params={"battery_id": "B0007", "limit": 5})
        assert r_log.status_code == 200
        assert len(r_log.json()["history"]) >= 1

        # 7. Crashed-cohort (B0050) & censored (B0028) cells must handle gracefully without 500
        for extra_id in ("B0050", "B0028"):
            r_ex = client.post("/api/battery/predict", json={"battery_id": extra_id, "horizon_cycles": 10})
            assert r_ex.status_code == 200
            assert all(sec["validation"]["valid"] for sec in r_ex.json()["intelligence_brief"]["sections"].values())

        # 8. Error handling (unknown battery -> 404, invalid horizon -> 422)
        assert client.get("/api/battery/UNKNOWN99/overview").status_code == 404
        assert client.post("/api/battery/predict", json={"battery_id": "B0007", "horizon_cycles": 999}).status_code == 422
