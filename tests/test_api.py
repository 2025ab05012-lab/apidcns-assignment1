from fastapi.testclient import TestClient

import food_delivery.api as api


def test_health_endpoint_reports_service_status() -> None:
    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_application_details_endpoint_returns_prefect_details(monkeypatch) -> None:
    expected_details = {
        "flow": {"id": "flow-id", "name": "food-delivery-analysis"},
        "deployment": {
            "id": "deployment-id",
            "name": "food-delivery-two-minute",
            "paused": False,
            "entrypoint": "src/food_delivery/prefect_flow.py:food_delivery_analysis",
        },
        "schedules": [
            {
                "id": "schedule-id",
                "active": True,
                "schedule": {"interval": 120},
            }
        ],
        "latest_run": {
            "id": "run-id",
            "name": "sample-run",
            "state": "Completed",
            "started_at": "2026-12-06T12:00:00Z",
            "completed_at": "2026-12-06T12:00:04Z",
        },
    }

    async def fake_application_details():
        return expected_details

    monkeypatch.setattr(api, "_application_details_from_prefect", fake_application_details)

    response = TestClient(api.app).get("/application/details")

    assert response.status_code == 200
    assert response.json() == expected_details
