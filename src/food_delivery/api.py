"""Local API for service health and Prefect application details."""

import os
from typing import Any

from fastapi import FastAPI, HTTPException


app = FastAPI(
    title="Food Delivery Analytics API",
    description="API for food delivery analytics and its Prefect deployment.",
    version="0.1.0",
)

PREFECT_FLOW_NAME = os.getenv(
    "FOOD_DELIVERY_PREFECT_FLOW",
    "food-delivery-analysis",
)
PREFECT_DEPLOYMENT_NAME = os.getenv(
    "FOOD_DELIVERY_PREFECT_DEPLOYMENT",
    "food-delivery-two-minute",
)


@app.get("/health", tags=["service"])
def health_check() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "ok"}


async def _application_details_from_prefect() -> dict[str, Any]:
    try:
        from httpx import HTTPError
        from prefect.client.orchestration import get_client
        from prefect.client.schemas.filters import (
            FlowRunFilter,
            FlowRunFilterDeploymentId,
            FlowRunFilterStartTime,
        )
        from prefect.client.schemas.sorting import FlowRunSort
        from prefect.exceptions import ObjectNotFound
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Install the cloud extra to retrieve Prefect application details.",
        ) from exc

    try:
        async with get_client() as client:
            flow = await client.read_flow_by_name(PREFECT_FLOW_NAME)
            deployment = await client.read_deployment_by_name(
                f"{PREFECT_FLOW_NAME}/{PREFECT_DEPLOYMENT_NAME}"
            )
            latest_runs = await client.read_flow_runs(
                flow_run_filter=FlowRunFilter(
                    deployment_id=FlowRunFilterDeploymentId(
                        any_=[deployment.id],
                    ),
                    start_time=FlowRunFilterStartTime(is_null_=False),
                ),
                sort=FlowRunSort.START_TIME_DESC,
                limit=1,
            )
    except ObjectNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                "The configured Prefect flow or deployment was not found. "
                "Check FOOD_DELIVERY_PREFECT_FLOW and "
                "FOOD_DELIVERY_PREFECT_DEPLOYMENT."
            ),
        ) from exc
    except HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not retrieve application details from Prefect. "
                "Check the local Prefect Cloud login and connection."
            ),
        ) from exc

    latest_run = latest_runs[0] if latest_runs else None
    return {
        "flow": {
            "id": str(flow.id),
            "name": flow.name,
        },
        "deployment": {
            "id": str(deployment.id),
            "name": deployment.name,
            "paused": deployment.paused,
            "entrypoint": deployment.entrypoint,
        },
        "schedules": [
            {
                "id": str(schedule.id),
                "active": schedule.active,
                "schedule": schedule.schedule.model_dump(mode="json"),
            }
            for schedule in deployment.schedules
        ],
        "latest_run": (
            {
                "id": str(latest_run.id),
                "name": latest_run.name,
                "state": latest_run.state_name,
                "started_at": latest_run.start_time,
                "completed_at": latest_run.end_time,
            }
            if latest_run
            else None
        ),
    }


@app.get("/application/details", tags=["application"])
async def application_details() -> dict[str, Any]:
    """Retrieve flow, deployment, schedule, and latest-run details from Prefect."""
    return await _application_details_from_prefect()
