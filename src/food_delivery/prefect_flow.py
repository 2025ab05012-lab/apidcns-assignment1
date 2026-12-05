"""Prefect Cloud flow for scheduled food delivery analysis."""

from pathlib import Path

from prefect import flow, get_run_logger

from food_delivery.pipeline import run_pipeline


@flow(name="food-delivery-analysis", log_prints=True)
def food_delivery_analysis(
    data_path: str | None = None,
    output_dir: str | None = None,
) -> str:
    """Run the analysis pipeline with activity messages in Prefect logs."""
    logger = get_run_logger()
    report = run_pipeline(
        data_path=Path(data_path) if data_path else None,
        output_dir=Path(output_dir) if output_dir else None,
        log=logger.info,
    )
    return str(report)


if __name__ == "__main__":
    food_delivery_analysis.serve(
        name="food-delivery-two-minute",
        interval=120,
    )
