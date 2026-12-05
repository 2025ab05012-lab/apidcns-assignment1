"""Local API starter."""

from fastapi import FastAPI


app = FastAPI(
    title="Food Delivery Analytics API",
    description="Starter API for the food delivery delay analysis project.",
    version="0.1.0",
)


@app.get("/health", tags=["service"])
def health_check() -> dict[str, str]:
    """Report that the API process is responsive."""
    return {"status": "ok"}
