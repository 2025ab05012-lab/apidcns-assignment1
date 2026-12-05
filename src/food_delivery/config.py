"""Environment-based project configuration."""

from dataclasses import dataclass
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_path: Path
    output_dir: Path


def _configured_path(variable: str, default: Path) -> Path:
    value = os.getenv(variable)
    if value is None:
        return default

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def get_settings() -> Settings:
    """Return paths configured by environment variables or project defaults."""
    return Settings(
        data_path=_configured_path(
            "FOOD_DELIVERY_DATA",
            PROJECT_ROOT / "data" / "raw" / "delivery.csv",
        ),
        output_dir=_configured_path(
            "FOOD_DELIVERY_OUTPUT",
            PROJECT_ROOT / "artifacts",
        ),
    )
