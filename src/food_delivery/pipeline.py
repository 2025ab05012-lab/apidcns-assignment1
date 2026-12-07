"""Ingestion, preprocessing, EDA, and feature-importance pipeline."""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from food_delivery.config import get_settings
from food_delivery.preprocessing import (
    CATEGORICAL_FEATURES,
    IDENTIFIER_COLUMN,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_encoded_features,
    prepare_dataset,
)


LOGGER = logging.getLogger(__name__)
LogFunction = Callable[[str], None]


def _log(message: str, log: LogFunction | None) -> None:
    if log is None:
        LOGGER.info(message)
    else:
        log(message)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and validate a non-empty CSV dataset."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Set FOOD_DELIVERY_DATA or place the CSV "
            "at data/raw/delivery.csv."
        )

    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Dataset contains no records: {path}")
    if not data.columns.is_unique:
        raise ValueError(f"Dataset contains duplicate column names: {path}")
    return data


def build_data_profile(data: pd.DataFrame, source: Path) -> dict[str, Any]:
    """Build a JSON-serializable profile with summary statistics and missing counts."""
    summary = json.loads(data.describe(include="all").to_json())
    return {
        "row_count": int(data.shape[0]),
        "column_count": int(data.shape[1]),
        "source_file": source.name,
        "columns": [
            {
                "name": str(column),
                "dtype": str(data[column].dtype),
                "missing_count": int(data[column].isna().sum()),
                "missing_percent": round(
                    float(data[column].isna().mean() * 100),
                    2,
                ),
            }
            for column in data.columns
        ],
        "summary_statistics": summary,
    }


def _create_eda_charts(data: pd.DataFrame, charts_dir: Path) -> list[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    chart_paths: list[str] = []

    def save_chart(name: str) -> None:
        path = charts_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        chart_paths.append(str(path.name))

    plt.figure(figsize=(8, 5))
    sns.histplot(data=data, x=TARGET_COLUMN, bins=25, kde=True)
    plt.title("Delivery time distribution")
    plt.xlabel("Delivery time (minutes)")
    save_chart("delivery_time_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=data,
        x="Traffic_Level",
        order=sorted(data["Traffic_Level"].unique()),
    )
    plt.title("Orders by traffic level")
    save_chart("traffic_level_counts.png")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=data,
        x="Distance_km",
        y=TARGET_COLUMN,
        hue="Traffic_Level",
    )
    plt.title("Distance and delivery time by traffic")
    save_chart("distance_vs_delivery_time.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=data, x="Traffic_Level", y=TARGET_COLUMN)
    plt.title("Delivery time by traffic level")
    save_chart("delivery_time_by_traffic.png")

    weather_means = (
        data.groupby("Weather", observed=True)[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(x=weather_means.index, y=weather_means.values)
    plt.title("Average delivery time by weather")
    plt.xlabel("Weather")
    plt.ylabel("Average delivery time (minutes)")
    plt.xticks(rotation=25, ha="right")
    save_chart("average_delivery_time_by_weather.png")

    numeric_columns = [*NUMERIC_FEATURES, TARGET_COLUMN]
    correlations = data[numeric_columns].corr(method="pearson")
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlations, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Numeric feature correlation")
    save_chart("numeric_correlation_heatmap.png")

    band_means = (
        data.groupby("Distance_Band", observed=True)[TARGET_COLUMN]
        .mean()
        .sort_index()
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(x=band_means.index, y=band_means.values)
    plt.title("Average delivery time by distance band")
    plt.xlabel("Distance band")
    plt.ylabel("Average delivery time (minutes)")
    plt.xticks(rotation=20, ha="right")
    save_chart("average_delivery_time_by_distance_band.png")

    return chart_paths


def _train_feature_importance(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    features = data[MODEL_FEATURES]
    target = data[TARGET_COLUMN]
    numeric_transformer = Pipeline(
        steps=[("scaler", StandardScaler())],
    )
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES + ["Distance_Band"],
            ),
        ],
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=150,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ],
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "test_mae_minutes": float(mean_absolute_error(y_test, predictions)),
        "test_rmse_minutes": float(root_mean_squared_error(y_test, predictions)),
        "test_r2": float(r2_score(y_test, predictions)),
    }

    fitted_preprocessor = model.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    importance = model.named_steps["regressor"].feature_importances_
    feature_importance = (
        pd.DataFrame(
            {"feature": feature_names, "importance": importance},
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return feature_importance, metrics


def run_pipeline(
    data_path: Path | None = None,
    output_dir: Path | None = None,
    log: LogFunction | None = None,
) -> Path:
    """Run ingestion, preprocessing, EDA, and feature-importance analysis."""
    settings = get_settings()
    source = data_path or settings.data_path
    destination = output_dir or settings.output_dir
    run_id = uuid4().hex
    started_at = datetime.now(timezone.utc)

    _log(f"Pipeline run {run_id} started; reading {source}", log)
    raw_data = load_dataset(source)
    _log(
        f"Ingested {len(raw_data)} rows and {len(raw_data.columns)} columns",
        log,
    )
    raw_profile = build_data_profile(raw_data, source)
    _log("Inspected raw data types, summary statistics, and missing values", log)

    prepared, preprocessing_metadata = prepare_dataset(raw_data)
    encoded = build_encoded_features(prepared)
    _log(
        "Imputed numeric values, filled missing categories, binned distance, "
        "normalized numeric features, and one-hot encoded categories",
        log,
    )

    destination.mkdir(parents=True, exist_ok=True)
    charts_dir = destination / "charts"
    prepared.to_csv(destination / "cleaned_data.csv", index=False)
    encoded.to_csv(destination / "encoded_data.csv", index=False)
    _log(f"Saved cleaned and encoded data under {destination}", log)

    correlations = prepared[
        [*NUMERIC_FEATURES, TARGET_COLUMN]
    ].corr(method="pearson")
    correlations.to_csv(destination / "correlation_matrix.csv")
    chart_names = _create_eda_charts(prepared, charts_dir)
    _log(f"Generated {len(chart_names)} univariate and bivariate EDA charts", log)

    feature_importance, metrics = _train_feature_importance(prepared)
    feature_importance.to_csv(destination / "feature_importance.csv", index=False)
    _log(
        "Feature-importance model metrics: "
        + json.dumps(metrics, sort_keys=True),
        log,
    )

    report = {
        "pipeline": "food_delivery_analysis",
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_file": source.name,
        "dataset": raw_profile,
        "preprocessing": preprocessing_metadata,
        "correlation_matrix": json.loads(correlations.to_json()),
        "model": {
            "name": "RandomForestRegressor",
            "target": TARGET_COLUMN,
            "metrics": metrics,
            "top_features": feature_importance.head(10).to_dict(orient="records"),
        },
        "charts": chart_names,
    }
    report_path = destination / "data_profile.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _log(f"Pipeline run {run_id} completed; report written to {report_path}", log)
    return report_path


def main() -> None:
    """Run the data pipeline from the command line."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to the source CSV")
    parser.add_argument("--output", type=Path, help="Directory for generated reports")
    args = parser.parse_args()
    report_path = run_pipeline(args.data, args.output)
    print(f"Pipeline report written to {report_path}")


if __name__ == "__main__":
    main()
