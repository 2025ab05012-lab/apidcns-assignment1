"""Dataset-specific preprocessing for the food delivery dataset."""

from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler


IDENTIFIER_COLUMN = "Order_ID"
TARGET_COLUMN = "Delivery_Time_min"
NUMERIC_FEATURES = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
]
CATEGORICAL_FEATURES = [
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
]
BINNED_FEATURES = ["Distance_Band"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINNED_FEATURES
REQUIRED_COLUMNS = [
    IDENTIFIER_COLUMN,
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
    TARGET_COLUMN,
]


def prepare_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, impute, and bin the selected dataset's features."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("Dataset contains no records")

    prepared = data.copy()
    missing_before = {
        str(column): int(count)
        for column, count in prepared.isna().sum().items()
    }

    for column in [*NUMERIC_FEATURES, TARGET_COLUMN]:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    if prepared[TARGET_COLUMN].isna().any():
        raise ValueError(
            f"Target column {TARGET_COLUMN!r} contains missing or non-numeric values"
        )

    imputation_values: dict[str, float] = {}
    for column in NUMERIC_FEATURES:
        median = prepared[column].median()
        if pd.isna(median):
            raise ValueError(
                f"Numeric feature {column!r} has no valid values to impute from"
            )
        imputation_values[column] = float(median)
        prepared[column] = prepared[column].fillna(median)

    for column in CATEGORICAL_FEATURES:
        prepared[column] = (
            prepared[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .fillna("Unknown")
            .astype(str)
        )

    prepared["Distance_Band"] = pd.cut(
        prepared["Distance_km"],
        bins=[float("-inf"), 5, 10, 15, float("inf")],
        labels=["up_to_5_km", "5_to_10_km", "10_to_15_km", "over_15_km"],
        right=False,
    ).astype("string")
    if prepared["Distance_Band"].isna().any():
        raise ValueError("Distance_km contains values that could not be binned")

    metadata = {
        "missing_values_before": missing_before,
        "missing_values_after": {
            str(column): int(count)
            for column, count in prepared.isna().sum().items()
        },
        "numeric_imputation_medians": imputation_values,
        "numeric_features_normalized": NUMERIC_FEATURES,
        "categorical_features_encoded": CATEGORICAL_FEATURES + BINNED_FEATURES,
        "target_column": TARGET_COLUMN,
        "identifier_excluded_from_model": IDENTIFIER_COLUMN,
    }
    return prepared, metadata


def build_encoded_features(prepared: pd.DataFrame) -> pd.DataFrame:
    """Normalize numeric features and one-hot encode categorical features."""
    scaler = StandardScaler()
    normalized = pd.DataFrame(
        scaler.fit_transform(prepared[NUMERIC_FEATURES]),
        columns=[f"{column}_scaled" for column in NUMERIC_FEATURES],
        index=prepared.index,
    )
    categorical = pd.get_dummies(
        prepared[CATEGORICAL_FEATURES + BINNED_FEATURES],
        dtype=int,
    )
    encoded = pd.concat(
        [
            prepared[[IDENTIFIER_COLUMN, TARGET_COLUMN]],
            normalized,
            categorical,
        ],
        axis=1,
    )
    return encoded
