import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from food_delivery.pipeline import run_pipeline
from food_delivery.preprocessing import (
    MODEL_FEATURES,
    TARGET_COLUMN,
    build_encoded_features,
    prepare_dataset,
)


def sample_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Order_ID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Distance_km": [2.0, 4.0, 6.0, 8.0, 11.0, 13.0, 16.0, 18.0, 5.0, 9.0],
            "Weather": ["Clear", "Rainy", None, "Foggy", "Clear"] * 2,
            "Traffic_Level": ["Low", "Medium", "High", "Low", "High"] * 2,
            "Time_of_Day": ["Morning", "Afternoon", "Evening", "Night", "Morning"] * 2,
            "Vehicle_Type": ["Bike", "Car", "Scooter", "Bike", "Car"] * 2,
            "Preparation_Time_min": [10, 15, 20, 12, 25, 16, 22, 18, 14, 19],
            "Courier_Experience_yrs": [1.0, 2.0, None, 4.0, 5.0, 3.0, 7.0, 6.0, 2.0, 5.0],
            "Delivery_Time_min": [20, 30, 40, 35, 55, 48, 70, 75, 28, 42],
        }
    )


class DatasetPreprocessingTests(unittest.TestCase):
    def test_imputes_numeric_and_categorical_missing_values_and_bins_distance(self) -> None:
        prepared, metadata = prepare_dataset(sample_dataset())

        self.assertEqual(prepared["Courier_Experience_yrs"].isna().sum(), 0)
        self.assertEqual(prepared["Weather"].isna().sum(), 0)
        self.assertEqual(prepared.loc[2, "Weather"], "Unknown")
        self.assertEqual(prepared.loc[2, "Courier_Experience_yrs"], 4.0)
        self.assertEqual(prepared.loc[0, "Distance_Band"], "up_to_5_km")
        self.assertEqual(
            metadata["numeric_imputation_medians"]["Courier_Experience_yrs"],
            4.0,
        )
        self.assertEqual(metadata["missing_values_after"]["Weather"], 0)

    def test_encodes_categories_and_normalizes_numeric_predictors(self) -> None:
        prepared, _ = prepare_dataset(sample_dataset())
        encoded = build_encoded_features(prepared)

        self.assertIn("Distance_km_scaled", encoded.columns)
        self.assertIn("Weather_Clear", encoded.columns)
        self.assertIn(TARGET_COLUMN, encoded.columns)
        self.assertFalse(any(feature == "Order_ID" for feature in MODEL_FEATURES))
        self.assertAlmostEqual(float(encoded["Distance_km_scaled"].mean()), 0.0, places=7)

    def test_rejects_dataset_without_required_target(self) -> None:
        data = sample_dataset().drop(columns=[TARGET_COLUMN])

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_dataset(data)


class FullPipelineTests(unittest.TestCase):
    def test_writes_profile_encoded_data_charts_and_feature_importance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "delivery.csv"
            sample_dataset().to_csv(source, index=False)

            report_path = run_pipeline(source, root / "artifacts")

            artifacts = root / "artifacts"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["dataset"]["row_count"], 10)
            self.assertEqual(report["model"]["target"], TARGET_COLUMN)
            self.assertGreater(len(report["model"]["top_features"]), 0)
            self.assertTrue((artifacts / "cleaned_data.csv").is_file())
            self.assertTrue((artifacts / "encoded_data.csv").is_file())
            self.assertTrue((artifacts / "feature_importance.csv").is_file())
            self.assertGreaterEqual(len(list((artifacts / "charts").glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main()
