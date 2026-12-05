# Food Delivery Analytics

This project analyzes delivery duration and its operational drivers using the
`denkuznetz/food-delivery-time-prediction` Kaggle dataset.

## Implemented pipeline

- Validates and ingests the CSV.
- Reports row counts, data types, summary statistics, and missing values.
- Imputes missing numeric predictors with their median and fills missing categorical
  values as `Unknown`.
- Bins delivery distance and generates normalized numeric and one-hot encoded features.
- Produces univariate and bivariate charts, a Pearson correlation matrix, and
  Random Forest feature importance with regression metrics.
- Provides a Prefect flow that can be served on a 120-second interval.

The selected dataset has 1,000 records. The target is `Delivery_Time_min`; the dataset
does not contain expected delivery times or an explicit late/not-late label, so the
pipeline analyzes delivery duration rather than inventing a late label.

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The source CSV is expected at `data/raw/delivery.csv`. Set `FOOD_DELIVERY_DATA` to use
a different path. Run one pipeline execution:

```powershell
food-delivery-pipeline
```

The pipeline writes `artifacts/data_profile.json`, `cleaned_data.csv`,
`encoded_data.csv`, `correlation_matrix.csv`, `feature_importance.csv`, and chart PNGs
under `artifacts/charts/`. Set `FOOD_DELIVERY_OUTPUT` to change the artifact directory.

## Prefect scheduling

Install the optional Prefect dependency and connect your own Prefect Cloud workspace:

```powershell
python -m pip install -e ".[dev,cloud]"
prefect cloud login
python -m food_delivery.prefect_flow
```

The flow registers a deployment with a 120-second interval. With this `serve()` setup,
the serving process must remain running. To have runs execute independently of your
computer, configure a hosted Prefect worker/runtime. Keep API keys in your local Prefect
profile or environment; do not commit them or include them in screenshots.

## API

Run the local FastAPI service:

```powershell
uvicorn food_delivery.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The assignment's
four application details still need to be retrieved from Prefect's built-in APIs and
documented with successful requests and responses.

## Layout

```text
data/
  raw/                 # Source dataset (not tracked by Git)
  processed/           # Reserved for processed data
src/food_delivery/
  api.py               # FastAPI health endpoint
  config.py            # Environment-based paths
  pipeline.py          # Ingestion, preprocessing, EDA, feature importance
  prefect_flow.py      # Scheduled Prefect flow
  preprocessing.py     # Dataset validation, imputation, binning, encoding
tests/
```

Report and demo evidence, cloud API testing, and group contribution details remain to
be completed.
