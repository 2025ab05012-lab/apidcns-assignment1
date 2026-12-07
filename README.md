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

The API includes a health check and a Prefect-backed endpoint that retrieves the
flow, deployment, schedule, and most recent flow-run details from the active
Prefect profile. Log in to the intended Prefect Cloud workspace before starting
the API. If the flow or deployment names differ, configure
`FOOD_DELIVERY_PREFECT_FLOW` and `FOOD_DELIVERY_PREFECT_DEPLOYMENT`.

Run the local FastAPI service:

```powershell
uvicorn food_delivery.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The
application-details endpoint is:

```http
GET http://127.0.0.1:8000/application/details
```

Test it from PowerShell and display the HTTP status code and response:

```powershell
$response = Invoke-WebRequest http://127.0.0.1:8000/application/details
$response.StatusCode
$response.Content | ConvertFrom-Json | ConvertTo-Json -Depth 8
```

A successful `200` response contains these four detail groups:

```json
{
  "flow": {"id": "<flow-id>", "name": "food-delivery-analysis"},
  "deployment": {
    "id": "<deployment-id>",
    "name": "food-delivery-two-minute",
    "paused": false,
    "entrypoint": "src/food_delivery/prefect_flow.py:food_delivery_analysis"
  },
  "schedules": [
    {"id": "<schedule-id>", "active": true, "schedule": {"interval": 120}}
  ],
  "latest_run": {
    "id": "<flow-run-id>",
    "name": "<run-name>",
    "state": "Completed",
    "started_at": "<timestamp>",
    "completed_at": "<timestamp>"
  }
}
```

Use `/docs` or the PowerShell request above to capture the successful request,
response, and status code for the assignment report. The API requires the
`cloud` extra (`python -m pip install -e ".[cloud]"`).

## Layout

```text
data/
  raw/                 # Source dataset (not tracked by Git)
  processed/           # Reserved for processed data
src/food_delivery/
  api.py               # Health check and Prefect application-details API
  config.py            # Environment-based paths
  pipeline.py          # Ingestion, preprocessing, EDA, feature importance
  prefect_flow.py      # Scheduled Prefect flow
  preprocessing.py     # Dataset validation, imputation, binning, encoding
tests/
```

The Prefect flow, dashboard run logs, and live HTTP 200 response from
`/application/details` have been verified. The Group 9 report is in
`submission/9.docx` and includes the member contributions and available pipeline
and API screenshots. Add the Google Drive video link after recording and uploading
the demonstration video.
