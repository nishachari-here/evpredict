# EV Predict

RTO-level EV charging infrastructure analysis: spatial deficit mapping plus adoption-demand forecasting.

## Set up

On Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Build and view the dashboard

```powershell
.\.venv\Scripts\python.exe person_a.py
.\.venv\Scripts\python.exe person_b.py
.\.venv\Scripts\streamlit.exe run app.py
```

Person A reads `Indian RTO.csv`, `vehicle_registrations_500k.csv`, and
`india_ocm_chargers.parquet`. It does not call the OpenChargeMap API or use the
older charger CSV. It filters battery-electric and plug-in-hybrid registrations,
aggregates 2W/3W/4W counts by RTO, assigns local OCM stations to the nearest
geocoded RTO, calculates a relative Charging Deficit Index (CDI), and trains
feature-based and geographic K-Means/HDBSCAN clusters. Person B reads the monthly
registration source and joins spatial charger metrics on the normalized `rto_id`.
Outputs are written to the ignored `outputs/` folder:

- `rto_spatial_clusters.parquet`
- `cleaned_charging_stations.parquet`
- `person_a_metrics.json`
- `rto_geocodes.csv` (persistent Nominatim cache)
- `artifacts/` with trained model files, including geographic K-Means
- `rto_demand_forecasts.parquet` with the latest RTO-level three-month forecasts
- `person_b_metrics.json` with chronological holdout scores and SHAP importances
- `artifacts/person_b_xgboost.joblib` and `artifacts/person_b_lightgbm.joblib`

Person B engineers monthly 2W/3W/4W counts, 3- and 6-month growth, lag and
commercial-2W/3W-to-personal-4W features. It tunes XGBoost and LightGBM with
walk-forward validation, reports R²/RMSE/MAE on a later chronological holdout,
and exports forecasts from the best holdout model. The Streamlit app has a
Demand forecast & simulator tab with SHAP drivers and a charger-addition slider.
The target is the sampled EV registration count over the next three months; it
is a demand proxy, not observed charging sessions or energy load. As the input
is a 500k-row sample, forecasts should be treated as relative planning signals.

RTO locations are geocoded from the existing RTO names using OpenStreetMap's
Nominatim service. Requests are cached and limited to about one per second; the
first run may take about 20-25 minutes when all current RTO locations need lookup,
and subsequent runs reuse `outputs/rto_geocodes.csv`.
If Nominatim rate-limits a run, wait and rerun; completed lookups remain cached.
Set `NOMINATIM_USER_AGENT` to a descriptive app identifier before running if
required by your deployment.
Geocoding data © OpenStreetMap contributors (ODbL).

The map uses geocoded city/locality points, not official RTO boundaries.
Chargers are assigned to the nearest geocoded RTO, preferring matching states
where state data is available. The available CSVs still do not provide RTO
boundary area, so area and charger density remain approximations based on
dividing state area among its RTOs. Treat urgency levels as relative screening
signals, not as verified service-area deficits. The dashboard colors RTO
locations by urgency, sizes them by EV registrations, and overlays the local
OCM charging locations in gray.

The K-Means/HDBSCAN metrics and Random Forest scores are reported in
`person_a_metrics.json`. The CDI is an explicitly weighted, relative priority
index. The Random Forest target is this CDI formula, so its held-out scores
measure formula reconstruction, not accuracy against independently observed
charging needs.

Run the focused checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest
```