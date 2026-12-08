"""RTO-level adoption velocity and charging-demand forecast pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid

from person_a import ELECTRIC_FUELS, classify_segment, normalize_rto_code, normalize_state


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
SOURCE_FILE = "vehicle_registrations_500k.csv"
SPATIAL_FILE = "rto_spatial_clusters.parquet"
FORECAST_FILE = "rto_demand_forecasts.parquet"
METRICS_FILE = "person_b_metrics.json"
ARTIFACT_DIR = "artifacts"
SEGMENT_COLUMNS = {
    "2w": "ev_registrations_2w",
    "3w": "ev_registrations_3w",
    "4w": "ev_registrations_4w",
}
FEATURE_COLUMNS = [
    "ev_registrations_total_lag_1",
    "ev_registrations_total_lag_3",
    "ev_registrations_total_lag_6",
    "ev_registrations_2w_rolling_3m",
    "ev_registrations_3w_rolling_3m",
    "ev_registrations_4w_rolling_3m",
    "growth_3m",
    "growth_6m",
    "commercial_2w3w_to_personal_4w_ratio",
    "charger_count",
    "charger_density_per_100_sq_km",
]
TARGET_COLUMN = "future_ev_registrations_3m"
FORECAST_HORIZON_MONTHS = 3


def build_monthly_features(
    registrations: pd.DataFrame,
    spatial_context: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean raw registration rows and build a complete monthly RTO feature panel."""
    required = {
        "registrationMonthMMYY",
        "rtoCode",
        "stateName",
        "rtoName",
        "vehicleCategoryName",
        "vehicleClassName",
        "fuelName",
        "vehicleCount",
    }
    missing = required - set(registrations.columns)
    if missing:
        raise ValueError(f"Registration data is missing columns: {', '.join(sorted(missing))}")

    rows = registrations.copy()
    rows["fuelName"] = rows["fuelName"].fillna("").astype(str).str.upper().str.strip()
    rows = rows.loc[rows["fuelName"].str.startswith(ELECTRIC_FUELS)].copy()
    rows["segment"] = rows["vehicleCategoryName"].map(classify_segment)
    rows["month"] = pd.to_datetime(
        rows["registrationMonthMMYY"], format="%m-%y", errors="coerce"
    ).dt.to_period("M").dt.to_timestamp()
    rows["rto_id"] = rows["rtoCode"].map(normalize_rto_code)
    rows["state"] = rows["stateName"].map(normalize_state)
    rows["vehicleCount"] = pd.to_numeric(rows["vehicleCount"], errors="coerce").fillna(0)
    rows = rows.loc[
        rows["segment"].notna()
        & rows["month"].notna()
        & rows["rto_id"].notna()
        & rows["vehicleCount"].ge(0)
    ].copy()
    if rows.empty:
        raise ValueError("No valid electric 2W, 3W, or 4W registration rows were found")

    category = rows["vehicleCategoryName"].fillna("").astype(str).str.upper()
    vehicle_class = rows["vehicleClassName"].fillna("").astype(str).str.upper()
    is_commercial_2w3w = rows["segment"].isin(("2w", "3w")) & category.str.contains(
        r"\(T\)", regex=True
    )
    is_personal_4w = rows["segment"].eq("4w") & vehicle_class.str.contains(
        r"MOTOR CAR|PASSENGER CAR", regex=True
    )
    rows["commercial_2w3w"] = rows["vehicleCount"].where(is_commercial_2w3w, 0)
    rows["personal_4w"] = rows["vehicleCount"].where(is_personal_4w, 0)

    counts = (
        rows.pivot_table(
            index=["month", "rto_id"],
            columns="segment",
            values="vehicleCount",
            aggfunc="sum",
            fill_value=0,
        )
        .rename(columns=SEGMENT_COLUMNS)
        .reset_index()
    )
    counts.columns.name = None
    for column in SEGMENT_COLUMNS.values():
        if column not in counts:
            counts[column] = 0.0
    counts["ev_registrations_total"] = counts[list(SEGMENT_COLUMNS.values())].sum(axis=1)
    extra_counts = rows.groupby(["month", "rto_id"], as_index=False).agg(
        commercial_2w3w=("commercial_2w3w", "sum"),
        personal_4w=("personal_4w", "sum"),
    )
    counts = counts.merge(extra_counts, on=["month", "rto_id"], validate="one_to_one")

    metadata = rows.sort_values("month").groupby("rto_id", as_index=False).agg(
        state=("state", "last"), rto_name=("rtoName", "last")
    )
    rto_ids = sorted(rows["rto_id"].unique())
    months = pd.date_range(rows["month"].min(), rows["month"].max(), freq="MS")
    panel = (
        pd.MultiIndex.from_product([rto_ids, months], names=["rto_id", "month"])
        .to_frame(index=False)
        .merge(counts, on=["rto_id", "month"], how="left", validate="one_to_one")
        .merge(metadata, on="rto_id", how="left", validate="many_to_one")
    )

    spatial_columns = [
        column
        for column in (
            "rto_id",
            "charger_count",
            "charger_density_per_100_sq_km",
            "state",
            "rto_name",
        )
        if spatial_context is not None and column in spatial_context.columns
    ]
    if "rto_id" in spatial_columns:
        context = spatial_context[spatial_columns].drop_duplicates("rto_id", keep="last")
        rename = {
            column: f"{column}_spatial"
            for column in ("state", "rto_name")
            if column in context.columns
        }
        context = context.rename(columns=rename)
        panel = panel.merge(context, on="rto_id", how="left", validate="many_to_one")
        for column in ("state", "rto_name"):
            spatial_column = f"{column}_spatial"
            if spatial_column in panel:
                panel[column] = panel[spatial_column].fillna(panel[column])
                panel = panel.drop(columns=spatial_column)
    for column in SEGMENT_COLUMNS.values():
        panel[column] = panel[column].fillna(0.0)
    for column in ("commercial_2w3w", "personal_4w", "charger_count", "charger_density_per_100_sq_km"):
        if column not in panel:
            panel[column] = 0.0
        panel[column] = pd.to_numeric(panel[column], errors="coerce").fillna(0.0)
    panel["ev_registrations_total"] = panel[list(SEGMENT_COLUMNS.values())].sum(axis=1)
    panel = panel.sort_values(["rto_id", "month"]).reset_index(drop=True)

    grouped = panel.groupby("rto_id", sort=False)
    for lag in (1, 3, 6):
        panel[f"ev_registrations_total_lag_{lag}"] = grouped[
            "ev_registrations_total"
        ].shift(lag)
    for segment_column in SEGMENT_COLUMNS.values():
        panel[f"{segment_column}_rolling_3m"] = grouped[segment_column].transform(
            lambda values: values.rolling(3, min_periods=1).sum()
        )

    total_rolling_3m = grouped["ev_registrations_total"].transform(
        lambda values: values.rolling(3, min_periods=1).sum()
    )
    total_rolling_6m = grouped["ev_registrations_total"].transform(
        lambda values: values.rolling(6, min_periods=1).sum()
    )
    previous_3m = total_rolling_3m.groupby(panel["rto_id"], sort=False).shift(3)
    previous_6m = total_rolling_6m.groupby(panel["rto_id"], sort=False).shift(6)
    panel["growth_3m"] = ((total_rolling_3m - previous_3m) / (previous_3m + 1)).clip(-1, 5)
    panel["growth_6m"] = ((total_rolling_6m - previous_6m) / (previous_6m + 1)).clip(-1, 5)
    commercial_rolling = grouped["commercial_2w3w"].transform(
        lambda values: values.rolling(3, min_periods=1).sum()
    )
    personal_rolling = grouped["personal_4w"].transform(
        lambda values: values.rolling(3, min_periods=1).sum()
    )
    panel["commercial_2w3w_to_personal_4w_ratio"] = commercial_rolling.div(
        personal_rolling + 1
    )
    panel[FEATURE_COLUMNS] = panel[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    return panel


def make_supervised_frame(monthly_features: pd.DataFrame) -> pd.DataFrame:
    """Attach the three complete months following each feature month as the target."""
    frame = monthly_features.sort_values(["rto_id", "month"]).copy()
    grouped = frame.groupby("rto_id", sort=False)["ev_registrations_total"]
    for horizon in range(1, FORECAST_HORIZON_MONTHS + 1):
        frame[f"_future_{horizon}"] = grouped.shift(-horizon)
    future_columns = [f"_future_{horizon}" for horizon in range(1, FORECAST_HORIZON_MONTHS + 1)]
    frame[TARGET_COLUMN] = frame[future_columns].sum(axis=1, min_count=FORECAST_HORIZON_MONTHS)
    return frame.dropna(subset=[TARGET_COLUMN]).drop(columns=future_columns)


def _read_registration_source(path: Path) -> pd.DataFrame:
    columns = [
        "registrationMonthMMYY",
        "stateName",
        "rtoCode",
        "rtoName",
        "vehicleCategoryName",
        "vehicleClassName",
        "fuelName",
        "vehicleCount",
    ]
    return pd.read_csv(path, usecols=columns, low_memory=False)


def _make_model(model_name: str, parameters: dict[str, Any]):
    if model_name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            **parameters,
        )
    from lightgbm import LGBMRegressor

    return LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1, **parameters)


def _parameter_grid(model_name: str) -> list[dict[str, Any]]:
    if model_name == "xgboost":
        return list(
            ParameterGrid(
                {
                    "n_estimators": [100, 200],
                    "max_depth": [3, 5],
                    "learning_rate": [0.05],
                    "subsample": [0.9],
                    "colsample_bytree": [0.9],
                }
            )
        )
    return list(
        ParameterGrid(
            {
                "n_estimators": [100, 200],
                "num_leaves": [15, 31],
                "learning_rate": [0.05],
                "subsample": [0.9],
                "colsample_bytree": [0.9],
            }
        )
    )


def _time_validation_splits(
    training: pd.DataFrame, minimum_training_months: int = 18
) -> list[tuple[np.ndarray, np.ndarray]]:
    months = pd.Index(sorted(training["month"].unique()))
    if len(months) < minimum_training_months + 6:
        return []
    first_start = max(minimum_training_months + 3, int(len(months) * 0.55))
    last_start = len(months) - 3
    starts = np.unique(np.linspace(first_start, last_start, num=3, dtype=int))
    splits = []
    for start in starts:
        validation_start = months[start]
        validation_end = months[min(start + 2, len(months) - 1)]
        training_end = validation_start - pd.DateOffset(months=FORECAST_HORIZON_MONTHS)
        train_mask = training["month"] < training_end
        validation_mask = training["month"].between(validation_start, validation_end)
        train_indices = np.flatnonzero(train_mask.to_numpy())
        validation_indices = np.flatnonzero(validation_mask.to_numpy())
        if len(train_indices) and len(validation_indices):
            splits.append((train_indices, validation_indices))
    return splits


def _tune_model(
    model_name: str,
    training: pd.DataFrame,
) -> tuple[dict[str, Any], float]:
    splits = _time_validation_splits(training)
    parameter_options = _parameter_grid(model_name)
    if not splits:
        return parameter_options[0], float("nan")

    best_parameters = parameter_options[0]
    best_rmse = float("inf")
    features = training[FEATURE_COLUMNS]
    target = training[TARGET_COLUMN]
    for parameters in parameter_options:
        fold_errors = []
        for train_indices, validation_indices in splits:
            model = _make_model(model_name, parameters)
            model.fit(features.iloc[train_indices], target.iloc[train_indices])
            predictions = model.predict(features.iloc[validation_indices])
            fold_errors.append(
                float(np.sqrt(mean_squared_error(target.iloc[validation_indices], predictions)))
            )
        mean_rmse = float(np.mean(fold_errors))
        if mean_rmse < best_rmse:
            best_parameters, best_rmse = parameters, mean_rmse
    return best_parameters, best_rmse


def _evaluate(target: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(target, predictions)) if len(target) > 1 else 0.0,
        "rmse": float(np.sqrt(mean_squared_error(target, predictions))),
        "mae": float(mean_absolute_error(target, predictions)),
    }


def _shap_summary(model: Any, features: pd.DataFrame) -> tuple[dict[str, float], str | None]:
    try:
        import shap

        sample = features.sample(n=min(500, len(features)), random_state=42)
        values = shap.TreeExplainer(model).shap_values(sample)
        if isinstance(values, list):
            values = values[0]
        importance = np.abs(np.asarray(values)).mean(axis=0)
        return (
            dict(
                sorted(
                    zip(FEATURE_COLUMNS, importance.astype(float).tolist()),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ),
            None,
        )
    except Exception as error:  # SHAP support varies by installed numeric-library versions.
        return {}, f"SHAP summary unavailable: {type(error).__name__}: {error}"


def build_person_b(
    data_dir: str | Path = ROOT,
    output_dir: str | Path = OUTPUT_DIR,
) -> pd.DataFrame:
    """Train the demand models, save artifacts, and export the latest RTO forecasts."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / ARTIFACT_DIR
    artifact_dir.mkdir(parents=True, exist_ok=True)

    source_path = data_dir / SOURCE_FILE
    if not source_path.exists():
        raise FileNotFoundError(f"Missing registration source: {source_path}")
    spatial_path = output_dir / SPATIAL_FILE
    spatial_context = pd.read_parquet(spatial_path) if spatial_path.exists() else None
    source = _read_registration_source(source_path)
    monthly = build_monthly_features(source, spatial_context)
    supervised = make_supervised_frame(monthly)
    if supervised.empty:
        raise ValueError("At least four monthly observations per RTO are required for forecasting")

    valid_months = pd.Index(sorted(supervised["month"].unique()))
    holdout_start = valid_months[max(1, int(len(valid_months) * 0.8))]
    training_end = holdout_start - pd.DateOffset(months=FORECAST_HORIZON_MONTHS)
    training = supervised.loc[supervised["month"] < training_end].copy()
    holdout = supervised.loc[supervised["month"] >= holdout_start].copy()
    if training.empty or holdout.empty:
        raise ValueError("Not enough chronological history to create a three-month holdout")

    metrics: dict[str, Any] = {}
    tuned_parameters: dict[str, dict[str, Any]] = {}
    holdout_predictions: dict[str, np.ndarray] = {}
    for model_name in ("xgboost", "lightgbm"):
        parameters, tuning_rmse = _tune_model(model_name, training)
        tuned_parameters[model_name] = parameters
        model = _make_model(model_name, parameters)
        model.fit(training[FEATURE_COLUMNS], training[TARGET_COLUMN])
        predictions = np.maximum(0, model.predict(holdout[FEATURE_COLUMNS]))
        holdout_predictions[model_name] = predictions
        metrics[model_name] = {
            **_evaluate(holdout[TARGET_COLUMN], predictions),
            "walk_forward_tuning_rmse": tuning_rmse,
            "selected_parameters": parameters,
            "holdout_start_month": holdout_start.strftime("%Y-%m"),
        }

    selected_model_name = min(metrics, key=lambda name: metrics[name]["rmse"])
    fitted_models = {}
    for model_name in ("xgboost", "lightgbm"):
        model = _make_model(model_name, tuned_parameters[model_name])
        model.fit(supervised[FEATURE_COLUMNS], supervised[TARGET_COLUMN])
        fitted_models[model_name] = model
        joblib.dump(
            {
                "model": model,
                "feature_columns": FEATURE_COLUMNS,
                "target": TARGET_COLUMN,
                "forecast_horizon_months": FORECAST_HORIZON_MONTHS,
                "parameters": tuned_parameters[model_name],
            },
            artifact_dir / f"person_b_{model_name}.joblib",
        )

    latest_month = monthly["month"].max()
    latest = monthly.loc[monthly["month"].eq(latest_month)].copy()
    latest["forecast_ev_registrations_3m"] = np.maximum(
        0, fitted_models[selected_model_name].predict(latest[FEATURE_COLUMNS])
    )
    latest["forecast_ev_registrations_per_charger"] = latest[
        "forecast_ev_registrations_3m"
    ].div(latest["charger_count"] + 1)
    latest["demand_urgency_score"] = latest[
        "forecast_ev_registrations_per_charger"
    ].rank(method="average", pct=True)
    latest["forecast_origin_month"] = latest_month.strftime("%Y-%m")
    latest["forecast_horizon_months"] = FORECAST_HORIZON_MONTHS
    latest["model_name"] = selected_model_name
    latest["current_ev_registrations_total"] = latest["ev_registrations_total"]

    forecast_columns = [
        "rto_id",
        "state",
        "rto_name",
        "forecast_origin_month",
        "forecast_horizon_months",
        "current_ev_registrations_total",
        "ev_registrations_2w",
        "ev_registrations_3w",
        "ev_registrations_4w",
        "charger_count",
        "charger_density_per_100_sq_km",
        "forecast_ev_registrations_3m",
        "forecast_ev_registrations_per_charger",
        "demand_urgency_score",
        "model_name",
    ]
    forecasts = latest[forecast_columns].sort_values(
        "forecast_ev_registrations_3m", ascending=False
    )
    forecast_path = output_dir / FORECAST_FILE
    forecasts.to_parquet(forecast_path, index=False)
    shap_importance, shap_error = _shap_summary(
        fitted_models[selected_model_name], latest[FEATURE_COLUMNS]
    )
    report = {
        "source_file": SOURCE_FILE,
        "source_rows": int(len(source)),
        "rto_count": int(forecasts["rto_id"].nunique()),
        "month_count": int(monthly["month"].nunique()),
        "spatial_context_loaded": spatial_context is not None,
        "latest_observed_month": latest_month.strftime("%Y-%m"),
        "target": (
            "Sum of sampled electric vehicle registrations over the three months after the "
            "feature month; this is a demand proxy, not observed charging load."
        ),
        "selected_model": selected_model_name,
        "models": metrics,
        "shap_mean_absolute_values": shap_importance,
        "shap_error": shap_error,
        "outputs": {
            "forecasts": str(forecast_path),
            "xgboost_artifact": str(artifact_dir / "person_b_xgboost.joblib"),
            "lightgbm_artifact": str(artifact_dir / "person_b_lightgbm.joblib"),
        },
    }
    (output_dir / METRICS_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return forecasts


if __name__ == "__main__":
    result = build_person_b()
    print(f"Built Person B forecasts for {len(result):,} RTOs in {OUTPUT_DIR}")