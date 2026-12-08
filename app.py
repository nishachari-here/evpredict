"""Streamlit dashboard for spatial deficit and adoption-demand forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
CLUSTERS_PATH = OUTPUT_DIR / "rto_spatial_clusters.parquet"
STATIONS_PATH = OUTPUT_DIR / "cleaned_charging_stations.parquet"
DEMAND_PATH = OUTPUT_DIR / "rto_demand_forecasts.parquet"
DEMAND_METRICS_PATH = OUTPUT_DIR / "person_b_metrics.json"
TIERS = ["Critical Deficit", "Developing", "Balanced", "Low Priority"]
TIER_COLORS = {
    "Critical Deficit": "#c62828",
    "Developing": "#ef6c00",
    "Balanced": "#f9a825",
    "Low Priority": "#2e7d32",
}
FEATURE_LABELS = {
    "ev_registrations_total_lag_1": "EVs, previous month",
    "ev_registrations_total_lag_3": "EVs, 3-month lag",
    "ev_registrations_total_lag_6": "EVs, 6-month lag",
    "ev_registrations_2w_rolling_3m": "2W EVs, 3-month total",
    "ev_registrations_3w_rolling_3m": "3W EVs, 3-month total",
    "ev_registrations_4w_rolling_3m": "4W EVs, 3-month total",
    "growth_3m": "3-month growth",
    "growth_6m": "6-month growth",
    "commercial_2w3w_to_personal_4w_ratio": "2W/3W : personal 4W mix",
    "charger_count": "Existing charger sites",
    "charger_density_per_100_sq_km": "Charger density",
}


def render_spatial_tab(rtos: pd.DataFrame, stations: pd.DataFrame) -> None:
    located_rtos = rtos.dropna(subset=["latitude", "longitude"])
    with st.sidebar:
        st.header("Map filters", icon=":material/filter_alt:")
        selected_tiers = st.pills(
            "Urgency",
            TIERS,
            default=TIERS,
            selection_mode="multi",
            key="spatial_tiers",
        ) or []
        state_options = sorted(rtos["state"].dropna().unique().tolist())
        selected_states = st.multiselect(
            "State / UT", state_options, placeholder="All states", key="spatial_states"
        )
        cluster_options = sorted(
            int(cluster) for cluster in located_rtos["spatial_cluster"].dropna().unique()
        )
        selected_clusters = st.multiselect(
            "Nearby-RTO cluster", cluster_options, placeholder="All clusters", key="spatial_clusters"
        )
        with st.expander("Map notes", icon=":material/info:"):
            st.caption(
                "Urgency tiers are relative to this dataset. RTO markers are geocoded "
                "city/locality points, not official service-area boundaries."
            )
            st.caption(
                "Geocoding: OpenStreetMap Nominatim (© OpenStreetMap contributors, ODbL). "
                "Chargers: local OpenChargeMap parquet."
            )

    filtered = located_rtos.loc[located_rtos["priority_tier"].isin(selected_tiers)]
    if selected_states:
        filtered = filtered.loc[filtered["state"].isin(selected_states)]
    if selected_clusters:
        filtered = filtered.loc[filtered["spatial_cluster"].isin(selected_clusters)]

    with st.container(horizontal=True):
        st.metric("Mapped RTOs", f"{len(located_rtos):,}", border=True)
        st.metric("Critical", f"{int((filtered['priority_tier'] == TIERS[0]).sum()):,}", border=True)
        st.metric("OCM sites", f"{len(stations):,}", border=True)
        st.metric("Mean CDI", f"{filtered['cdi'].mean():.2f}" if not filtered.empty else "0.00", border=True)
    st.caption(
        f"{len(located_rtos):,} of {len(rtos):,} RTOs mapped. Marker size shows EV registrations; "
        "gray points are public OpenChargeMap locations."
    )

    map_tab, clusters_tab, detail_tab = st.tabs(
        ["Priority map", "Clusters", "RTO list"]
    )
    with map_tab:
        if filtered.empty:
            st.warning("No RTOs match the selected filters.")
            return
        figure = go.Figure()
        if not stations.empty:
            figure.add_trace(
                go.Scattergeo(
                    lat=stations["latitude"],
                    lon=stations["longitude"],
                    mode="markers",
                    name="OCM charging locations",
                    marker={"size": 3, "color": "#546e7a", "opacity": 0.45},
                    text=stations.get("title", pd.Series("Charging station", index=stations.index)),
                    hovertemplate="%{text}<extra>OpenChargeMap</extra>",
                )
            )
        for tier in TIERS:
            tier_rows = filtered.loc[filtered["priority_tier"] == tier]
            if tier_rows.empty:
                continue
            marker_sizes = 6 + 2.2 * (tier_rows["ev_registrations_total"].clip(lower=0) + 1).apply(
                lambda value: value ** 0.25
            )
            detail_columns = [
                "rto_id",
                "state",
                "cdi",
                "ev_registrations_total",
                "charger_count",
                "nearest_charger_distance_km",
                "spatial_cluster",
            ]
            figure.add_trace(
                go.Scattergeo(
                    lat=tier_rows["latitude"],
                    lon=tier_rows["longitude"],
                    mode="markers",
                    name=tier,
                    marker={
                        "size": marker_sizes.clip(6, 20),
                        "color": TIER_COLORS[tier],
                        "opacity": 0.86,
                        "line": {"width": 0.5, "color": "white"},
                    },
                    customdata=tier_rows[detail_columns].to_numpy(),
                    hovertemplate=(
                        "<b>%{text}</b><br>RTO: %{customdata[0]}<br>"
                        "State: %{customdata[1]}<br>Urgency index: %{customdata[2]:.2f}<br>"
                        "EV registrations: %{customdata[3]:,.0f}<br>"
                        "Assigned OCM stations: %{customdata[4]}<br>"
                        "Nearest charger: %{customdata[5]:.1f} km<br>"
                        "Nearby-RTO cluster: %{customdata[6]}<extra>%{fullData.name}</extra>"
                    ),
                    text=tier_rows["rto_name"],
                )
            )
        figure.update_layout(
            height=650,
            margin={"l": 0, "r": 0, "t": 15, "b": 0},
            legend={"orientation": "h", "yanchor": "bottom", "y": 0.01, "x": 0.01},
            geo={
                "scope": "asia",
                "projection": {"type": "mercator"},
                "center": {"lat": 22.5, "lon": 80.0},
                "lonaxis": {"range": [67, 98]},
                "lataxis": {"range": [5, 38]},
                "showland": True,
                "landcolor": "#f3f5f7",
                "showocean": True,
                "oceancolor": "#e8f1f8",
                "showcountries": True,
                "countrycolor": "#9aa4ad",
                "showcoastlines": True,
                "coastlinecolor": "#9aa4ad",
            },
        )
        st.plotly_chart(
            figure,
            width="stretch",
            alt="India RTOs colored by relative charging urgency with public charging locations",
        )
        st.caption(
            f"Showing {len(filtered):,} geocoded RTOs. "
            f"{len(rtos) - len(located_rtos):,} RTO locations could not be geocoded. "
            "Charger assignments use the nearest geocoded RTO point; area density uses "
            "state area divided evenly across listed RTOs."
        )

    with clusters_tab:
        cluster_summary = (
            filtered.groupby("spatial_cluster")
            .agg(
                rto_count=("rto_id", "count"),
                mean_urgency=("cdi", "mean"),
                critical_rtos=("priority_tier", lambda values: (values == TIERS[0]).sum()),
                ev_registrations=("ev_registrations_total", "sum"),
            )
            .reset_index()
            .sort_values("mean_urgency", ascending=False)
        )
        chart = px.bar(
            cluster_summary,
            x="spatial_cluster",
            y="mean_urgency",
            color="mean_urgency",
            color_continuous_scale=["#2e7d32", "#f9a825", "#ef6c00", "#c62828"],
            hover_data=["rto_count", "critical_rtos", "ev_registrations"],
            labels={"spatial_cluster": "Geographic cluster", "mean_urgency": "Mean urgency index"},
            title="Average urgency within each geographic cluster",
        )
        chart.update_layout(showlegend=False, height=400)
        st.plotly_chart(
            chart,
            width="stretch",
            alt="Mean charging urgency across nearby-RTO geographic clusters",
        )
        st.dataframe(
            cluster_summary,
            width="stretch",
            hide_index=True,
            alt="RTO counts, urgency, critical locations, and registrations by cluster",
        )

    with detail_tab:
        sort_order = st.selectbox(
            "Sort by", ["Highest urgency", "Most EV registrations", "Most chargers"]
        )
        sort_column = {
            "Highest urgency": "cdi",
            "Most EV registrations": "ev_registrations_total",
            "Most chargers": "charger_count",
        }[sort_order]
        display_columns = [
            "rto_id",
            "rto_name",
            "state",
            "priority_tier",
            "cdi",
            "spatial_cluster",
            "ev_registrations_total",
            "charger_count",
            "charging_points",
            "nearest_charger_distance_km",
        ]
        st.dataframe(
            filtered.sort_values(sort_column, ascending=False)[display_columns].rename(
                columns={
                    "rto_id": "RTO",
                    "rto_name": "RTO location",
                    "state": "State / UT",
                    "priority_tier": "Urgency level",
                    "cdi": "Urgency index",
                    "spatial_cluster": "Geographic cluster",
                    "ev_registrations_total": "EV registrations",
                    "charger_count": "OCM stations assigned",
                    "charging_points": "Charging points",
                    "nearest_charger_distance_km": "Nearest charger (km)",
                }
            ),
            width="stretch",
            hide_index=True,
            alt="RTOs sorted by urgency, registrations, or public charger count",
        )


def render_demand_tab(forecasts: pd.DataFrame, report: dict) -> None:
    if forecasts.empty:
        st.warning("Demand outputs are missing. Run `python person_b.py` to build the forecasts.")
        st.caption(
            "Forecasts use monthly electric registrations as a demand proxy; they are not "
            "measured charging sessions or energy load."
        )
        return

    selected_model = report.get("selected_model", "unavailable")
    model_metrics = report.get("models", {}).get(selected_model, {})
    model_label = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}.get(
        selected_model, selected_model.replace("_", " ").title()
    )
    forecast_origin = pd.to_datetime(
        report.get("latest_observed_month", ""), format="%Y-%m", errors="coerce"
    )
    origin_label = forecast_origin.strftime("%b %Y") if pd.notna(forecast_origin) else "n/a"
    metrics = st.columns(2, gap="small")
    metrics[0].metric("Model", model_label, border=True)
    metrics[1].metric("Forecast origin", origin_label, border=True)
    scores = st.columns(3, gap="small")
    scores[0].metric("Holdout R²", f"{model_metrics.get('r2', float('nan')):.3f}", border=True)
    scores[1].metric("Holdout RMSE", f"{model_metrics.get('rmse', float('nan')):.2f}", border=True)
    scores[2].metric("Holdout MAE", f"{model_metrics.get('mae', float('nan')):.2f}", border=True)
    st.caption(
        "The target is the sampled EV registration count over the next three months. "
        "It is a demand proxy, not observed charging load; scores are a chronological holdout."
    )
    if report.get("spatial_context_loaded") is False:
        st.warning(
            "These forecasts were built without Person A's spatial output. Charger counts are zero; "
            "run `python person_a.py` and then `python person_b.py` for charger-informed forecasts."
        )

    state_options = sorted(forecasts["state"].dropna().unique().tolist())
    controls = st.columns([1, 1.5, 1.2], vertical_alignment="bottom")
    selected_state = controls[0].selectbox("State / UT", ["All states"] + state_options)
    state_forecasts = forecasts if selected_state == "All states" else forecasts.loc[
        forecasts["state"] == selected_state
    ]
    rto_labels = state_forecasts.apply(
        lambda row: f"{row['rto_id']} | {row['rto_name']}" if pd.notna(row["rto_name"])
        else str(row["rto_id"]),
        axis=1,
    )
    selected_label = controls[1].selectbox("RTO", rto_labels.tolist())
    selected = state_forecasts.loc[rto_labels.eq(selected_label)].iloc[0]
    added_chargers = controls[2].slider(
        "Add chargers", min_value=0, max_value=100, value=0, step=1
    )
    current_chargers = int(selected["charger_count"])
    predicted_registrations = float(selected["forecast_ev_registrations_3m"])
    current_pressure = predicted_registrations / (current_chargers + 1)
    simulated_pressure = predicted_registrations / (current_chargers + added_chargers + 1)
    pressure_reduction = (
        (1 - simulated_pressure / current_pressure) * 100 if current_pressure else 0.0
    )
    with st.container(border=True):
        st.subheader("Charger addition scenario", icon=":material/ev_station:")
        scenario_metrics = st.columns(4, gap="small")
        scenario_metrics[0].metric("EVs / 3 mo", f"{predicted_registrations:,.0f}", border=True)
        scenario_metrics[1].metric("Existing sites", f"{current_chargers:,}", border=True)
        scenario_metrics[2].metric("Current / site", f"{current_pressure:,.1f}", border=True)
        scenario_metrics[3].metric("With additions", f"{simulated_pressure:,.1f}", border=True)
        if added_chargers:
            st.caption(
                f"Adding {added_chargers} chargers lowers modeled pressure by "
                f"{pressure_reduction:.1f}%."
            )
        else:
            st.caption("Increase the slider to compare a charger-addition scenario.")
        st.caption(
            "Illustrative pressure = forecast EV registrations ÷ (existing OCM stations "
            "+ added chargers + 1)."
        )

    left, right = st.columns([1.5, 1])
    with left:
        top = state_forecasts.nlargest(20, "demand_urgency_score").sort_values(
            "demand_urgency_score"
        ).copy()
        top["rto_label"] = (
            top["rto_name"].fillna(top["rto_id"]).astype(str).str.replace(r"\s+", " ", regex=True)
        )
        top["rto_label"] = top["rto_label"].str.slice(0, 30).str.rstrip()
        chart = px.bar(
            top,
            x="demand_urgency_score",
            y="rto_label",
            color="demand_urgency_score",
            color_continuous_scale=["#187a67", "#d2a52c", "#c94b38"],
            hover_data=[
                "rto_id",
                "rto_name",
                "state",
                "forecast_ev_registrations_3m",
                "charger_count",
            ],
            labels={"demand_urgency_score": "Relative urgency", "rto_label": "RTO"},
            title="Highest forecast demand pressure",
        )
        chart.update_layout(showlegend=False, height=540, coloraxis_showscale=False)
        st.plotly_chart(
            chart,
            width="stretch",
            alt="Twenty RTOs with the highest forecast registrations per public charging site",
        )
    with right:
        st.subheader("SHAP drivers")
        shap_values = report.get("shap_mean_absolute_values", {})
        if shap_values:
            shap_frame = pd.DataFrame(
                {"Feature": list(shap_values), "Mean |SHAP|": list(shap_values.values())}
            )
            shap_frame["Feature"] = shap_frame["Feature"].map(FEATURE_LABELS).fillna(
                shap_frame["Feature"]
            )
            shap_frame = shap_frame.sort_values("Mean |SHAP|", ascending=True)
            shap_chart = px.bar(
                shap_frame,
                x="Mean |SHAP|",
                y="Feature",
                orientation="h",
                color="Mean |SHAP|",
                color_continuous_scale=["#187a67", "#d2a52c", "#c94b38"],
            )
            shap_chart.update_layout(showlegend=False, coloraxis_showscale=False, height=450)
            st.plotly_chart(
                shap_chart,
                width="stretch",
                alt="Mean absolute SHAP impact for the model's forecast features",
            )
        else:
            st.info(report.get("shap_error", "SHAP summary is not available."))
    display_columns = [
        "rto_id",
        "rto_name",
        "state",
        "forecast_ev_registrations_3m",
        "charger_count",
        "forecast_ev_registrations_per_charger",
        "demand_urgency_score",
    ]
    display_labels = {
        "rto_id": "RTO ID",
        "rto_name": "RTO",
        "state": "State / UT",
        "forecast_ev_registrations_3m": "Forecast EVs (3 mo)",
        "charger_count": "OCM sites",
        "forecast_ev_registrations_per_charger": "Forecast EVs / site",
        "demand_urgency_score": "Relative urgency",
    }
    forecast_table = state_forecasts.sort_values(
        "demand_urgency_score", ascending=False
    )[display_columns].rename(columns=display_labels)
    forecast_table["Forecast EVs (3 mo)"] = forecast_table["Forecast EVs (3 mo)"].round(1)
    forecast_table["Forecast EVs / site"] = forecast_table["Forecast EVs / site"].round(1)
    forecast_table["Relative urgency"] = forecast_table["Relative urgency"].round(2)
    st.dataframe(
        forecast_table,
        width="stretch",
        hide_index=True,
        alt="RTO demand forecasts ranked by relative urgency",
    )


st.set_page_config(
    page_title="India EV charging infrastructure",
    page_icon=":material/electric_car:",
    layout="wide",
)
st.title("India EV charging infrastructure", icon=":material/electric_car:")
st.caption("RTO-level spatial coverage and adoption-demand signals")

if not CLUSTERS_PATH.exists() or not STATIONS_PATH.exists():
    st.error("Spatial outputs are missing. Run `python person_a.py` to build the map data.")
    st.stop()

rtos = pd.read_parquet(CLUSTERS_PATH)
stations = pd.read_parquet(STATIONS_PATH)
if not {"latitude", "longitude", "spatial_cluster"}.issubset(rtos.columns):
    st.error("Spatial outputs are outdated. Re-run `python person_a.py` to rebuild them.")
    st.stop()
if rtos.dropna(subset=["latitude", "longitude"]).empty:
    st.error("No RTOs have coordinates. Re-run the spatial pipeline to retry geocoding.")
    st.stop()

forecasts = pd.read_parquet(DEMAND_PATH) if DEMAND_PATH.exists() else pd.DataFrame()
report = json.loads(DEMAND_METRICS_PATH.read_text(encoding="utf-8")) if DEMAND_METRICS_PATH.exists() else {}
spatial_tab, demand_tab = st.tabs(["Spatial deficit", "Demand forecast"])
with spatial_tab:
    render_spatial_tab(rtos, stations)
with demand_tab:
    render_demand_tab(forecasts, report)
