"""Streamlit dashboard for RTO EV urgency and spatial clusters."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
CLUSTERS_PATH = OUTPUT_DIR / "rto_spatial_clusters.parquet"
STATIONS_PATH = OUTPUT_DIR / "cleaned_charging_stations.parquet"
METRICS_PATH = OUTPUT_DIR / "person_a_metrics.json"
TIERS = ["Critical Deficit", "Developing", "Balanced", "Low Priority"]
TIER_COLORS = {
    "Critical Deficit": "#c62828",
    "Developing": "#ef6c00",
    "Balanced": "#f9a825",
    "Low Priority": "#2e7d32",
}

st.set_page_config(page_title="India EV Urgency Map", page_icon="⚡", layout="wide")
st.title("India EV Charging Urgency")
st.caption("RTO-level urgency, nearby charging locations, and geographic clusters")

if not CLUSTERS_PATH.exists() or not STATIONS_PATH.exists():
    st.error("Dashboard data is missing. Run `python person_a.py` to build the outputs.")
    st.stop()

rtos = pd.read_parquet(CLUSTERS_PATH)
stations = pd.read_parquet(STATIONS_PATH)
if not {"latitude", "longitude", "spatial_cluster"}.issubset(rtos.columns):
    st.error("Dashboard outputs are outdated. Re-run `python person_a.py` to rebuild them.")
    st.stop()
located_rtos = rtos.dropna(subset=["latitude", "longitude"])
if located_rtos.empty:
    st.error("No RTOs have coordinates. Re-run the pipeline to retry Nominatim geocoding.")
    st.stop()

with st.sidebar:
    st.header("Filter map")
    selected_tiers = st.multiselect("Urgency level", TIERS, default=TIERS)
    state_options = sorted(rtos["state"].dropna().unique().tolist())
    selected_states = st.multiselect("State / UT", state_options)
    cluster_options = sorted(
        int(cluster) for cluster in located_rtos["spatial_cluster"].dropna().unique()
    )
    selected_clusters = st.multiselect("Nearby-RTO cluster", cluster_options)
    st.divider()
    st.caption(
        "Urgency levels are relative to this dataset. RTO coordinates are geocoded "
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

critical_count = int((filtered["priority_tier"] == "Critical Deficit").sum())
mean_cdi = float(filtered["cdi"].mean()) if not filtered.empty else 0.0
station_count = int(len(stations))
coverage = f"{len(located_rtos):,} / {len(rtos):,}"
metrics = st.columns(4)
metrics[0].metric("RTOs on map", coverage)
metrics[1].metric("Critical urgency", f"{critical_count:,}")
metrics[2].metric("OCM locations", f"{station_count:,}")
metrics[3].metric("Mean urgency index", f"{mean_cdi:.2f}")

st.info(
    "Colors show relative urgency (red = highest). Marker size reflects EV registrations; "
    "gray dots show OpenChargeMap locations. Hover a point for the RTO, charger counts, "
    "nearest-station distance, and geographic cluster."
)

heatmap_tab, clusters_tab, detail_tab = st.tabs(
    ["Urgency heatmap", "Geographic clusters", "RTO details"]
)

with heatmap_tab:
    st.subheader("RTO urgency heatmap")
    if filtered.empty:
        st.warning("No RTOs match the selected filters.")
    else:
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
            custom_data = tier_rows[
                [
                    "rto_id",
                    "state",
                    "cdi",
                    "ev_registrations_total",
                    "charger_count",
                    "nearest_charger_distance_km",
                    "spatial_cluster",
                ]
            ].to_numpy()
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
                    customdata=custom_data,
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
        st.plotly_chart(figure, use_container_width=True)
        st.caption(
            f"Showing {len(filtered):,} geocoded RTOs. "
            f"{len(rtos) - len(located_rtos):,} RTO locations could not be geocoded. "
            "Charger assignments use the nearest geocoded RTO point; area density uses "
            "state area divided evenly across listed RTOs."
        )

with clusters_tab:
    st.subheader("Nearby-RTO clusters")
    if "spatial_cluster" in filtered:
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
            labels={
                "spatial_cluster": "Geographic cluster",
                "mean_urgency": "Mean urgency index",
            },
            title="Average urgency within each geographic cluster",
        )
        chart.update_layout(showlegend=False, height=400)
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
    else:
        st.warning("Spatial cluster labels are not available in the built output.")

with detail_tab:
    st.subheader("RTO priority list")
    sort_order = st.selectbox("Sort by", ["Highest urgency", "Most EV registrations", "Most chargers"])
    sort_columns = {
        "Highest urgency": "cdi",
        "Most EV registrations": "ev_registrations_total",
        "Most chargers": "charger_count",
    }
    details = filtered.sort_values(sort_columns[sort_order], ascending=False)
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
        details[display_columns].rename(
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
        use_container_width=True,
        hide_index=True,
    )
