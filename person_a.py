"""Spatial deficit, clustering, and baseline model pipeline for Person A."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
STATE_AREAS_KM2 = {
    "Andaman and Nicobar Islands": 8249,
    "Andhra Pradesh": 162968,
    "Arunachal Pradesh": 83743,
    "Assam": 78438,
    "Bihar": 94163,
    "Chandigarh": 114,
    "Chhattisgarh": 135192,
    "Dadra and Nagar Haveli and Daman and Diu": 603,
    "Delhi": 1484,
    "Goa": 3702,
    "Gujarat": 196024,
    "Haryana": 44212,
    "Himachal Pradesh": 55673,
    "Jammu and Kashmir": 42241,
    "Jharkhand": 79716,
    "Karnataka": 191791,
    "Kerala": 38863,
    "Ladakh": 59146,
    "Lakshadweep": 32,
    "Madhya Pradesh": 308252,
    "Maharashtra": 307713,
    "Manipur": 22327,
    "Meghalaya": 22429,
    "Mizoram": 21081,
    "Nagaland": 16579,
    "Odisha": 155707,
    "Puducherry": 490,
    "Punjab": 50362,
    "Rajasthan": 342239,
    "Sikkim": 7096,
    "Tamil Nadu": 130058,
    "Telangana": 112077,
    "Tripura": 10486,
    "Uttar Pradesh": 240928,
    "Uttarakhand": 53483,
    "West Bengal": 88752,
}
STATE_ALIASES = {
    "AN": "Andaman and Nicobar Islands",
    "ANDAMAN & NICOBAR ISLAND": "Andaman and Nicobar Islands",
    "ANDAMAN AND NICOBAR": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CHATTISGARH": "Chhattisgarh",
    "DD": "Dadra and Nagar Haveli and Daman and Diu",
    "DN": "Dadra and Nagar Haveli and Daman and Diu",
    "DAMAN AND DIU": "Dadra and Nagar Haveli and Daman and Diu",
    "DADRA & NAGAR HAVELI": "Dadra and Nagar Haveli and Daman and Diu",
    "DADRA AND NAGAR HAVELI": "Dadra and Nagar Haveli and Daman and Diu",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "Dadra and Nagar Haveli and Daman and Diu",
    "UT OF DNH AND DD": "Dadra and Nagar Haveli and Daman and Diu",
    "DL": "Delhi",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HR": "Haryana",
    "HP": "Himachal Pradesh",
    "JK": "Jammu and Kashmir",
    "JH": "Jharkhand",
    "KA": "Karnataka",
    "BANGALORE URBAN": "Karnataka",
    "KL": "Kerala",
    "KERAL": "Kerala",
    "KERAKA": "Kerala",
    "KERAK": "Kerala",
    "LERALA": "Kerala",
    "LD": "Lakshadweep",
    "MP": "Madhya Pradesh",
    "MH": "Maharashtra",
    "MN": "Manipur",
    "ML": "Meghalaya",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha",
    "PY": "Puducherry",
    "PONDICHERRY": "Puducherry",
    "PB": "Punjab",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TN": "Tamil Nadu",
    "TAMILNADU": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana",
    "UA": "Uttarakhand",
    "UK": "Uttarakhand",
    "UTTARAKHNAD": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}
RTO_PREFIX_ALIASES = {"OR": "OD", "UA": "UK"}
RTO_LOCATION_ALIASES = {
    "BILASHPUR": "Bilaspur",
    "JANGIR CHAMPA": "Janjgir-Champa",
    "DNH UT": "Silvassa",
    "CORMONDAL": "Koramangala",
    "CHAMARAJ NAGAR": "Chamarajanagar",
    "MADEIKERI": "Madikeri",
    "CHICKMAGALUR": "Chikkamagaluru",
    "CHENNAKESHAVANAGAR": "Bengaluru",
    "IRANJALAKKUDA": "Irinjalakuda",
    "EAST GODAVARI-KAKINADA": "Kakinada",
    "WEST GODAVARI - ELURU": "Eluru",
    "N.C HILLS": "North Cachar Hills",
    "KARBI ANGLOG": "Karbi Anglong",
    "KAMRUP RURAL": "Amingaon",
    "NAWARANGPUR": "Nabarangpur",
    "NAWANSHAHAR": "Nawanshahr",
    "KHAMAO": "Khamano",
    "SASNAGAR": "Mohali",
    "DERABASSI": "Dera Bassi",
    "POKRAN": "Pokaran",
    "PIPAD CITY": "Pipar City",
    "MEDTACITY": "Merta City",
    "RINGUS": "Reengus",
    "NEEMKATHANA": "Neem Ka Thana",
    "SWAIMADHOPUR": "Sawai Madhopur",
    "ARAREA": "Araria",
    "BUXUR": "Buxar",
    "JAUMUI": "Jamui",
    "ARAWAL": "Arwal",
    "GANGAPURCITY": "Gangapur City",
    "KOTPUTALI": "Kotputli",
    "RAMGANJMANDI": "Ramganj Mandi",
    "GUMIDIPOONDI": "Gummidipoondi",
    "TIRUVANAMALAI": "Tiruvannamalai",
    "CUDALORE": "Cuddalore",
    "TIRUCHENCODE": "Tiruchengode",
    "COBICHETTIPALAYAM": "Gobichettipalayam",
    "LALKUDI": "Lalgudi",
    "MUSURI": "Musiri",
    "SANGAGIRI": "Sankagiri",
    "SURAJMAHALVIHAR": "Surajmal Vihar",
    "PORBANDAR HIGHWAY": "Porbandar",
    "ATMAKUR-KURNOOL": "Atmakur",
    "SULLURPET": "Sullurpeta",
    "TADEPALLI GUDEM": "Tadepalligudem",
    "PALAKOLE": "Palakollu",
    "BAGHAPURANA": "Bagha Purana",
    "BHABHUA": "Bhabua",
    "POONAMALEE": "Poonamallee",
    "NAMAKKAL NORTH": "Namakkal",
}
ELECTRIC_FUELS = ("ELECTRIC", "PURE EV", "PLUG-IN HYBRID")
SEGMENT_PREFIXES = {
    "2w": ("TWO WHEELER",),
    "3w": ("THREE WHEELER",),
    "4w": (
        "FOUR WHEELER",
        "LIGHT MOTOR VEHICLE",
        "LIGHT GOODS VEHICLE",
        "LIGHT PASSENGER VEHICLE",
        "MEDIUM MOTOR VEHICLE",
        "MEDIUM GOODS VEHICLE",
        "MEDIUM PASSENGER VEHICLE",
        "HEAVY MOTOR VEHICLE",
        "HEAVY GOODS VEHICLE",
        "HEAVY PASSENGER VEHICLE",
    ),
}
TIER_NAMES = np.array(
    ["Critical Deficit", "Developing", "Balanced", "Low Priority"], dtype=object
)
FEATURE_COLUMNS = [
    "ev_registrations_2w",
    "ev_registrations_3w",
    "ev_registrations_4w",
    "charger_density_per_100_sq_km",
    "nearest_charger_distance_km",
]


def normalize_state(value: object) -> str | None:
    if pd.isna(value):
        return None
    raw = str(value).strip().replace("&amp;", "&")
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    key = re.sub(r"\s+", " ", raw).strip().upper()
    if key in {"", "UNKNOWN", "NAN", "NONE"}:
        return None
    if key in STATE_ALIASES:
        return STATE_ALIASES[key]
    canonical = {state.upper(): state for state in STATE_AREAS_KM2}
    return canonical.get(key, raw.strip().title())


def normalize_rto_code(value: object) -> str | None:
    if pd.isna(value):
        return None
    code = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    if not code:
        return None
    for old, new in RTO_PREFIX_ALIASES.items():
        if code.startswith(old):
            return new + code[len(old) :]
    return code


def classify_segment(value: object) -> str | None:
    category = str(value).strip().upper()
    for segment, prefixes in SEGMENT_PREFIXES.items():
        if category.startswith(prefixes):
            return segment
    return None


def _preferred_name(values: pd.Series) -> str | None:
    names = values.dropna().astype(str).str.strip()
    names = names.loc[names.ne("")]
    return names.value_counts().index[0] if not names.empty else None


def _read_registrations(path: Path) -> pd.DataFrame:
    usecols = [
        "stateName",
        "rtoCode",
        "rtoName",
        "vehicleCategoryName",
        "fuelName",
        "vehicleCount",
    ]
    registrations = pd.read_csv(path, usecols=usecols, low_memory=False)
    registrations["fuelName"] = registrations["fuelName"].fillna("").str.upper().str.strip()
    electric = registrations["fuelName"].str.startswith(ELECTRIC_FUELS)
    registrations = registrations.loc[electric].copy()
    registrations["segment"] = registrations["vehicleCategoryName"].map(classify_segment)
    registrations = registrations.loc[registrations["segment"].notna()].copy()
    registrations["rto_id"] = registrations["rtoCode"].map(normalize_rto_code)
    registrations["state"] = registrations["stateName"].map(normalize_state)
    registrations["vehicleCount"] = pd.to_numeric(
        registrations["vehicleCount"], errors="coerce"
    ).fillna(0)
    grouped = (
        registrations.groupby(["rto_id", "state", "segment"], dropna=False)["vehicleCount"]
        .sum()
        .unstack("segment", fill_value=0)
        .reset_index()
    )
    grouped.columns.name = None
    grouped = grouped.rename(
        columns={
            "2w": "ev_registrations_2w",
            "3w": "ev_registrations_3w",
            "4w": "ev_registrations_4w",
        }
    )
    for column in ("ev_registrations_2w", "ev_registrations_3w", "ev_registrations_4w"):
        if column not in grouped:
            grouped[column] = 0
    grouped["ev_registrations_total"] = grouped[
        ["ev_registrations_2w", "ev_registrations_3w", "ev_registrations_4w"]
    ].sum(axis=1)
    names = registrations.groupby("rto_id")["rtoName"].agg(_preferred_name)
    grouped = grouped.merge(
        names.rename("registration_rto_name"), on="rto_id", how="left", validate="many_to_one"
    )
    return grouped


def _load_rto_registry(data_dir: Path, registrations: pd.DataFrame) -> pd.DataFrame:
    master_path = data_dir / "Indian RTO.csv"
    master = pd.read_csv(master_path, dtype={"RTO": "string"}, encoding="utf-8-sig")
    master["rto_id"] = master["RTO"].map(normalize_rto_code)
    master["state"] = master["state"].map(normalize_state)
    master = master.rename(columns={"RTO": "rto_code", "Location": "rto_name"})
    master = master[["rto_id", "rto_code", "rto_name", "state"]].drop_duplicates(
        "rto_id", keep="first"
    )

    registration_names = registrations.drop_duplicates("rto_id").set_index("rto_id")[
        "registration_rto_name"
    ]
    master["rto_name"] = master["rto_name"].fillna(master["rto_id"].map(registration_names))
    master["spatial_resolution"] = "geocoded_rto_locality"

    # Keep known RTOs as the primary frame; supplement codes missing from the
    # registry using the Vahan state/RTO fields rather than silently dropping them.
    missing = registrations.loc[
        registrations["rto_id"].notna()
        & ~registrations["rto_id"].isin(master["rto_id"]),
        ["rto_id", "state", "registration_rto_name"],
    ].drop_duplicates("rto_id")
    if not missing.empty:
        missing["rto_code"] = missing["rto_id"]
        missing["rto_name"] = missing.pop("registration_rto_name").fillna("Unlisted RTO")
        missing["spatial_resolution"] = "geocoded_rto_locality"
        master = pd.concat([master, missing], ignore_index=True, sort=False)
    return master


def rto_location_query(rto_name: object, state: object) -> str | None:
    """Reduce an RTO office label to a Nominatim city/locality query."""
    if pd.isna(rto_name):
        return None
    location_parts = [part.strip() for part in str(rto_name).split(",") if part.strip()]
    location = location_parts[-1] if location_parts else ""
    if location.upper() == "DNH UT" and len(location_parts) > 1:
        location = location_parts[-2]
    location = re.sub(r"\([^)]*\)", " ", location)
    location = location.replace("_", " ")
    location = re.sub(
        r"\b(?:ADDL|ADDITIONAL|ASSISTANT|ASST|DY|DEPUTY|RTO|RTA|DTO|ARTO|RLA|MVI|MOTOR VEHICLE INSPECTOR|UNIT|OFFICE)\b\.?",
        " ",
        location,
        flags=re.IGNORECASE,
    )
    location = re.sub(r"[^A-Za-z0-9 .'-]", " ", location)
    location = re.sub(r"\s+", " ", location).strip(" .,-")
    location = RTO_LOCATION_ALIASES.get(location.upper(), location)
    if not location or location.lower() in {"unknown", "unlisted"}:
        return None
    normalized_state = normalize_state(state)
    parts = [location, normalized_state, "India"] if normalized_state else [location, "India"]
    return ", ".join(parts)


def _save_geocode_cache(cache: dict[str, dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    pd.DataFrame(cache.values()).to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def _geocode_rtos(
    rtos: pd.DataFrame,
    cache_path: Path,
    request_get=requests.get,
    minimum_request_interval: float = 1.1,
) -> pd.DataFrame:
    """Geocode unique RTO locations via Nominatim, persisting every result locally."""
    cache: dict[str, dict[str, object]] = {}
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        for row in cached.to_dict("records"):
            cache[str(row["query"])] = row

    queries = rtos.apply(
        lambda row: rto_location_query(row.get("rto_name"), row.get("state")), axis=1
    )
    missing_queries = list(dict.fromkeys(query for query in queries if query and query not in cache))
    last_request_started_at = 0.0
    for index, query in enumerate(missing_queries, start=1):
        wait_seconds = minimum_request_interval - (
            time.monotonic() - last_request_started_at
        )
        if last_request_started_at and wait_seconds > 0:
            time.sleep(wait_seconds)
        last_request_started_at = time.monotonic()
        response = request_get(
            "https://nominatim.openstreetmap.org/search",
            params={
                "q": query,
                "format": "jsonv2",
                "limit": 1,
                "countrycodes": "in",
            },
            headers={
                "User-Agent": os.getenv(
                    "NOMINATIM_USER_AGENT", "evpredict-local-dashboard/1.0"
                )
            },
            timeout=20,
        )
        if response.status_code == 429:
            _save_geocode_cache(cache, cache_path)
            raise RuntimeError(
                "Nominatim rate-limited the geocoding request. The completed cache was saved; "
                "wait before rerunning to resume."
            )
        response.raise_for_status()
        matches = response.json()
        match = matches[0] if matches else {}
        cache[query] = {
            "query": query,
            "latitude": pd.to_numeric(match.get("lat"), errors="coerce"),
            "longitude": pd.to_numeric(match.get("lon"), errors="coerce"),
            "display_name": match.get("display_name", ""),
            "geocode_status": "matched" if match else "not_found",
        }
        if index % 10 == 0 or index == len(missing_queries):
            _save_geocode_cache(cache, cache_path)
            print(f"Geocoded {index:,}/{len(missing_queries):,} uncached RTO locations")

    result = rtos.copy()
    result["geocode_query"] = queries
    cache_frame = pd.DataFrame(
        cache.values(),
        columns=["query", "latitude", "longitude", "display_name", "geocode_status"],
    ).drop_duplicates("query")
    result = result.merge(
        cache_frame[["query", "latitude", "longitude", "display_name", "geocode_status"]],
        left_on="geocode_query",
        right_on="query",
        how="left",
        validate="many_to_one",
    ).drop(columns="query")
    result["spatial_resolution"] = np.where(
        result[["latitude", "longitude"]].notna().all(axis=1),
        "geocoded_rto_locality",
        "unlocated",
    )
    return result


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dlat = lat2[None, :] - lat1[:, None]
    dlon = lon2[None, :] - lon1[:, None]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1[:, None]) * np.cos(lat2[None, :]) * np.sin(
        dlon / 2
    ) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _spatial_metrics(
    rtos: pd.DataFrame, data_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stations_path = data_dir / "india_ocm_chargers.parquet"
    if not stations_path.exists():
        raise FileNotFoundError(
            f"Missing {stations_path.name}; place the OpenChargeMap parquet in {data_dir}"
        )
    stations = pd.read_parquet(stations_path)
    required_columns = {"ocm_id", "latitude", "longitude", "num_points"}
    missing_columns = required_columns - set(stations.columns)
    if missing_columns:
        raise ValueError(
            f"{stations_path.name} is missing required columns: {', '.join(sorted(missing_columns))}"
        )
    stations["latitude"] = pd.to_numeric(stations["latitude"], errors="coerce")
    stations["longitude"] = pd.to_numeric(stations["longitude"], errors="coerce")
    stations["state"] = stations["state"].map(normalize_state) if "state" in stations else None
    valid_coordinates = (
        stations["latitude"].between(-90, 90) & stations["longitude"].between(-180, 180)
    )
    stations = stations.loc[valid_coordinates].drop_duplicates("ocm_id").copy()
    stations["charging_points"] = pd.to_numeric(
        stations["num_points"], errors="coerce"
    ).fillna(0).clip(lower=0)
    stations["state"] = stations["state"].map(normalize_state)

    result = rtos.copy()
    coordinates = result[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    located = coordinates.notna().all(axis=1)
    if not located.any():
        raise ValueError("No RTO locations were geocoded; check the Nominatim cache and source names")
    result[["latitude", "longitude"]] = coordinates
    rto_coordinates = coordinates.loc[located].to_numpy(dtype=float)
    station_coordinates = stations[["latitude", "longitude"]].to_numpy(dtype=float)
    distances = _haversine_km(
        rto_coordinates[:, 0],
        rto_coordinates[:, 1],
        station_coordinates[:, 0],
        station_coordinates[:, 1],
    )
    result["nearest_charger_distance_km"] = np.nan
    result.loc[located, "nearest_charger_distance_km"] = distances.min(axis=1)

    located_indices = result.index[located].to_numpy()
    located_states = result.loc[located, "state"].to_numpy()
    assignments = np.empty(len(stations), dtype=int)
    for station_index, state in enumerate(stations["state"]):
        matching_state = np.flatnonzero(located_states == state) if pd.notna(state) else np.array([])
        candidates = matching_state if len(matching_state) else np.arange(len(located_indices))
        nearest = candidates[np.argmin(distances[candidates, station_index])]
        assignments[station_index] = located_indices[nearest]

    position_by_index = {index: position for position, index in enumerate(located_indices)}
    assignment_positions = np.array([position_by_index[index] for index in assignments])
    assigned_stations = np.bincount(assignment_positions, minlength=len(located_indices))
    assigned_points = np.bincount(
        assignment_positions,
        weights=stations["charging_points"].to_numpy(dtype=float),
        minlength=len(located_indices),
    )
    result["charger_count"] = 0
    result["charging_points"] = 0.0
    result.loc[located_indices, "charger_count"] = assigned_stations
    result.loc[located_indices, "charging_points"] = assigned_points

    state_rto_counts = result.groupby("state")["rto_id"].transform("count").replace(0, np.nan)
    result["area_sq_km"] = result["state"].map(STATE_AREAS_KM2).div(state_rto_counts)
    result["charger_density_per_100_sq_km"] = (
        result["charger_count"].div(result["area_sq_km"]).mul(100).fillna(0.0)
    )
    result["state_charger_count"] = result["state"].map(
        stations.groupby("state", dropna=True).size()
    ).fillna(0).astype(int)
    result["charger_assignment_method"] = np.where(
        located, "nearest_geocoded_rto", "unassigned_no_rto_location"
    )
    max_distance = result["nearest_charger_distance_km"].max(skipna=True)
    result["nearest_charger_distance_km"] = result[
        "nearest_charger_distance_km"
    ].fillna(max_distance if pd.notna(max_distance) else 0.0)
    stations["assigned_rto_id"] = [
        result.loc[index, "rto_id"] for index in assignments
    ]
    return result, stations


def _minmax(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    low, high = numeric.min(), numeric.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        return pd.Series(0.0, index=values.index)
    return (numeric - low) / (high - low)


def _add_deficit_index(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["registration_demand_score"] = _minmax(
        np.log1p(result["ev_registrations_total"])
    )
    result["charger_scarcity_score"] = 1 - _minmax(
        np.log1p(result["charger_density_per_100_sq_km"])
    )
    result["distance_deficit_score"] = _minmax(result["nearest_charger_distance_km"])
    result["cdi"] = (
        0.5 * result["registration_demand_score"]
        + 0.3 * result["charger_scarcity_score"]
        + 0.2 * result["distance_deficit_score"]
    )
    tier_index = np.ceil(result["cdi"].rank(method="first", pct=True) * 4).astype(int) - 1
    result["priority_tier"] = TIER_NAMES[3 - tier_index.clip(0, 3).to_numpy()]
    return result


def _cluster_and_model(frame: pd.DataFrame, artifact_dir: Path) -> dict[str, object]:
    features = frame[FEATURE_COLUMNS].copy()
    features["ev_registrations_2w"] = np.log1p(features["ev_registrations_2w"])
    features["ev_registrations_3w"] = np.log1p(features["ev_registrations_3w"])
    features["ev_registrations_4w"] = np.log1p(features["ev_registrations_4w"])
    features["charger_density_per_100_sq_km"] = np.log1p(
        features["charger_density_per_100_sq_km"]
    )
    features["nearest_charger_distance_km"] = np.log1p(
        features["nearest_charger_distance_km"]
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputer.fit_transform(features))

    spatial_metrics = _spatial_clusters(frame, artifact_dir)

    candidates = []
    for n_clusters in range(2, min(7, len(frame))):
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) < 2:
            continue
        candidates.append(
            (
                silhouette_score(scaled, labels, sample_size=min(1000, len(frame)), random_state=42),
                davies_bouldin_score(scaled, labels),
                model,
                labels,
            )
        )
    if candidates:
        best_kmeans = max(candidates, key=lambda item: (item[0], -item[1]))
        frame["kmeans_cluster"] = best_kmeans[3]
        kmeans_metrics = {
            "n_clusters": int(best_kmeans[2].n_clusters),
            "silhouette_score": float(best_kmeans[0]),
            "davies_bouldin_index": float(best_kmeans[1]),
        }
        joblib.dump(
            {"imputer": imputer, "scaler": scaler, "features": FEATURE_COLUMNS, "model": best_kmeans[2]},
            artifact_dir / "person_a_kmeans.joblib",
        )
    else:
        frame["kmeans_cluster"] = -1
        kmeans_metrics = {"n_clusters": 0, "silhouette_score": None, "davies_bouldin_index": None}

    hdbscan_candidates = []
    for min_cluster_size in (10, 20, 30):
        model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=5, copy=False)
        labels = model.fit_predict(scaled)
        non_noise = labels != -1
        unique = np.unique(labels[non_noise])
        if len(unique) < 2 or non_noise.sum() <= len(unique):
            continue
        silhouette = silhouette_score(
            scaled[non_noise],
            labels[non_noise],
            sample_size=min(1000, int(non_noise.sum())),
            random_state=42,
        )
        db_index = davies_bouldin_score(scaled[non_noise], labels[non_noise])
        hdbscan_candidates.append((silhouette, db_index, model, labels))
    if hdbscan_candidates:
        best_hdbscan = max(hdbscan_candidates, key=lambda item: (item[0], -item[1]))
        frame["hdbscan_cluster"] = best_hdbscan[3]
        hdbscan_metrics = {
            "min_cluster_size": int(best_hdbscan[2].min_cluster_size),
            "silhouette_score": float(best_hdbscan[0]),
            "davies_bouldin_index": float(best_hdbscan[1]),
            "noise_points": int(np.sum(best_hdbscan[3] == -1)),
        }
        joblib.dump(
            {"imputer": imputer, "scaler": scaler, "features": FEATURE_COLUMNS, "model": best_hdbscan[2]},
            artifact_dir / "person_a_hdbscan.joblib",
        )
    else:
        frame["hdbscan_cluster"] = -1
        hdbscan_metrics = {
            "min_cluster_size": None,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "noise_points": len(frame),
        }

    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURE_COLUMNS], frame["cdi"], test_size=0.2, random_state=42
    )
    rf_imputer = SimpleImputer(strategy="median")
    x_train_clean = rf_imputer.fit_transform(x_train)
    x_test_clean = rf_imputer.transform(x_test)
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(x_train_clean, y_train)
    predictions = rf.predict(x_test_clean)
    joblib.dump(
        {"imputer": rf_imputer, "features": FEATURE_COLUMNS, "model": rf},
        artifact_dir / "person_a_random_forest.joblib",
    )
    return {
        "spatial_kmeans": spatial_metrics,
        "kmeans": kmeans_metrics,
        "hdbscan": hdbscan_metrics,
        "random_forest_baseline": {
            "r2": float(r2_score(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "interpretation": (
                "Held-out scores measure how well the model reconstructs the CDI formula "
                "from its component inputs; they are not validation against observed charging need."
            ),
            "feature_importance": dict(
                sorted(
                    zip(FEATURE_COLUMNS, rf.feature_importances_.tolist()),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ),
        },
    }


def _spatial_clusters(frame: pd.DataFrame, artifact_dir: Path) -> dict[str, object]:
    frame["spatial_cluster"] = -1
    located = frame[["latitude", "longitude"]].notna().all(axis=1)
    if located.sum() < 3:
        return {
            "n_clusters": 0,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "located_rtos": int(located.sum()),
        }

    coordinates = frame.loc[located, ["latitude", "longitude"]].to_numpy(dtype=float)
    mean_latitude = float(coordinates[:, 0].mean())
    projected = np.column_stack(
        (
            coordinates[:, 1] * 111.32 * np.cos(np.radians(mean_latitude)),
            coordinates[:, 0] * 111.32,
        )
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(projected)
    candidates = []
    for n_clusters in range(2, min(13, len(projected))):
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) < 2:
            continue
        silhouette = silhouette_score(
            scaled, labels, sample_size=min(1000, len(scaled)), random_state=42
        )
        candidates.append(
            (silhouette, davies_bouldin_score(scaled, labels), model, labels)
        )
    if not candidates:
        return {
            "n_clusters": 0,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "located_rtos": int(located.sum()),
        }

    best = max(candidates, key=lambda item: (item[0], -item[1]))
    frame.loc[located, "spatial_cluster"] = best[3]
    joblib.dump(
        {
            "mean_latitude": mean_latitude,
            "scaler": scaler,
            "model": best[2],
        },
        artifact_dir / "person_a_spatial_kmeans.joblib",
    )
    return {
        "n_clusters": int(best[2].n_clusters),
        "silhouette_score": float(best[0]),
        "davies_bouldin_index": float(best[1]),
        "located_rtos": int(located.sum()),
    }


def build_person_a(
    data_dir: str | Path = ROOT,
    output_dir: str | Path = ROOT / "outputs",
) -> pd.DataFrame:
    """Build the Person A parquet, model artifacts, and evaluation report."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    registrations = _read_registrations(data_dir / "vehicle_registrations_500k.csv")
    rtos = _load_rto_registry(data_dir, registrations)
    rtos = _geocode_rtos(rtos, output_dir / "rto_geocodes.csv")
    frame = rtos.merge(
        registrations.drop(columns=["state", "registration_rto_name"]),
        on="rto_id",
        how="left",
        validate="one_to_one",
    )
    for column in (
        "ev_registrations_2w",
        "ev_registrations_3w",
        "ev_registrations_4w",
        "ev_registrations_total",
    ):
        frame[column] = frame[column].fillna(0)
    frame, stations = _spatial_metrics(frame, data_dir)
    frame = _add_deficit_index(frame)
    metrics = _cluster_and_model(frame, artifact_dir)

    parquet_path = output_dir / "rto_spatial_clusters.parquet"
    frame.to_parquet(parquet_path, index=False)
    stations.to_parquet(output_dir / "cleaned_charging_stations.parquet", index=False)
    report = {
        "rto_count": int(len(frame)),
        "geocoded_rto_count": int(frame[["latitude", "longitude"]].notna().all(axis=1).sum()),
        "charger_station_count": int(len(stations)),
        "spatial_resolution_counts": {
            str(key): int(value)
            for key, value in frame["spatial_resolution"].value_counts(dropna=False).items()
        },
        "charger_source": "india_ocm_chargers.parquet",
        "geocoding_source": "OpenStreetMap Nominatim",
        "ev_fuel_labels_included": list(ELECTRIC_FUELS),
        "cdi_definition": (
            "0.5 * normalized log(EV registrations) + 0.3 * normalized charger scarcity "
            "+ 0.2 * normalized nearest-charger distance"
        ),
        "models": metrics,
        "outputs": {
            "clusters": str(parquet_path),
            "charging_stations": str(output_dir / "cleaned_charging_stations.parquet"),
            "rto_geocodes": str(output_dir / "rto_geocodes.csv"),
            "artifacts": str(artifact_dir),
        },
    }
    (output_dir / "person_a_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return frame


if __name__ == "__main__":
    result = build_person_a()
    print(f"Built Person A outputs for {len(result):,} RTOs in {ROOT / 'outputs'}")
