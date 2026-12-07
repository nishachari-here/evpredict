import pandas as pd

from person_a import (
    _add_deficit_index,
    _geocode_rtos,
    _spatial_clusters,
    _spatial_metrics,
    classify_segment,
    normalize_rto_code,
    normalize_state,
    rto_location_query,
)


def test_normalize_state_and_legacy_rto_prefixes():
    assert normalize_state("CH:ChattisGarh") == "Chhattisgarh"
    assert normalize_state("Keral") == "Kerala"
    assert normalize_rto_code("OR02") == "OD02"
    assert normalize_rto_code("UA07") == "UK07"


def test_vehicle_categories_are_mapped_to_supported_segments():
    assert classify_segment("TWO WHEELER(NT)") == "2w"
    assert classify_segment("THREE WHEELER(T)") == "3w"
    assert classify_segment("LIGHT MOTOR VEHICLE") == "4w"
    assert classify_segment("OTHER THAN MENTIONED ABOVE") is None


def test_deficit_index_orders_critical_tier_above_low_priority():
    frame = pd.DataFrame(
        {
            "ev_registrations_total": [100, 1, 50, 20],
            "charger_density_per_100_sq_km": [0, 10, 5, 7],
            "nearest_charger_distance_km": [100, 1, 20, 5],
        }
    )
    result = _add_deficit_index(frame)
    critical = result.loc[result["priority_tier"] == "Critical Deficit", "cdi"].max()
    low_priority = result.loc[result["priority_tier"] == "Low Priority", "cdi"].min()
    assert critical > low_priority


def test_rto_location_query_removes_office_prefixes():
    assert rto_location_query("RTO,RAIPUR", "Chhattisgarh") == "RAIPUR, Chhattisgarh, India"
    assert rto_location_query("RTA ANANTAPUR", "Andhra Pradesh") == (
        "ANANTAPUR, Andhra Pradesh, India"
    )
    assert rto_location_query("RLA, SILVASSA, DNH UT", "Dadra and Nagar Haveli") == (
        "SILVASSA, Dadra and Nagar Haveli and Daman and Diu, India"
    )
    assert rto_location_query("DTO,ARAREA", "Bihar") == "Araria, Bihar, India"


def test_geocoder_caches_a_shared_location(tmp_path):
    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return [{"lat": "21.23", "lon": "81.63", "display_name": "Raipur, India"}]

    calls = []

    def fake_get(*args, **kwargs):
        calls.append(kwargs["params"]["q"])
        return Response()

    rtos = pd.DataFrame(
        {
            "rto_name": ["RTO,RAIPUR", "DTO,RAIPUR"],
            "state": ["Chhattisgarh", "Chhattisgarh"],
        }
    )
    result = _geocode_rtos(
        rtos,
        tmp_path / "rto_geocodes.csv",
        request_get=fake_get,
        minimum_request_interval=0,
    )
    assert len(calls) == 1
    assert result["latitude"].tolist() == [21.23, 21.23]
    assert result["spatial_resolution"].tolist() == [
        "geocoded_rto_locality",
        "geocoded_rto_locality",
    ]


def test_spatial_metrics_read_the_local_ocm_parquet(tmp_path):
    stations = pd.DataFrame(
        {
            "ocm_id": [1, 2],
            "title": ["charger west", "charger east"],
            "town": ["Town", "Town"],
            "state": ["Tamil Nadu", "Tamil Nadu"],
            "latitude": [10.01, 10.01],
            "longitude": [76.01, 76.99],
            "num_points": [2, 3],
        }
    )
    stations.to_parquet(tmp_path / "india_ocm_chargers.parquet", index=False)
    rtos = pd.DataFrame(
        {
            "rto_id": ["TN01", "TN02"],
            "state": ["Tamil Nadu", "Tamil Nadu"],
            "latitude": [10.0, 10.0],
            "longitude": [76.0, 77.0],
            "spatial_resolution": ["geocoded_rto_locality"] * 2,
        }
    )
    result, cleaned = _spatial_metrics(rtos, tmp_path)
    assert result["charger_count"].tolist() == [1, 1]
    assert result["charging_points"].tolist() == [2.0, 3.0]
    assert result["nearest_charger_distance_km"].max() < 2
    assert cleaned["assigned_rto_id"].tolist() == ["TN01", "TN02"]


def test_spatial_clustering_groups_nearby_rtos(tmp_path):
    frame = pd.DataFrame(
        {
            "latitude": [10.00, 10.01, 10.02, 10.03, 25.00, 25.01, 25.02, 25.03],
            "longitude": [76.00, 76.01, 76.02, 76.03, 82.00, 82.01, 82.02, 82.03],
        }
    )
    metrics = _spatial_clusters(frame, tmp_path)
    assert metrics["n_clusters"] == 2
    assert frame["spatial_cluster"].iloc[:4].nunique() == 1
    assert frame["spatial_cluster"].iloc[4:].nunique() == 1
    assert frame["spatial_cluster"].iloc[0] != frame["spatial_cluster"].iloc[4]
