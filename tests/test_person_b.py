import pandas as pd

from person_b import build_monthly_features, make_supervised_frame


def _registration_rows():
    rows = []
    for month in range(1, 8):
        rows.extend(
            [
                {
                    "registrationMonthMMYY": f"{month:02d}-21",
                    "stateName": "Odisha",
                    "rtoCode": "OR02",
                    "rtoName": "RTO Cuttack",
                    "vehicleCategoryName": "THREE WHEELER(T)",
                    "vehicleClassName": "Three Wheeler (Passenger)",
                    "fuelName": "ELECTRIC(BOV)",
                    "vehicleCount": month,
                },
                {
                    "registrationMonthMMYY": f"{month:02d}-21",
                    "stateName": "Odisha",
                    "rtoCode": "OR02",
                    "rtoName": "RTO Cuttack",
                    "vehicleCategoryName": "LIGHT MOTOR VEHICLE",
                    "vehicleClassName": "Motor Car",
                    "fuelName": "PURE EV",
                    "vehicleCount": 2 * month,
                },
                {
                    "registrationMonthMMYY": f"{month:02d}-21",
                    "stateName": "Odisha",
                    "rtoCode": "OR02",
                    "rtoName": "RTO Cuttack",
                    "vehicleCategoryName": "THREE WHEELER(T)",
                    "vehicleClassName": "Three Wheeler (Passenger)",
                    "fuelName": "PETROL",
                    "vehicleCount": 100,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_monthly_features_normalize_rto_and_exclude_non_ev_rows():
    spatial = pd.DataFrame(
        {
            "rto_id": ["OD02"],
            "charger_count": [4],
            "charger_density_per_100_sq_km": [2.5],
            "rto_name": ["Cuttack"],
        }
    )

    features = build_monthly_features(_registration_rows(), spatial)

    assert features["rto_id"].unique().tolist() == ["OD02"]
    assert len(features) == 7
    assert features.iloc[0]["ev_registrations_total"] == 3
    assert features.iloc[0]["charger_count"] == 4
    assert features.iloc[0]["charger_density_per_100_sq_km"] == 2.5
    assert features.iloc[2]["ev_registrations_3w_rolling_3m"] == 6
    assert features.iloc[2]["ev_registrations_4w_rolling_3m"] == 12
    assert features.iloc[2]["commercial_2w3w_to_personal_4w_ratio"] == 6 / 13


def test_forward_target_sums_next_three_months_only():
    features = build_monthly_features(_registration_rows())

    supervised = make_supervised_frame(features)

    assert len(supervised) == 4
    assert supervised.iloc[0]["future_ev_registrations_3m"] == 27
    assert supervised.iloc[-1]["month"] == pd.Timestamp("2021-04-01")
    assert features.iloc[-1]["ev_registrations_total_lag_6"] == 3