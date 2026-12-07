import requests
import pandas as pd

API_KEY = "eac93954-ac18-43dc-9988-83541d3d025a"
url = "https://api.openchargemap.io/v3/poi/"

params = {
    "output": "json",
    "countrycode": "IN",
    "maxresults": 10000,   # High limit to pull all recorded Indian stations
    "compact": "true",     # Lighter payload without verbose lookup text
    "verbose": "false"
}
headers = {"X-API-Key": API_KEY}

response = requests.get(url, params=params, headers=headers)
stations = response.json()

# Flatten relevant fields for spatial joining with RTOs
rows = []
for s in stations:
    addr = s.get("AddressInfo") or {}
    conns = s.get("Connections") or []
    rows.append({
        "ocm_id": s.get("ID"),
        "title": addr.get("Title"),
        "town": addr.get("Town"),
        "state": addr.get("StateOrProvince"),
        "postcode": addr.get("Postcode"),
        "latitude": addr.get("Latitude"),
        "longitude": addr.get("Longitude"),
        "num_points": s.get("NumberOfPoints") or len(conns),
        "max_power_kw": max([c.get("PowerKW") or 0 for c in conns], default=0),
        "operator_id": s.get("OperatorID")
    })

df_chargers = pd.DataFrame(rows)
df_chargers.to_parquet("india_ocm_chargers.parquet", index=False)
print(f"Downloaded {len(df_chargers)} charging stations.")