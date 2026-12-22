"""Form complete twelve-hour directional profiles for the two cities."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

r = Path(__file__).resolve().parents[1] / "work"
out = r / "city/analysis"
out.mkdir(parents=True, exist_ok=True)
frames = []
for city in ["Bristol", "Manchester"]:
    for year in [2024, 2025]:
        d = pd.DataFrame(
            json.loads((r.parent / f"inputs/counts/{city}_{year}.json").read_text(encoding="utf8"))
        )
        assert (d.year == year).all() and (
            d.local_authority_id == {"Bristol": 144, "Manchester": 85}[city]
        ).all()
        d["city"] = city
        frames.append(d)
d = pd.concat(frames, ignore_index=True)
classes = [
    "two_wheeled_motor_vehicles",
    "cars_and_taxis",
    "buses_and_coaches",
    "lgvs",
    "all_hgvs",
]
hgv = [
    "hgvs_2_rigid_axle",
    "hgvs_3_rigid_axle",
    "hgvs_4_or_more_rigid_axle",
    "hgvs_3_or_4_articulated_axle",
    "hgvs_5_articulated_axle",
    "hgvs_6_articulated_axle",
]
keys = ["city", "count_point_id", "count_date", "direction_of_travel", "hour"]
checks = {
    "unique_record_id": not d.id.duplicated().any(),
    "unique_count_key": not d.duplicated(keys).any(),
    "class_sum_reconciles": bool((d[classes].sum(axis=1) == d.all_motor_vehicles).all()),
    "hgv_sum_reconciles": bool((d[hgv].sum(axis=1) == d.all_hgvs).all()),
    "nonnegative": bool((d[classes + hgv + ["pedal_cycles"]] >= 0).all().all()),
    "hour_range": bool(d.hour.between(7, 18).all()),
    "valid_coordinate": bool(d.easting.notna().all() and d.northing.notna().all()),
    "date_year_matches": bool((pd.to_datetime(d.count_date).dt.year == d.year).all()),
}
d["excluded_motorway"] = d.road_category.isin(["TM", "PM"])
eligible = d[~d.excluded_motorway].copy()
gkeys = ["city", "year", "count_point_id", "count_date", "direction_of_travel"]
profiles = eligible.groupby(gkeys).hour.agg(["count", "min", "max"])
checks["complete_12_hour_profiles"] = bool(
    ((profiles["count"] == 12) & (profiles["min"] == 7) & (profiles["max"] == 18)).all()
)
checks["one_date_per_point_year_direction"] = (
    not eligible[gkeys]
    .drop_duplicates()
    .duplicated(["city", "year", "count_point_id", "direction_of_travel"])
    .any()
)
summary = []
for (city, year), a in d.groupby(["city", "year"]):
    b = a[~a.excluded_motorway]
    summary.append(
        {
            "city": city,
            "year": int(year),
            "raw_hourly_rows": len(a),
            "raw_points": a.count_point_id.nunique(),
            "excluded_motorway_rows": int(a.excluded_motorway.sum()),
            "included_hourly_rows": len(b),
            "included_points": b.count_point_id.nunique(),
            "directional_profiles": len(b[gkeys].drop_duplicates()),
            "observation_dates": b.count_date.nunique(),
            "q_median": float(b.all_motor_vehicles.median()),
            "q_p95": float(b.all_motor_vehicles.quantile(0.95)),
            "q_max": int(b.all_motor_vehicles.max()),
        }
    )
eligible = eligible.sort_values(gkeys + ["hour"])
eligible.to_csv(out / "observed_hourly_counts.csv", index=False)
d[d.excluded_motorway].to_csv(out / "motorway_exclusions.csv", index=False)
pivot = eligible.pivot(index=gkeys, columns="hour", values="all_motor_vehicles").reset_index()
pivot.columns = [f"q_{c:02d}" if isinstance(c, int) else c for c in pivot.columns]
pivot.insert(0, "profile_id", np.arange(len(pivot)))
pivot.to_csv(out / "observed_profiles.csv", index=False)
pd.DataFrame(summary).to_csv(out / "data_summary.csv", index=False)
record = {
    "all_pass": all(checks.values()),
    "checks": checks,
    "summary": summary,
    "observed_hourly_sha256": hashlib.sha256(
        (out / "observed_hourly_counts.csv").read_bytes()
    ).hexdigest(),
    "raw_records": len(d),
    "included_records": len(eligible),
    "profiles": len(pivot),
    "source": "DfT raw-counts API",
    "motorway_rule": "road_category in TM or PM",
}
(r / "checks/city_data_validation.json").write_text(
    json.dumps(record, indent=2), encoding="utf-8"
)
print(json.dumps(record, indent=2))
assert record["all_pass"] and len(d) == 4584 and len(eligible) == 3960 and len(pivot) == 330
