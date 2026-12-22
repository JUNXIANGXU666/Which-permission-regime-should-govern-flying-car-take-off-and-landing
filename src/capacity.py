"""Summarise required capacity, matched years and queue delay."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "work"
OUT = ROOT / "city/analysis"
d = pd.read_csv(OUT / "observed_hourly_counts.csv")
profiles = pd.read_csv(OUT / "observed_profiles.csv")
envelopes = []
for (city, year), g in d.groupby(["city", "year"]):
    for b in [0.025, 0.05, 0.1, 0.2]:
        for stress in [1, 1.15, 1.3]:
            c = g.all_motor_vehicles * stress / (1 - b)
            envelopes.append(
                {
                    "city": city,
                    "year": year,
                    "occupation_fraction": b,
                    "throughput_multiplier": stress,
                    "hours": len(g),
                    "points": g.count_point_id.nunique(),
                    "capacity_median": c.median(),
                    "capacity_p90": c.quantile(0.9),
                    "capacity_p95": c.quantile(0.95),
                    "capacity_max": c.max(),
                    "within_low_900": int((c <= 900).sum()),
                    "between_900_1800": int(((c > 900) & (c <= 1800)).sum()),
                    "above_1800": int((c > 1800).sum()),
                }
            )
pd.DataFrame(envelopes).to_csv(OUT / "capacity_envelopes.csv", index=False)
hourly = d.copy()
hourly["capacity_required"] = hourly.all_motor_vehicles / 0.9
hourly.groupby(["city", "year", "hour"]).agg(
    observations=("id", "size"),
    median_required=("capacity_required", "median"),
    p90_required=("capacity_required", lambda x: x.quantile(0.9)),
    above_1800=("capacity_required", lambda x: int((x > 1800).sum())),
).reset_index().to_csv(OUT / "capacity_by_hour.csv", index=False)
points = (
    d.groupby(["city", "year", "count_point_id"])
    .agg(
        easting=("easting", "first"),
        northing=("northing", "first"),
        road=("road_name", "first"),
        category=("road_category", "first"),
        observed_hours=("hour", "size"),
        peak_observed=("all_motor_vehicles", "max"),
        median_observed=("all_motor_vehicles", "median"),
    )
    .reset_index()
)
points["capacity_required"] = points.peak_observed / 0.9
points["capacity_band"] = np.select(
    [points.capacity_required <= 900, points.capacity_required <= 1800], [1, 2], default=3
)
points.to_csv(OUT / "map_count_points.csv", index=False)
keys = ["city", "count_point_id", "direction_of_travel", "hour"]
pairs = d[d.year == 2024].merge(
    d[d.year == 2025], on=keys, suffixes=("_2024", "_2025"), validate="one_to_one"
)
pairs["coordinate_shift_m"] = np.hypot(
    pairs.easting_2024 - pairs.easting_2025, pairs.northing_2024 - pairs.northing_2025
)
pairs["road_consistent"] = (pairs.road_name_2024 == pairs.road_name_2025) & (
    pairs.road_category_2024 == pairs.road_category_2025
)
spatial_ok = (pairs.coordinate_shift_m <= 50) & pairs.road_consistent
pairs.to_csv(OUT / "paired_year_counts.csv", index=False)
paired = pairs[spatial_ok].copy()
transfer = []
for city, g in paired.groupby("city"):
    for cap in [900, 1200, 1500, 1800, 2400, 3600, 4800, 7200]:
        for guard in [1, 1.15, 1.3]:
            allowed = g.all_motor_vehicles_2024 * guard <= 0.9 * cap
            violation = g.all_motor_vehicles_2025 > 0.9 * cap
            transfer.append(
                {
                    "city": city,
                    "capacity": cap,
                    "guard_factor": guard,
                    "paired_hours": len(g),
                    "paired_points": g.count_point_id.nunique(),
                    "admitted_2024": int(allowed.sum()),
                    "within_requirement_2025": int((allowed & ~violation).sum()),
                    "exceedance_2025": int((allowed & violation).sum()),
                    "exceedance_pct_of_admitted": 100
                    * int((allowed & violation).sum())
                    / max(int(allowed.sum()), 1),
                }
            )
pd.DataFrame(transfer).to_csv(OUT / "temporal_transfer.csv", index=False)
folder = OUT / "queues"
matrix = json.loads((ROOT.parent / "design/closures.json").read_text(encoding="utf8"))
certificate = json.loads((folder / "completion.json").read_text(encoding="utf8"))
meta = pd.read_csv(folder / "scenario_profiles.csv")
check_hashes = []
baselines = {}
for case in matrix["cases"]:
    if case["arrangement"] == "none":
        baselines[(case["pulse_factor"], case["pulse_start_seconds"])] = pd.read_csv(
            folder / (case["id"] + ".csv")
        )
frames = []
for case in matrix["cases"]:
    p = folder / (case["id"] + ".csv")
    a = pd.read_csv(p)
    entry = next(x for x in certificate["artifacts"] if x["file"] == p.name)
    check_hashes.append(hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"])
    b = baselines[case["pulse_factor"], case["pulse_start_seconds"]]
    assert a[["profile_id", "arrival_multiplier", "capacity"]].equals(
        b[["profile_id", "arrival_multiplier", "capacity"]]
    )
    a["incremental_mean_delay_seconds"] = a.mean_delay_seconds - b.mean_delay_seconds
    a["incremental_total_delay_vehicle_seconds"] = (
        a.delay_vehicle_seconds - b.delay_vehicle_seconds
    )
    assert a.incremental_mean_delay_seconds.min() > -1e-7
    a = a.merge(
        meta[
            [
                "profile_id",
                "arrival_multiplier",
                "capacity",
                "city",
                "year",
                "max_observed_hour",
            ]
        ],
        on=["profile_id", "arrival_multiplier", "capacity"],
        validate="one_to_one",
    )
    a["hourly_service_sufficient"] = (
        a.max_observed_hour * a.arrival_multiplier <= a.capacity * 0.9
    )
    for k, v in case.items():
        a["case_id" if k == "id" else k] = v
    frames.append(a)
full = pd.concat(frames, ignore_index=True)
full.to_csv(OUT / "queue_profile_results.csv", index=False)
fields = [
    "city",
    "year",
    "capacity",
    "arrival_multiplier",
    "duration_seconds",
    "arrangement",
    "pulse_factor",
    "pulse_start_seconds",
]
summary = []
for group, g in full.groupby(fields):
    for scope, sub in [
        ("all_profiles", g),
        ("hourly_service_sufficient", g[g.hourly_service_sufficient]),
    ]:
        row = dict(zip(fields, group))
        row.update(
            {
                "scope": scope,
                "profiles": len(sub),
                "median_additional_delay_seconds": sub.incremental_mean_delay_seconds.median(),
                "p90_additional_delay_seconds": sub.incremental_mean_delay_seconds.quantile(
                    0.9
                ),
                "median_max_queue_vehicles": sub.maximum_queue_vehicles.median(),
                "p90_max_queue_vehicles": sub.maximum_queue_vehicles.quantile(0.9),
                "profiles_with_terminal_queue": int((sub.end_queue_vehicles > 1e-6).sum()),
            }
        )
        summary.append(row)
pd.DataFrame(summary).to_csv(OUT / "queue_summary.csv", index=False)
checks = {
    "all_chunk_hashes_verified": all(check_hashes),
    "all_expected_scenarios": len(full) == 396000,
    "unique_profile_scenarios": not full.duplicated(
        ["case_id", "profile_id", "arrival_multiplier", "capacity"]
    ).any(),
    "finite_results": bool(
        np.isfinite(
            full[
                [
                    "mean_delay_seconds",
                    "maximum_queue_vehicles",
                    "incremental_mean_delay_seconds",
                ]
            ]
        )
        .all()
        .all()
    ),
    "conservation": bool(full.conservation_error.max() < 1e-6),
    "delay_monotonicity": bool(full.incremental_mean_delay_seconds.min() > -1e-7),
}
record = {
    "all_pass": all(checks.values()),
    "checks": checks,
    "scenarios": len(full),
    "max_conservation_error": float(full.conservation_error.max()),
    "matched_year_hours": len(paired),
    "excluded_pair_hours": int((~spatial_ok).sum()),
    "maximum_coordinate_shift_m": float(pairs.coordinate_shift_m.max()),
    "source_hash": hashlib.sha256((OUT / "queue_profile_results.csv").read_bytes()).hexdigest(),
}
(ROOT / "checks/city_experiment_validation.json").write_text(json.dumps(record, indent=2))
assert record["all_pass"]
