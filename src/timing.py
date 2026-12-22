"""Compare grouping schedules and measure transfer near the service threshold."""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "work"
O = R / "city/analysis"
d = pd.read_csv(O / "observed_hourly_counts.csv")
pairs = pd.read_csv(O / "paired_year_counts.csv")
q = pd.read_csv(O / "queue_profile_results.csv")
coverage = []
near = []
for city, g in pairs.groupby("city"):
    for year in [2024, 2025]:
        f = d[(d.city == city) & (d.year == year)]
        v = g[f"all_motor_vehicles_{year}"]
        coverage.append(
            dict(
                city=city,
                year=year,
                all_points=f.count_point_id.nunique(),
                matched_points=g.count_point_id.nunique(),
                all_direction_hours=len(f),
                matched_direction_hours=len(g),
                full_median=f.all_motor_vehicles.median(),
                matched_median=v.median(),
                full_p95=f.all_motor_vehicles.quantile(0.95),
                matched_p95=v.quantile(0.95),
            )
        )
    for cap in [900, 1200, 1500, 1800, 2400, 3600, 4800, 7200]:
        for guard in [1, 1.15, 1.3]:
            threshold = 0.9 * cap
            admit = g.all_motor_vehicles_2024 * guard <= threshold
            exceed = g.all_motor_vehicles_2025 > threshold
            nearband = admit & (g.all_motor_vehicles_2024 >= 0.7 * threshold)
            near.append(
                dict(
                    city=city,
                    capacity=cap,
                    guard_factor=guard,
                    paired_hours=len(g),
                    admitted=int(admit.sum()),
                    exceedance=int((admit & exceed).sum()),
                    near_threshold_admitted=int(nearband.sum()),
                    near_threshold_exceedance=int((nearband & exceed).sum()),
                )
            )
pd.DataFrame(coverage).to_csv(O / "paired_sample_coverage.csv", index=False)
pd.DataFrame(near).to_csv(O / "paired_near_threshold.csv", index=False)
keys = [
    "profile_id",
    "arrival_multiplier",
    "capacity",
    "duration_seconds",
    "pulse_factor",
    "pulse_start_seconds",
]
a = q[(q.duration_seconds == 30) & (q.arrangement == "even")].copy()
b = q[(q.duration_seconds == 30) & (q.arrangement == "one_group")].copy()
x = a.merge(
    b[keys + ["incremental_mean_delay_seconds", "maximum_queue_vehicles"]],
    on=keys,
    suffixes=("_even", "_one"),
    validate="one_to_one",
)
x["clustering_delay_difference_seconds"] = (
    x.incremental_mean_delay_seconds_one - x.incremental_mean_delay_seconds_even
)
x["clustering_less_delay"] = x.clustering_delay_difference_seconds < -1e-6
x.to_csv(O / "clustering_comparisons.csv", index=False)
rows = []
for group, g in x.groupby(
    ["city", "year", "capacity", "arrival_multiplier", "pulse_factor", "pulse_start_seconds"]
):
    for scope, sub in [
        ("all_profiles", g),
        ("hourly_service_sufficient", g[g.hourly_service_sufficient]),
    ]:
        row = dict(
            zip(
                [
                    "city",
                    "year",
                    "capacity",
                    "arrival_multiplier",
                    "pulse_factor",
                    "pulse_start_seconds",
                ],
                group,
            )
        )
        row.update(
            scope=scope,
            profiles=len(sub),
            clustering_less_delay=int(sub.clustering_less_delay.sum()),
            median_difference_seconds=sub.clustering_delay_difference_seconds.median(),
            minimum_difference_seconds=sub.clustering_delay_difference_seconds.min(),
            maximum_difference_seconds=sub.clustering_delay_difference_seconds.max(),
        )
        rows.append(row)
pd.DataFrame(rows).to_csv(O / "clustering_summary.csv", index=False)
nom = q[
    (q.year == 2025)
    & (q.capacity == 1200)
    & (q.arrival_multiplier == 1)
    & (q.duration_seconds == 30)
    & q.hourly_service_sufficient
    & (q.arrangement != "none")
]
nom.to_csv(O / "figure_city_queue_data.csv", index=False)
