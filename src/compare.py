"""Compare recalculated and archived tables by case, independent of row order."""

import sys
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

root = Path(__file__).resolve().parents[1]
compared = 0
for part in ("network", "cities"):
    path = root / "work/results" / part
    if not path.is_dir():
        continue
    for a in sorted((root / "results" / part).glob("*.csv")):
        b = path / a.name
        ref = pd.read_csv(a)
        actual = pd.read_csv(b)
        fields = [
            key
            for key in [
                "design",
                "id",
                "context",
                "network",
                "policy",
                "group",
                "ground_k",
                "air_k",
                "sites",
                "occupation_seconds",
                "demand_scale",
                "capable",
                "air_capacity",
                "road_budget",
                "budget",
                "tolerance",
                "tolerance_pct",
                "budget_type",
                "tau",
                "allocation",
                "groups_per_hour",
                "waiting_fraction",
                "itineraries",
                "retained",
                "od_distance_km",
                "volume_capacity",
                "closure_s",
                "city",
                "year",
                "capacity",
                "occupation_fraction",
                "throughput_multiplier",
                "guard_factor",
                "arrival_multiplier",
                "duration_seconds",
                "arrangement",
                "pulse_factor",
                "pulse_start_seconds",
                "scope",
            ]
            if key in ref.columns
        ]
        if not fields or ref.duplicated(fields).any():
            raise ValueError("Non-unique key in " + a.name)

        def order(d, fields=fields):
            return d.sort_values(fields).reset_index(drop=True)

        assert_frame_equal(
            order(ref),
            order(actual),
            check_dtype=False,
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
            obj=a.name,
        )
        print(a.name, len(ref), "rows matched")
        compared += 1
if not compared:
    sys.exit("Run the network or cities experiment before comparing results.")
