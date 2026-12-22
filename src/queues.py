"""Compute delay for each closure schedule and arrival pattern."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from queue_model import closure_intervals, queue_profile

ROOT = Path(__file__).resolve().parents[1] / "work"


def atomic(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(temp, path)


def main():
    folder = ROOT / "city/analysis/queues"
    folder.mkdir(exist_ok=True)
    matrix = json.loads((ROOT.parent / "design/closures.json").read_text(encoding="utf8"))
    model = ROOT.parent / "src/queue_model.py"
    profiles = pd.read_csv(ROOT / "city/analysis/observed_profiles.csv")
    if len(profiles) != matrix["profiles"]:
        raise RuntimeError("Profile count mismatch")
    rates = matrix["arrival_multipliers"]
    capacities = matrix["capacities_vehicles_per_hour"]
    q = profiles[[f"q_{h:02d}" for h in range(7, 19)]].to_numpy(float)
    arrivals = np.broadcast_to(
        q[:, None, None, :] * np.array(rates)[None, :, None, None],
        (len(q), len(rates), len(capacities), 12),
    )
    c = np.broadcast_to(np.array(capacities)[None, None, :], arrivals.shape[:-1])
    meta = pd.MultiIndex.from_product(
        [profiles.profile_id, rates, capacities],
        names=["profile_id", "arrival_multiplier", "capacity"],
    ).to_frame(index=False)
    meta = meta.merge(profiles, on="profile_id", validate="many_to_one")
    meta["max_observed_hour"] = meta[[f"q_{h:02d}" for h in range(7, 19)]].max(axis=1)
    meta["hourly_service_sufficient"] = (
        meta.max_observed_hour * meta.arrival_multiplier <= meta.capacity * 0.9
    )
    meta.to_csv(folder / "scenario_profiles.csv", index=False)
    start = time.time()
    completed = 0
    artifacts = []
    for case in matrix["cases"]:
        path = folder / (case["id"] + ".csv")
        if path.exists():
            d = pd.read_csv(path)
            assert len(d) == len(meta)
        else:
            intervals = closure_intervals(
                12, case["duration_seconds"], 360, case["arrangement"]
            )
            result = queue_profile(
                arrivals, c, intervals, case["pulse_factor"], case["pulse_start_seconds"]
            )
            assert np.max(result["conservation_error"]) < 1e-6
            assert np.allclose(result["arrivals"], arrivals.sum(axis=-1), atol=1e-7)
            d = meta[["profile_id", "arrival_multiplier", "capacity"]].copy()
            for name, a in result.items():
                d[name] = a.ravel()
            temp = path.with_suffix(".csv.tmp")
            d.to_csv(temp, index=False)
            os.replace(temp, path)
        completed += len(d)
        artifacts.append(
            {
                "file": path.name,
                "rows": len(d),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        if len(artifacts) % 10 == 0:
            print(
                "Queue scenarios",
                completed,
                "of",
                matrix["planned_profile_scenarios"],
                flush=True,
            )
    assert completed == matrix["planned_profile_scenarios"]
    atomic(
        folder / "completion.json",
        {
            "all_present": True,
            "completed": completed,
            "planned": matrix["planned_profile_scenarios"],
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "matrix_sha256": hashlib.sha256(
                (ROOT.parent / "design/closures.json").read_bytes()
            ).hexdigest(),
            "elapsed_seconds": time.time() - start,
            "artifacts": artifacts,
        },
    )
    print("Queue complete", completed, flush=True)


if __name__ == "__main__":
    main()
