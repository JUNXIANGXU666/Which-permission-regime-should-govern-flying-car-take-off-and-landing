"""Check the minimum flight distance and long occupation experiments."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "work"
from assignment import Assignment, load_grid, load_sioux, pick_sites

O = R / "outputs/analysis"
D = pd.read_csv(O / "case_diagnostics.csv")
N = pd.read_csv(O / "nominal_diagnostics.csv")
rows = [
    json.loads(x)
    for x in (R / "experiments/distance_duration/results.jsonl").read_text(encoding="utf8").splitlines()
]
cases = {
    x["id"]: x
    for x in map(
        json.loads, (R.parent / "design/distance_duration.jsonl").read_text(encoding="utf8").splitlines()
    )
}
assert len(rows) == 54 and set(cases) == {r["id"] for r in rows}
cache = {}
out = []
errors = []
for row in rows:
    assert all(row[k] == v for k, v in cases[row["id"]].items())
    r = row["result"]
    key = (row["network"], row["sites"], row["min_flight_km"])
    if key not in cache:
        net = load_grid() if key[0] == "grid" else load_sioux()
        cache[key] = Assignment(
            net, pick_sites(net, key[1]), ground_k=4, air_k=4, min_flight_km=key[2]
        )
    m = cache[key]
    x = np.asarray(r["state"])
    q = m.net.demand * r["demand_scale"]
    cap = np.full(m.S, r["air_capacity"] / m.S)
    if r["occupation_seconds"] > 0:
        cap = np.minimum(cap, r["road_budget"] * 3600 / r["occupation_seconds"])
    rho = x[m.E :] / cap
    omega = m.Ao @ x[m.E :] * r["occupation_seconds"] / 3600
    wait = 30 / cap * rho / (1 - rho)
    tt = m.net.free_time * (
        1 + r["bpr_alpha"] * (x[: m.E] / (m.net.capacity * (1 - omega))) ** r["bpr_power"]
    )
    t = (
        m.A.T @ tt
        + m.B.T @ wait
        + m.is_air * (r["overhead_min"] + np.asarray(m.air_dist) * 60 / r["cruise_kmh"])
    )
    f, fg, pg, pa = m.split(t + m.is_air * r["flight_penalty"], q, r["capable"], r["theta"])
    error = abs(f @ t / q.sum() - r["mean_time"])
    errors.append(error)
    assert (
        error < 1e-7
        and abs(f.sum() - q.sum()) < 1e-7
        and np.max(rho) < 1
        and np.max(omega) < 1
        and r["status"] == "converged"
        and r["residual"] < 1e-7
    )
    base = N[(N.network == row["network"]) & (N.policy == "Road only")].iloc[0]
    rec = {k: row[k] for k in ["id", "network", "group", "policy", "sites", "min_flight_km"]}
    rec.update(
        {
            k: r[k]
            for k in [
                "occupation_seconds",
                "road_budget",
                "mean_time",
                "conventional_mean",
                "realised_share",
                "residual",
                "max_occupation",
                "max_site_utilisation",
                "overhead_min",
            ]
        }
    )
    rec["total_change_pct"] = 100 * (r["mean_time"] / base.mean_time - 1)
    out.append(rec)
S = pd.DataFrame(out)
S.to_csv(O / "targeted_sensitivity.csv", index=False)
record = {
    "cases": 54,
    "all_input_ids_match": True,
    "all_converged": True,
    "max_reconstructed_mean_error_min": max(errors),
    "max_normalised_residual": max(r["result"]["residual"] for r in rows),
    "max_occupation": max(r["result"]["max_occupation"] for r in rows),
    "max_site_utilisation": max(r["result"]["max_site_utilisation"] for r in rows),
    "max_demand_error": max(r["result"]["demand_error"] for r in rows),
    "max_movement_error": max(r["result"]["movement_error"] for r in rows),
    "results_sha256": hashlib.sha256(
        (R / "experiments/distance_duration/results.jsonl").read_bytes()
    ).hexdigest(),
}
(R / "checks/distance_duration.json").write_text(json.dumps(record, indent=2))
