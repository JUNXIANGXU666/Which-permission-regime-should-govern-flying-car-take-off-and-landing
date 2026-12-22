"""Contrast fixed local budgets with equal shares of a city budget."""

import hashlib
import json
from pathlib import Path

import pandas as pd

r = Path(__file__).resolve().parents[1] / "work"
rows = [
    json.loads(s) for s in (r / "experiments/retained/results.jsonl").read_text(encoding="utf8").splitlines()
]
checks = {
    "cases": len(rows) == 150,
    "unique": len({x["id"] for x in rows}) == 150,
    "converged": all(x["result"]["status"] == "converged" for x in rows),
    "residual": max(x["result"]["residual"] for x in rows) < 1e-7,
    "demand_conservation": max(x["result"]["demand_error"] for x in rows) < 1e-8,
    "movement_conservation": max(x["result"]["movement_error"] for x in rows) < 1e-8,
    "occupation": max(x["result"]["max_occupation"] for x in rows) < 1,
    "utilisation": max(x["result"]["max_site_utilisation"] for x in rows) < 1,
}
baselines = {
    (x["network"], x["params"]["demand_scale"]): x["result"]
    for x in rows
    if x["group"] == "nested_baseline"
}
out = []
for x in rows:
    if x["group"] == "nested_baseline":
        continue
    b = baselines[x["network"], x["params"]["demand_scale"]]
    d = x["result"]
    out.append(
        {
            "network": x["network"],
            "demand_scale": x["params"]["demand_scale"],
            "sites": x["sites"],
            "tau": x["params"]["occupation_seconds"],
            "budget_type": x["budget_type"],
            "budget": x["params"]["road_budget"],
            "mean_change_pct": 100 * (d["mean_time"] / b["mean_time"] - 1),
            "conventional_change_pct": 100
            * (d["conventional_mean"] / b["conventional_mean"] - 1),
            "worst_zone_change_pct": 100
            * max(
                d["zone_conventional_time"][k] / b["zone_conventional_time"][k] - 1
                for k in b["zone_conventional_time"]
            ),
        }
    )
df = pd.DataFrame(out)
df.to_csv(r / "outputs/analysis/nested_itinerary_sensitivity.csv", index=False)
report = {
    "all_pass": all(checks.values()),
    "checks": checks,
    "cases": 150,
    "max_residual": max(x["result"]["residual"] for x in rows),
    "results_sha256": hashlib.sha256(
        (r / "experiments/retained/results.jsonl").read_bytes()
    ).hexdigest(),
}
(r / "checks/nested_experiment_validation.json").write_text(json.dumps(report, indent=2))
assert all(checks.values())
