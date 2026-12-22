"""Compare decisions for four and eight itineraries of each type."""

import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "work"
parsed = {}
for k, folder, group in [
    (4, "main", "uncertainty"),
    (8, "eight_itineraries", "uncertainty_k8"),
]:
    rows = [
        json.loads(l)
        for l in (R / f"experiments/{folder}/results.jsonl").read_text(encoding="utf8").splitlines()
    ]
    rows = [a for a in rows if a["group"] == group]
    baseline = {a["context"]: a["result"] for a in rows if a["policy"] == "Road only"}
    parsed[k] = {}
    for a in rows:
        r = a["result"]
        b = baseline[a["context"]]
        sig = (
            ("Road only", 0.0)
            if a["policy"] == "Road only"
            else (a["policy"], r["road_budget"])
        )
        rr = {
            "context": a["context"],
            "network": a["network"],
            "policy": a["policy"],
            "budget": sig[1],
            "signature": sig,
            "case_id": a["id"],
            "mean_time_min": r["mean_time"],
            "baseline_mean_min": b["mean_time"],
            "mean_change_pct": 100 * (r["mean_time"] / b["mean_time"] - 1),
            "worst_zone_change_pct": max(
                100 * (r["zone_conventional_time"][z] / b["zone_conventional_time"][z] - 1)
                for z in b["zone_conventional_time"]
            ),
        }
        parsed[k].setdefault(a["context"], {})[sig] = rr


def choice(opts, tol=None):
    admissible = [
        a
        for a in opts.values()
        if a["policy"] in ["Road only", "Kerbside"]
        and (tol is None or a["worst_zone_change_pct"] <= tol + 1e-6)
    ]
    best = min(a["mean_time_min"] for a in admissible)
    return min(
        (a for a in admissible if a["mean_time_min"] <= best + 1e-8),
        key=lambda a: (a["budget"], a["case_id"]),
    )


decisions = []
for context in sorted(parsed[4]):
    for tol in [0.0, 1.0, 5.0, 10.0]:
        c4 = choice(parsed[4][context], tol)
        c8 = choice(parsed[8][context], tol)
        b4 = choice(parsed[4][context])
        b8 = choice(parsed[8][context])
        transfer = parsed[8][context][c4["signature"]]
        record = {
            "context": context,
            "network": c4["network"],
            "tolerance_pct": tol,
            "choice_changed": c4["signature"] != c8["signature"],
            "admission_changed": (c4["policy"] == "Kerbside") != (c8["policy"] == "Kerbside"),
            "k4_selected_policy_feasible_under_k8": transfer["worst_zone_change_pct"]
            <= tol + 1e-6,
            "k4_selected_policy_k8_mean_change_pct": transfer["mean_change_pct"],
            "k4_selected_policy_k8_worst_zone_change_pct": transfer["worst_zone_change_pct"],
            "k4_selected_policy_k8_objective_minus_k8_opt_pp": transfer["mean_change_pct"]
            - c8["mean_change_pct"],
        }
        for label, c, b in [("k4", c4, b4), ("k8", c8, b8)]:
            for f in [
                "case_id",
                "policy",
                "budget",
                "mean_time_min",
                "baseline_mean_min",
                "mean_change_pct",
                "worst_zone_change_pct",
            ]:
                record[label + "_" + f] = c[f]
            record[label + "_unrestricted_policy"] = b["policy"]
            record[label + "_unrestricted_budget"] = b["budget"]
            record[label + "_protection_changes_choice"] = c["signature"] != b["signature"]
            record[label + "_forgone_saving_pp"] = c["mean_change_pct"] - b["mean_change_pct"]
        decisions.append(record)
d = pd.DataFrame(decisions)
assert len(d) == 1024 and not d.duplicated(["context", "tolerance_pct"]).any()
d.to_csv(R / "outputs/analysis/k8_decisions_by_context.csv", index=False)
d[d.choice_changed].to_csv(R / "outputs/analysis/k8_decision_changes.csv", index=False)
summary = []
for (network, tol), g in d.groupby(["network", "tolerance_pct"]):
    summary.append(
        {
            "network": network,
            "tolerance_pct": tol,
            "contexts": len(g),
            "k4_permits": int((g.k4_policy == "Kerbside").sum()),
            "k8_permits": int((g.k8_policy == "Kerbside").sum()),
            "choice_changes": int(g.choice_changed.sum()),
            "admission_changes": int(g.admission_changed.sum()),
            "k4_choices_infeasible_under_k8": int(
                (~g.k4_selected_policy_feasible_under_k8).sum()
            ),
            "largest_forgone_k4_pp": g.k4_forgone_saving_pp.max(),
            "largest_forgone_k8_pp": g.k8_forgone_saving_pp.max(),
        }
    )
s = pd.DataFrame(summary)
s.to_csv(R / "outputs/analysis/k8_decision_summary.csv", index=False)
# All policy comparisons for every background; benefit signs are separate from permit selection.
comparisons = []
for context in sorted(parsed[4]):
    for sig, a in parsed[4][context].items():
        b = parsed[8][context][sig]
        comparisons.append(
            {
                "context": context,
                "network": a["network"],
                "policy": a["policy"],
                "budget": a["budget"],
                "k4_mean_change_pct": a["mean_change_pct"],
                "k8_mean_change_pct": b["mean_change_pct"],
                "k4_worst_zone_change_pct": a["worst_zone_change_pct"],
                "k8_worst_zone_change_pct": b["worst_zone_change_pct"],
                "mean_saving_sign_changes": (a["mean_change_pct"] < -1e-6)
                != (b["mean_change_pct"] < -1e-6),
            }
        )
pd.DataFrame(comparisons).to_csv(R / "outputs/analysis/k8_policy_comparisons.csv", index=False)
