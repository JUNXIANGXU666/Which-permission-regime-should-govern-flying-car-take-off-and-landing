"""Match options to the road-only baseline and select feasible budgets."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "work"
RUN = ROOT / "experiments/main"


def select_option(a, column="mean_time"):
    best = a[column].astype(float).min()
    tied = a[a[column].astype(float) <= best + 1e-8].copy()
    tied["_budget"] = np.where(tied.policy == "Road only", 0, tied.road_budget)
    return tied.sort_values(["_budget", "id"]).iloc[0]


def main():
    completion = json.loads((RUN / "completion.json").read_text(encoding="utf8"))
    if not completion["all_present"] or completion["failed_ids"]:
        raise RuntimeError("Complete successful scenario set required")
    rows = [json.loads(l) for l in (RUN / "results.jsonl").read_text(encoding="utf8").splitlines()]
    rows += [
        json.loads(l)
        for l in (ROOT / "experiments/city_budget/results.jsonl").read_text(encoding="utf8").splitlines()
    ]
    by_context = {r["context"]: r["result"] for r in rows if r["policy"] == "Road only"}
    records = []
    for row in rows:
        r = row["result"]
        if row["group"] in ["matched_sites", "matched_total_budget"]:
            base = by_context[f"{row['network']}_{r['demand_scale']}_0.1_1440"]
        else:
            base = by_context[row["context"]]
        zones = {
            k: 100 * (v / base["zone_conventional_time"][k] - 1)
            for k, v in r["zone_conventional_time"].items()
        }
        flat = {
            k: row[k]
            for k in [
                "id",
                "network",
                "group",
                "context",
                "policy",
                "sites",
                "ground_k",
                "air_k",
            ]
        }
        flat.update(
            {
                k: v
                for k, v in r.items()
                if isinstance(v, (float, int, str)) and k not in ["network", "status"]
            }
        )
        flat.update(
            total_change=100 * (r["mean_time"] / base["mean_time"] - 1),
            conventional_change=100 * (r["conventional_mean"] / base["conventional_mean"] - 1),
            capable_change=100 * (r["capable_mean"] / base["mean_time"] - 1)
            if r["capable"]
            else 0,
            worst_zone_change=max(zones.values()),
            best_zone_change=min(zones.values()),
            zones_harmed=sum(v > 1e-6 for v in zones.values()),
            flight_share=100 * r["realised_share"],
        )
        records.append(flat)
    df = pd.DataFrame(records)
    out = ROOT / "outputs/analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_cases.csv", index=False)
    central = df[
        (df.group == "factorial")
        & (df.demand_scale == 1)
        & (df.capable.isin([0, 0.1]))
        & (df.air_capacity == 1440)
    ]
    central = central[central.context.isin(["sioux_1_0.1_1440", "grid_1_0.1_1440"])]
    central.to_csv(out / "central_cases.csv", index=False)
    selected = []
    for group in ["uncertainty", "factorial"]:
        kerb = df[(df.group == group) & (df.policy == "Kerbside")]
        groupcols = ["network", "context"] + (
            ["occupation_seconds"] if group == "factorial" else []
        )
        for key, rr in kerb.groupby(groupcols):
            ctxt = rr.iloc[0]["context"]
            base = df[(df.context == ctxt) & (df.policy == "Road only")].iloc[0]
            universe = pd.concat([rr, base.to_frame().T], ignore_index=True)
            best = select_option(universe)
            for tolerance in [0, 1, 5, 10]:
                safe = universe[universe.worst_zone_change.astype(float) <= tolerance + 1e-6]
                chosen = select_option(safe)
                selected.append(
                    dict(
                        group=group,
                        network=rr.iloc[0]["network"],
                        context=ctxt,
                        occupation_seconds=float(rr.iloc[0].occupation_seconds),
                        tolerance=tolerance,
                        unrestricted_id=str(best.id),
                        selected_id=str(chosen.id),
                        selected_budget=float(chosen.road_budget)
                        if chosen.policy == "Kerbside"
                        else 0,
                        selected_policy=chosen.policy,
                        total_change=float(chosen.total_change),
                        worst_zone_change=float(chosen.worst_zone_change),
                        flight_share=float(chosen.flight_share),
                        guard_changes_choice=bool(best.id != chosen.id),
                        best_total_change=float(best.total_change),
                        sacrifice_pp=float(chosen.total_change) - float(best.total_change),
                    )
                )
    selection = pd.DataFrame(selected)
    selection.to_csv(out / "policy_selection.csv", index=False)
    summary = {"planned_cases": len(df), "uncertainty_contexts": 256, "networks": {}}
    for net in ["sioux", "grid"]:
        r = df[(df.network == net) & (df.group == "uncertainty")]
        sc = selection[(selection.network == net) & (selection.group == "uncertainty")]
        sr = {}
        for policy in ["Designated", "Off-street", "Kerbside"]:
            p = r[r.policy == policy]
            if policy == "Kerbside":
                p = p[p.road_budget == 0.6]
            sr[policy] = {
                "cases": len(p),
                "saving_count": int((p.total_change < -1e-6).sum()),
                "saving_with_zone_harm": int(
                    ((p.total_change < -1e-6) & (p.worst_zone_change > 1e-6)).sum()
                ),
                "total_change_quantiles": dict(
                    zip(
                        ["min", "q10", "median", "q90", "max"],
                        np.quantile(p.total_change, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                    )
                ),
                "max_zone_change": float(p.worst_zone_change.max()),
                "flight_share_median": float(p.flight_share.median()),
            }
        sr["selection"] = {}
        for tol in [0, 1, 5, 10]:
            s = sc[sc.tolerance == tol]
            sr["selection"][str(tol)] = {
                "contexts": len(s),
                "flight_permitted": int((s.selected_policy == "Kerbside").sum()),
                "road_only_selected": int((s.selected_policy == "Road only").sum()),
                "guard_changes": int(s.guard_changes_choice.sum()),
                "max_saving_sacrificed_pp": float(s.sacrifice_pp.max()),
                "median_total_change": float(s.total_change.median()),
                "max_selected_zone_change": float(s.worst_zone_change.max()),
            }
        summary["networks"][net] = sr
    # Matched site changes expose the separate effects of dispersion and occupation.
    matched = df[df.group.isin(["matched_sites", "matched_total_budget"])]
    matched.to_csv(out / "matched_sites.csv", index=False)
    route = df[df.group == "route_sensitivity"]
    route.to_csv(out / "route_sensitivity.csv", index=False)
    delay = df[df.group == "delay_sensitivity"]
    delay.to_csv(out / "delay_sensitivity.csv", index=False)
    summary["central_cases"] = central[
        [
            "id",
            "network",
            "policy",
            "occupation_seconds",
            "road_budget",
            "mean_time",
            "total_change",
            "conventional_change",
            "worst_zone_change",
            "flight_share",
        ]
    ].to_dict("records")
    summary["extreme_examples"] = {}
    for net in ["sioux", "grid"]:
        r = df[
            (df.network == net)
            & (df.group == "uncertainty")
            & (df.policy == "Kerbside")
            & (df.total_change < 0)
        ]
        if len(r):
            summary["extreme_examples"][net] = r.loc[r.worst_zone_change.idxmax()].to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Check convergence and feasibility for the matched comparisons.
    finite = all(np.isfinite(df.select_dtypes("number").to_numpy().ravel()))
    checks = dict(
        all_cases_present=len(df) == 3284,
        unique_ids=df.id.nunique() == 3284,
        finite_scalars=finite,
        converged=all(r["result"]["status"] == "converged" for r in rows),
        fixed_point_tolerance=float(df.residual.max()) < 1.1e-7,
        movement_conservation=float(df.movement_error.max()) < 1e-7,
        demand_conservation=float(df.demand_error.max()) < 1e-7,
        occupation_feasible=float(df.max_occupation.max()) < 1,
        site_utilisation_feasible=float(df.max_site_utilisation.max()) < 1,
    )
    report = {
        "checks": checks,
        "all_pass": all(checks.values()),
        "cases": len(df),
        "maximum_residual": float(df.residual.max()),
        "maximum_demand_error": float(df.demand_error.max()),
        "maximum_movement_error": float(df.movement_error.max()),
        "maximum_occupation": float(df.max_occupation.max()),
        "maximum_site_utilisation": float(df.max_site_utilisation.max()),
        "input_results": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [RUN / "results.jsonl", ROOT / "experiments/city_budget/results.jsonl"]
        },
    }
    (ROOT / "checks/full_experiment_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"checks": report, "networks": summary["networks"]}, indent=2))


if __name__ == "__main__":
    main()
