"""Reconstruct time components, zone burdens and inclusive-cost decisions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

R = Path(__file__).resolve().parents[1] / "work"
from assignment import Assignment, load_grid, load_sioux, pick_sites

CACHE = {}


def get_model(row):
    key = (row["network"], row["sites"], row["ground_k"], row["air_k"])
    if key not in CACHE:
        net = load_grid() if key[0] == "grid" else load_sioux()
        CACHE[key] = Assignment(net, pick_sites(net, key[1]), ground_k=key[2], air_k=key[3])
    return CACHE[key]


def quantities(row):
    m = get_model(row)
    r = row["result"]
    x = np.asarray(r["state"])
    d = m.net.demand * r["demand_scale"]
    p = r["capable"]
    theta = r["theta"]
    cap = np.full(m.S, r["air_capacity"] / m.S)
    if r["occupation_seconds"] > 0:
        cap = np.minimum(cap, r["road_budget"] * 3600 / r["occupation_seconds"])
    rho = x[m.E :] / cap
    wait = 30 / cap * rho / np.maximum(1 - rho, 1e-6)
    omega = m.Ao @ x[m.E :] * r["occupation_seconds"] / 3600
    tt = np.asarray(r["link_time"])
    road = m.A.T @ tt
    waiting = m.B.T @ wait
    air = m.is_air * (r["overhead_min"] + np.asarray(m.air_dist) * 60 / r["cruise_kmh"])
    travel = road + waiting + air
    cost = travel + m.is_air * r["flight_penalty"]
    f, ordinary, pg, pa = m.split(cost, d, p, theta)
    assert abs(f @ travel / d.sum() - r["mean_time"]) < 1e-7
    costmat = np.where(m.valid, cost[m.idx], np.inf)
    logg = -logsumexp(np.where(m.ground_mask, -theta * costmat, -np.inf), axis=1) / theta
    loga = -logsumexp(-theta * costmat, axis=1) / theta
    odtime = np.sum(pg * np.where(m.valid, travel[m.idx], 0), axis=1)
    fastest = np.min(np.where(m.ground_mask, travel[m.idx], np.inf), axis=1)
    slow = m.is_air & (travel > fastest[m.od_idx] + 1e-8)
    odkm = np.array([np.linalg.norm(m.net.xy[o] - m.net.xy[v]) for o, v in m.net.od])
    distance_rows = []
    for lo, hi, label in [(0, 2, "0–2"), (2, 5, "2–5"), (5, 10, "5–10"), (10, np.inf, "10+")]:
        hit = m.is_air & (odkm[m.od_idx] >= lo) & (odkm[m.od_idx] < hi)
        distance_rows.append(
            {
                "id": row["id"],
                "network": row["network"],
                "policy": row["policy"],
                "occupation_seconds": r["occupation_seconds"],
                "od_distance_km": label,
                "flight_vehicles_h": float(f[hit].sum()),
                "share_of_flights_pct": float(100 * f[hit].sum() / max(r["air_flow"], 1e-15)),
            }
        )
    ops = m.B @ f
    vc = np.asarray(r["link_volume"]) / (m.net.capacity * (1 - omega))
    values = {
        "inclusive_time": float(np.average((1 - p) * logg + p * loga, weights=d)),
        "inclusive_conventional": float(np.average(logg, weights=d)),
        "road_component_min": float(f @ road / d.sum()),
        "waiting_component_min": float(f @ waiting / d.sum()),
        "flight_component_min": float(f @ air / d.sum()),
        "site_utilisation_mean": float(rho.mean()),
        "site_utilisation_p95": float(np.quantile(rho, 0.95)),
        "site_utilisation_max": float(rho.max()),
        "mean_wait_per_movement_min": float(ops @ wait / max(ops.sum(), 1e-15)),
        "mean_wait_per_flying_journey_min": float(
            f[m.is_air] @ waiting[m.is_air] / max(r["air_flow"], 1e-15)
        ),
        "mean_occupation_pct": float(omega.mean() * 100),
        "capacity_weighted_occupation_pct": float(
            np.average(omega, weights=m.net.capacity) * 100
        ),
        "max_occupation_pct": float(omega.max() * 100),
        "physical_slower_flight_share_pct": float(
            100 * f[slow].sum() / max(r["air_flow"], 1e-15)
        ),
        "movements_per_hour": float(ops.sum()),
        "vc_median": float(np.median(vc)),
        "vc_p95": float(np.quantile(vc, 0.95)),
        "vc_max": float(vc.max()),
    }
    return values, odtime, d, distance_rows


raw = []
for folder in ["main", "city_budget", "eight_itineraries"]:
    raw.extend(
        json.loads(s)
        for s in (R / "experiments" / folder / "results.jsonl").read_text(encoding="utf8").splitlines()
    )
bases = {
    (x["ground_k"], x["air_k"], x["context"]): x for x in raw if x["policy"] == "Road only"
}
base_q = {}
output = []
distance = []
for i, row in enumerate(raw):
    r = row["result"]
    context = row["context"]
    if row["group"] in ["matched_sites", "matched_total_budget"]:
        context = f"{row['network']}_{r['demand_scale']}_0.1_1440"
    key = (row["ground_k"], row["air_k"], context)
    base = bases[key]
    if key not in base_q:
        base_q[key] = quantities(base)
    bv, bt, _, _ = base_q[key]
    v, t, d, dist = quantities(row)
    br = base["result"]
    zone_pct = {
        k: 100 * (r["zone_conventional_time"][k] / br["zone_conventional_time"][k] - 1)
        for k in br["zone_conventional_time"]
    }
    zone_seconds = {
        k: 60 * (r["zone_conventional_time"][k] - br["zone_conventional_time"][k])
        for k in br["zone_conventional_time"]
    }
    delta = 60 * (t - bt)
    rec = {
        k: row[k]
        for k in ["id", "network", "group", "context", "policy", "sites", "ground_k", "air_k"]
    }
    rec.update(
        {
            k: r[k]
            for k in [
                "occupation_seconds",
                "road_budget",
                "demand_scale",
                "capable",
                "air_capacity",
                "theta",
                "flight_penalty",
                "cruise_kmh",
                "overhead_min",
                "mean_time",
                "conventional_mean",
                "air_flow",
                "realised_share",
            ]
        }
    )
    rec.update(v)
    rec.update(
        total_change_pct=100 * (r["mean_time"] / br["mean_time"] - 1),
        max_zone_change_pct=max(zone_pct.values()),
        max_zone_delay_seconds=max(zone_seconds.values()),
        max_od_delay_seconds=float(delta.max()),
        conventional_od_share_above_30s_pct=float(100 * np.sum(d[delta > 30]) / np.sum(d)),
        inclusive_change_min=v["inclusive_time"] - bv["inclusive_time"],
        inclusive_conventional_change_min=v["inclusive_conventional"]
        - bv["inclusive_conventional"],
        baseline_vc_median=bv["vc_median"],
        baseline_vc_p95=bv["vc_p95"],
        baseline_vc_max=bv["vc_max"],
    )
    output.append(rec)
    if (
        row["group"] == "factorial"
        and r["demand_scale"] == 1
        and r["air_capacity"] == 1440
        and r["capable"] in [0, 0.1]
    ):
        distance.extend(dist)
    if (i + 1) % 1000 == 0:
        print(json.dumps({"diagnosed": i + 1, "total": len(raw)}), flush=True)
D = pd.DataFrame(output)
out = R / "outputs/analysis"
out.mkdir(exist_ok=True)
D.to_csv(out / "case_diagnostics.csv", index=False)
pd.DataFrame(distance).to_csv(out / "nominal_flight_od_distance.csv", index=False)
nom = D[
    (D.group == "factorial")
    & (D.demand_scale == 1)
    & (D.air_capacity == 1440)
    & D.capable.isin([0, 0.1])
    & D.context.isin(["grid_1_0.1_1440", "sioux_1_0.1_1440"])
]
nom.to_csv(out / "nominal_diagnostics.csv", index=False)
summary = []
for k in [4, 8]:
    for net in ["grid", "sioux"]:
        a = D[
            (D.group.isin(["uncertainty", "uncertainty_k8"]))
            & (D.network == net)
            & (D.ground_k == k)
            & (D.policy == "Kerbside")
            & np.isclose(D.road_budget, 0.6)
            & (D.total_change_pct < 0)
        ]
        summary.append(
            {
                "ground_k": k,
                "network": net,
                "beneficial_cases": len(a),
                "any_zone_increase": int((a.max_zone_change_pct > 1e-6).sum()),
                "zone_above_0_5pct": int((a.max_zone_change_pct > 0.5).sum()),
                "zone_above_1pct": int((a.max_zone_change_pct > 1).sum()),
                "zone_above_30s": int((a.max_zone_delay_seconds > 30).sum()),
                "max_zone_delay_median_s": float(a.max_zone_delay_seconds.median()),
                "max_zone_delay_p90_s": float(a.max_zone_delay_seconds.quantile(0.9)),
                "max_zone_delay_max_s": float(a.max_zone_delay_seconds.max()),
                "max_od_delay_median_s": float(a.max_od_delay_seconds.median()),
                "max_od_delay_max_s": float(a.max_od_delay_seconds.max()),
                "od_above_30s_mean_share_pct": float(
                    a.conventional_od_share_above_30s_pct.mean()
                ),
            }
        )
pd.DataFrame(summary).to_csv(out / "burden_magnitude_summary.csv", index=False)


def select_option(a, column):
    best = a[column].astype(float).min()
    tied = a[a[column].astype(float) <= best + 1e-8].copy()
    tied["_budget"] = np.where(tied.policy == "Road only", 0, tied.road_budget)
    return tied.sort_values(["_budget", "id"]).iloc[0]


selections = []
for (k, net, ctx), a in D[D.group.isin(["uncertainty", "uncertainty_k8"])].groupby(
    ["ground_k", "network", "context"]
):
    a = a[a.policy.isin(["Road only", "Kerbside"])].copy()
    for tol in [0, 1, 5, 10]:
        allowed = a[a.max_zone_change_pct <= tol + 1e-6]
        physical = select_option(allowed, "mean_time")
        inclusive = select_option(allowed, "inclusive_change_min")
        selections.append(
            {
                "ground_k": int(k),
                "network": net,
                "context": ctx,
                "tolerance_pct": tol,
                "physical_id": physical.id,
                "inclusive_id": inclusive.id,
                "choice_changed": physical.id != inclusive.id,
                "physical_retains_flight": physical.policy != "Road only",
                "inclusive_retains_flight": inclusive.policy != "Road only",
                "inclusive_selected_budget": float(inclusive.road_budget)
                if inclusive.policy != "Road only"
                else 0,
                "inclusive_change_min": float(inclusive.inclusive_change_min),
                "physical_selected_inclusive_change_min": float(physical.inclusive_change_min),
            }
        )
P = pd.DataFrame(selections)
P.to_csv(out / "inclusive_decisions.csv", index=False)
P.groupby(["ground_k", "network", "tolerance_pct"]).agg(
    contexts=("context", "size"),
    physical_flight=("physical_retains_flight", "sum"),
    inclusive_flight=("inclusive_retains_flight", "sum"),
    changed=("choice_changed", "sum"),
    inclusive_change_min_mean=("inclusive_change_min", "mean"),
).reset_index().to_csv(out / "inclusive_decision_summary.csv", index=False)
assert len(D) == 5332
