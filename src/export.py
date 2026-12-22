"""Write the same aggregate columns as in the reference results."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "work"


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def export(target, records):
    rows = list(records)
    with (ROOT / "results" / target).open(encoding="utf8", newline="") as ref:
        reader = csv.reader(ref)
        fields = next(reader)
        expected = sum(1 for _ in reader)
    if len(rows) != expected:
        raise ValueError(f"{target} has {len(rows)} rows. Expected {expected}")
    file = RUN / "results" / target
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def assignments():
    for name in ("main", "eight_itineraries", "city_budget", "retained", "distance_duration"):
        with (RUN / "experiments" / name / "results.jsonl").open(encoding="utf8") as f:
            for line in f:
                q = json.loads(line)
                yield {
                    **q["result"],
                    **q,
                    "design": name,
                    **{
                        k: q.get(k, "")
                        for k in ("context", "policy", "budget_type", "min_flight_km")
                    },
                }


def network():
    export("network/assignments.csv", assignments())
    design = load(ROOT / "design/field_names.json")
    fields = design["columns"]

    def data(name):
        return load(RUN / "comparisons" / (name + ".json"))

    for stem, target in design["files"].items():
        if stem == "E1":
            rows = []
            for n in ("grid", "sioux"):
                rq = data("E1_" + n)
                rows.extend(dict(q, n=n, m=rq["m"]) for q in rq["tests"])
        else:
            rows = data(stem)
        if not all(q["status"] == "converged" for q in rows):
            raise RuntimeError("Unconverged assignment in " + target)
        export(
            "network/" + target + ".csv",
            ({v: q[k] for k, v in fields.items() if k in q} for q in rows),
        )
    export(
        "network/point_queue.csv",
        (
            dict(
                volume_capacity=x["h"],
                closure_s=x["t"],
                static_increment_s=x["s"],
                dynamic_increment_s=x["d"],
                ratio=x["ratio"],
                difference_pct_of_bpr_time=x["pct"],
            )
            for x in data("E4a")
        ),
    )
    export(
        "network/crossings.csv",
        (
            dict(
                network=x["n"],
                demand_scale=x["m"],
                policy=x["p"],
                crossing_s=x["t"],
                median_vc=x["med"],
                maximum_vc=x["mx"],
            )
            for x in data("stats")["threshold"]
        ),
    )
    for name in (
        "k8_decision_summary",
        "policy_selection",
        "nested_itinerary_sensitivity",
        "k8_decisions_by_context",
        "burden_magnitude_summary",
        "inclusive_decision_summary",
        "targeted_sensitivity",
        "case_diagnostics",
        "nominal_flight_od_distance",
    ):
        export("network/" + name + ".csv", table(RUN / "outputs/analysis" / (name + ".csv")))


def cities():
    for name in (
        "capacity_envelopes",
        "paired_near_threshold",
        "temporal_transfer",
        "queue_summary",
        "clustering_summary",
    ):
        export("cities/" + name + ".csv", table(RUN / "city/analysis" / (name + ".csv")))


if __name__ == "__main__":
    {"network": network, "cities": cities}[sys.argv[1]]()
