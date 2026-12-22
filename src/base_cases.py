"""Solve the five sets of network assignments from the released scenario specifications."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from core import ROOT, Assignment, X, atom, model, nets, ns, pick_sites


def scenarios(name):
    with (ROOT / "design" / (name + ".jsonl")).open(encoding="utf8") as f:
        yield from (json.loads(line) for line in f)


def catalogue(n):
    net = model(n, 6).net
    pairs = [set() for _ in net.od]
    for count in [6, 12, ns[n]]:
        a = model(n, count)
        for g, (start, end) in enumerate(a.offsets):
            pairs[g].update(a.route_paths[i][1] for i in range(start, end) if a.is_air[i])
    atom(X / f"nested_catalogue_{n}.json", [[list(pair) for pair in sorted(p)] for p in pairs])


@lru_cache(None)
def distance_model(n, sites, km):
    net = model(n, 6).net
    return Assignment(net, pick_sites(net, sites), ground_k=4, air_k=4, min_flight_km=km)


def execute(row):
    n = row["network"]
    if "min_flight_km" in row:
        a = distance_model(n, row["sites"], row["min_flight_km"])
    else:
        a = model(n, row["sites"], row["ground_k"], row["group"].startswith("nested_"))
    result = a.solve(**row["params"])
    if result["status"] != "converged" and "min_flight_km" not in row:
        result = a.solve(**row["params"], maxiter=4000, tol=1e-7)
    if result["status"] != "converged":
        raise RuntimeError(f"No converged assignment for {row['id']}")
    return dict(row, result=result)


def run():
    for n in nets:
        catalogue(n)
    for name in ["main", "city_budget", "eight_itineraries", "retained", "distance_duration"]:
        folder = X / name
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "results.jsonl"
        done = set()
        if saved.exists():
            with saved.open(encoding="utf8") as h:
                for line in h:
                    done.add(json.loads(line)["id"])
        cases = list(scenarios(name))
        expected = {c["id"] for c in cases}
        if not done.issubset(expected) or len(expected) != len(cases):
            raise ValueError("Incompatible or duplicate scenario identifiers")
        print(name, len(cases) - len(done), "assignments remaining", flush=True)
        with (
            saved.open("a", encoding="utf8", buffering=1) as handle,
            ProcessPoolExecutor(max_workers=4) as pool,
        ):
            for rec in pool.map(execute, [c for c in cases if c["id"] not in done]):
                handle.write(json.dumps(rec, allow_nan=False) + "\n")
                done.add(rec["id"])
        assert done == expected
        atom(folder / "completion.json", {"all_present": True, "failed_ids": []})


if __name__ == "__main__":
    run()
