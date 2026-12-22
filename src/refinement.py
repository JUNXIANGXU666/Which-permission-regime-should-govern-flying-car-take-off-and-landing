"""Refine solutions for waiting, closure groups and concentrated road occupation."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from comparisons import design
from core import C, D, atom, comp, model, read, reference
from solver import assign


# Check feasibility after bounded least squares near a capacity constraint.
def refine(job):
    key, group, n, m, opts, meta = job
    rows0 = read(C / "cases" / f"{key}.json")["out"]
    new = []
    if group == "E8":
        base = meta["base"]
    elif group == "E5":
        base = read(C / "cases" / f"E4b_{n}_{m}.json")["base"]
    elif m == 1:
        base = reference(n, 1)["Road only", 0, 0.6]["result"]
    else:
        base = read(D / f"E1_{n}.json")["baseline"]
    for o, q in zip(rows0, opts):
        if group != "E3" and o["status"] == "converged":
            new.append(o)
            continue
        a = model(n, q["sites"])
        pr = q["params"]
        if group == "E8":
            A = np.zeros_like(a.Ao)
            for j, node in enumerate(a.sites):
                i = min(
                    (i for i, (u, v) in enumerate(a.net.edges) if v == node),
                    key=lambda i: (-base["link_volume"][i], a.net.edges[i][0], i),
                )
                A[i, j] = 1
            kw = {"ao": A}
        elif group == "E5":
            kw = {"ng": meta["ng"], "queue": True}
        else:
            kw = {"phi": meta["phi"]}
        y = assign(a, pr, **kw)
        L, _ = comp(a, y, base, **{k: v for k, v in kw.items() if k != "queue"})
        new.append(dict(o, **L, d1=y["d1"], retry=y["retry"]))
    return new


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        for g in ["E5", "E8", "E3"]:
            a = read(D / f"{g}.json")
            old = C / (g + "_initial.json")
            if not old.exists():
                atom(old, a)
            tasks = [
                j
                for j in design([g])
                if g == "E3"
                or any(
                    v["status"] != "converged"
                    for v in read(C / "cases" / (j[0] + ".json"))["out"]
                )
            ]
            h = [z for z in pool.map(refine, tasks)]
            for j, ll in zip(tasks, h):
                atom(C / ("adjusted_" + j[0] + ".json"), ll)
            a = [
                z
                for p in sorted((C / "cases").glob(g + "_*.json"))
                for z in (
                    read(C / ("adjusted_" + p.name))
                    if (C / ("adjusted_" + p.name)).exists()
                    else read(p)["out"]
                )
            ]
            atom(D / (g + ".json"), a)
            print(
                g,
                len(a),
                sum(z["status"] != "converged" for z in a),
                max(z["res"] for z in a),
                flush=True,
            )
