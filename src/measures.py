"""Measure the components of flight time, OD burdens and single-approach queue delay."""

import itertools
from collections import Counter, defaultdict

import numpy as np
from core import C, D, atom, comp, model, nets, ns, reference, rows
from queue_model import closure_intervals, queue_profile


def single():
    out = []
    for h, t in itertools.product([0.3, 0.6, 0.9, 1.2, 1.67], [10, 30, 60, 120, 360]):
        stat = 27 * h**4 * (0.9**-4 - 1)

        def dd(I, h=h):
            return queue_profile([1200 * h], 1200, I)["mean_delay_seconds"][0]

        dyn = dd(closure_intervals(1, t)) - dd([])
        if h <= 0.6:
            assert abs(dyn - 0.1 * t / (2 * (1 - h))) < 1e-9
        out.append(
            dict(
                h=h,
                t=t,
                s=stat,
                d=dyn,
                ratio=stat / dyn,
                pct=100 * abs(stat - dyn) / (180 + 27 * (h / 0.9) ** 4),
            )
        )
    atom(D / "E4a.json", out)


def compat():
    import networkx as nx

    a0 = []
    Z = []
    A = []
    for n in nets:
        for m in [0.7, 1, 1.3]:
            oldset = reference(n, m)
            b = oldset["Road only", 0, 0.6]["result"]
            a = model(n, 6)
            _, bo = comp(a, b, b)
            for key, x in oldset.items():
                a = model(n, x["sites"])
                raw = x["result"]
                Q, _ = comp(a, raw, b)
                a0.append(dict(n=n, m=m, pol=key[0], tau=key[1], b=key[2], **Q))
        b = reference(n, 1)["Road only", 0, 0.6]["result"]
        for nest, source in [(False, "main"), (True, "retained")]:
            for x in rows(source):
                y = x["result"]
                if (
                    x["network"] != n
                    or y["demand_scale"] != 1
                    or y["occupation_seconds"] != 0
                    or y["capable"] != 0.1
                    or y["road_budget"] != 0.6
                ):
                    continue
                if x.get("budget_type") == "city":
                    continue
                if x["group"] not in ["matched_sites", "nested_matched"]:
                    continue
                a = model(n, x["sites"], nest=nest)
                Q, _ = comp(a, y, b)
                Z.append(
                    dict(
                        n=n,
                        sites=x["sites"],
                        union=nest,
                        **Q,
                        total=Q["air"] + Q["wait2"] + Q["acc"],
                    )
                )
        net = model(n, 6).net
        G = nx.DiGraph()
        for (u, v), t in zip(net.edges, net.free_time):
            G.add_edge(u, v, weight=float(t))
        L = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
        from itertools import islice

        eq = Counter()
        for i, j in net.od:
            z = [
                nx.path_weight(G, q, "weight")
                for q in islice(nx.shortest_simple_paths(G, i, j, weight="weight"), 9)
            ]
            if len(z) > 8 and z[3] == z[8]:
                eq["road"] += 1
        for cnt in [6, 12, ns[n]]:
            a = model(n, cnt)
            st = a.sites
            pairs = [
                (s, t, 4 + 0.5 * np.linalg.norm(net.xy[s] - net.xy[t]))
                for s in st
                for t in st
                if s != t and np.linalg.norm(net.xy[s] - net.xy[t]) >= 2
            ]
            for i, j in net.od:
                z = sorted(L[i][s] + v + L[t][j] for s, t, v in pairs)
                if z[3] == z[8]:
                    eq[f"fly{cnt}"] += 1
                if z[3] == z[4]:
                    eq[f"tie{cnt}"] += 1
        A.append((n, eq))
    assert len(Z) == 12 and len(a0) == 162
    atom(D / "E11.json", Z)
    atom(D / "base.json", a0)
    atom(C / "ties.json", A)
    print(A, flush=True)


def od():
    out = []
    for k, folder in [(4, "main"), (8, "eight_itineraries")]:
        grp = defaultdict(list)
        for q in rows(folder):
            if q["group"].startswith("uncertainty") and q["policy"] in [
                "Road only",
                "Kerbside",
            ]:
                grp[q["context"]].append(q)
        assert len(grp) == 256
        for ctx, ls in grp.items():
            n = ls[0]["network"]
            b = next(z["result"] for z in ls if z["policy"] == "Road only")
            _, bo = comp(model(n, 6, k), b, b)
            for q in ls:
                a = model(n, q["sites"], k)
                raw = q["result"]
                p, oi = comp(a, raw, b)
                p["od"] = 100 * max(oi / bo - 1)
                p.update(
                    n=n,
                    ctx=ctx,
                    k=k,
                    b=(0 if q["policy"] == "Road only" else raw["road_budget"]),
                    tau=raw["occupation_seconds"],
                )
                out.append(p)
        print("od", k, len(out), flush=True)
    atom(D / "E9E10.json", out)


if __name__ == "__main__":
    if not (D / "E4a.json").exists():
        single()
    if not (D / "E11.json").exists():
        compat()
    if not (D / "E9E10.json").exists():
        od()
