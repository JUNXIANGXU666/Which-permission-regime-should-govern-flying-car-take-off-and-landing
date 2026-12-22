"""Common measures and the demand search for the spare-capacity comparison."""

import json
import os
from functools import lru_cache
from pathlib import Path

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import numpy as np
from assignment import Assignment, load_grid, load_sioux, pick_sites

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "work"
X = R / "experiments"
D = R / "comparisons"
C = R / "intermediate"
nets = ["grid", "sioux"]
ns = {"grid": 25, "sioux": 24}
B = [0.05, 0.10, 0.20, 0.40, 0.60]
T = [5, 10, 30, 60]


def atom(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp" + str(os.getpid()))
    tmp.write_text(
        json.dumps(content, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()),
        encoding="utf8",
    )
    os.replace(tmp, path)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(s="main"):
    with (X / s / "results.jsonl").open(encoding="utf8") as fp:
        for l in fp:
            yield json.loads(l)


@lru_cache(None)
def model(n, s, k=4, nest=False):
    net = load_grid() if n == "grid" else load_sioux()
    if nest:
        L = [
            {tuple(pair) for pair in pairs} for pairs in read(X / f"nested_catalogue_{n}.json")
        ]
        a = Assignment(net, pick_sites(net, s), ground_k=k, air_k=k, air_catalogue=L)
    else:
        a = Assignment(net, pick_sites(net, s), ground_k=k, air_k=k)
    return a


def comp(a, raw, base, cap=None, phi=0, ao=None, ng=None, custom=None):
    """Compare an assignment with its matched road-only case and recover OD times."""
    x = np.array(raw["state"])
    E = a.E
    d = raw["demand_scale"] * a.net.demand
    tau = raw["occupation_seconds"]
    sc = np.full(a.S, raw["air_capacity"] / a.S, dtype=float)
    if tau:
        sc = np.minimum(sc, np.asarray(raw["road_budget"]) * 3600 / tau)
    rho = np.where(sc <= 1e-8, 0, x[E:] / np.maximum(sc, 1.0e-14))
    wait = 30 / np.maximum(sc, 1.0e-14) * rho / np.maximum(1 - rho, 1.0e-10) + (
        30 / ng if ng else 0
    )
    wait[sc <= 1e-8] = 1.0e5
    A = a.Ao if ao is None else ao
    omm = A @ x[E:] * tau / 3600
    omw = A @ (phi * (1 - (1 - rho) * np.exp(rho)))
    tt = np.array(raw["link_time"])
    road = a.A.T @ tt
    air = a.is_air * (raw["overhead_min"] + np.asarray(a.air_dist) * 60 / raw["cruise_kmh"])
    w = a.B.T @ wait
    v = road + air + w
    c = v + a.is_air * raw["flight_penalty"]
    p = raw["capable"] if cap is None else cap
    f, g, pg, pa = a.split(c, d, p if np.ndim(p) == 0 else p[:, None], raw["theta"])
    oi = np.sum(pg * np.where(a.valid, v[a.idx], 0), axis=1)
    op = a.B @ f
    F = f[a.is_air].sum()
    H = max(F, 1e-20)
    if raw["status"] == "converged":
        assert abs(f @ v / d.sum() - raw["mean_time"]) < 1.0e-6, (
            f @ v / d.sum(),
            raw["mean_time"],
        )
    if custom is not None:
        bo = np.array(custom)
        orig = np.array([i for i, j in a.net.od])
        u = d * (1 - p)
        z = {str(i): np.average(oi[orig == i], weights=u[orig == i]) for i in a.net.nodes}
        zb = {str(i): np.average(bo[orig == i], weights=u[orig == i]) for i in a.net.nodes}
        cb = np.average(bo, weights=u)
    else:
        z = raw["zone_conventional_time"]
        zb = base["zone_conventional_time"]
        cb = base["conventional_mean"]
    zz = {i: 100 * (z[i] / zb[i] - 1) for i in z}
    vc = np.array(raw["link_volume"]) / a.net.capacity
    fastest = np.min(np.where(a.valid & a.is_air[a.idx], v[a.idx], np.inf), axis=1)
    L = dict(
        mean=raw["mean_time"],
        base=base["mean_time"],
        sy=100 * (raw["mean_time"] / base["mean_time"] - 1),
        cv=100 * (raw["conventional_mean"] / cb - 1),
        z=max(zz.values()),
        zs=max(60 * (z[i] - zb[i]) for i in z),
        zone=max(zz, key=zz.get),
        nz=sum(t > 1e-6 for t in zz.values()),
        fl=100 * F / d.sum(),
        util=rho.mean(),
        wait=op @ wait / max(op.sum(), 1.0e-20),
        occ=100 * (omm + omw).mean(),
        mov=100 * omm.mean(),
        que=100 * omw.mean(),
        maxocc=max(omm + omw),
        maxu=max(rho),
        med=np.median(vc),
        p95=np.quantile(vc, 0.95),
        mx=max(vc),
        res=raw["residual"],
        de=raw["demand_error"],
        me=raw["movement_error"],
        status=raw["status"],
        acc=road[a.is_air] @ f[a.is_air] / H,
        wait2=w[a.is_air] @ f[a.is_air] / H,
        air=air @ f / H,
        nflight=a.is_air.sum() / len(d),
        slow=100 * f[a.is_air & (v > fastest[a.od_idx] + 1e-8)].sum() / H,
    )
    return L, oi


def opt(q):
    return (
        q["policy"],
        q["params"].get("occupation_seconds", 0),
        q["params"].get("road_budget", 0.6),
    )


def cut(q):
    return {k: q[k] for k in ["network", "sites", "params", "policy", "id"]}


def reference(n, m):
    return {opt(q): q for q in rows() if q["context"] == f"{n}_{m}_0.1_1440"}


if __name__ == "__main__":
    # Find the largest multiplier keeping the road-only volume/capacity ratio at or below 0.90.
    for n in nets:
        file = D / ("E1_" + n + ".json")
        if file.exists():
            continue
        a = model(n, 6)
        scan = {}

        def probe(i, n=n, a=a, scan=scan):
            if i not in scan:
                mult = i / 100
                if i in [70, 100, 130]:
                    x = reference(n, int(mult) if i == 100 else mult)[("Road only", 0, 0.6)][
                        "result"
                    ]
                else:
                    x = a.solve(demand_scale=mult, capable=0)
                assert x["status"] == "converged"
                scan[i] = x
            return max(np.array(scan[i]["link_volume"]) / a.net.capacity)

        lo = 10 if probe(10) <= 0.9 else 1
        hi = 141
        assert probe(lo) <= 0.9
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if probe(mid) <= 0.9:
                lo = mid
            else:
                hi = mid
        print(n, lo, probe(lo), probe(hi) if hi <= 140 else "-", flush=True)
        b = scan[lo]
        tests = []
        for k, q in reference(n, 1).items():
            a1 = model(n, q["sites"])
            params = dict(q["params"], demand_scale=lo / 100)
            if k[0] == "Road only":
                y = b
            elif lo in (70, 100, 130):
                y = reference(n, lo / 100 if lo != 100 else 1)[k]["result"]
            else:
                y = a1.solve(**params)
            assert y["status"] == "converged"
            L, oi = comp(a1, y, b)
            tests.append(dict(pol=k[0], tau=k[1], b=k[2], **L))
        assert len(tests) == 27
        atom(
            file,
            dict(
                n=n, m=lo / 100, baseline=b, scan={str(i): probe(i) for i in scan}, tests=tests
            ),
        )
        print("E1", n, "done", flush=True)
