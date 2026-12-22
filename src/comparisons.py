"""Run the occupation scan, on-road waiting, group service, delay and spatial comparisons."""

import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from core import (
    B,
    C,
    D,
    T,
    atom,
    comp,
    cut,
    model,
    nets,
    ns,
    opt,
    read,
    reference,
    rows,
)
from scipy.optimize import least_squares


def assign(a, params, cap=None, ao=None, phi=0, queue=False, ng=None, seed=None):
    E = a.E
    S = a.S
    net = a.net
    A = a.Ao if ao is None else ao
    param = dict(
        demand_scale=1,
        capable=0.1,
        occupation_seconds=0,
        air_capacity=1440,
        road_budget=0.6,
        theta=0.25,
        flight_penalty=5,
        cruise_kmh=120,
        overhead_min=4,
        bpr_alpha=0.15,
        bpr_power=4,
    )
    param.update(params)
    s = param["demand_scale"]
    d = s * net.demand
    p = param["capable"] if cap is None else np.asarray(cap)[:, None]
    tau = param["occupation_seconds"]
    theta = param["theta"]
    sc = np.full(S, param["air_capacity"] / S)
    if tau:
        sc = np.minimum(sc, np.asarray(param["road_budget"]) * 3600 / tau)
    act = sc > 1e-8
    safe = np.where(act, sc, 1)
    scale = np.r_[net.capacity, safe]
    extra = a.is_air * (
        param["overhead_min"]
        + np.array(a.air_dist) * 60 / param["cruise_kmh"]
        + param["flight_penalty"]
    )
    I = np.eye(E + S)
    mt = a.M.T.tocsr()
    if not hasattr(a, "group"):
        from scipy.sparse import csr_matrix

        a.group = csr_matrix(
            (np.ones(a.R), (a.od_idx, np.arange(a.R))), shape=(len(net.od), a.R)
        )

    def assess(z, jac=False, full=False):
        x = z * scale
        v = x[:E]
        l = x[E:] * act
        rho = l / safe
        w = (
            30 / safe * rho / np.maximum(1 - rho, 1e-6)
            + 20000 * np.maximum(rho - 1, 0)
            + (30 / ng if ng else 0.0)
        )
        w[~act] = 1.0e5
        rr = np.minimum(rho, 1)
        om = A @ (l * (tau / 3600) + phi * (1 - (1 - rr) * np.exp(rr)))
        h = np.maximum(1 - om, 1e-6)
        ce = net.capacity * h
        V = v / ce
        if queue:
            G = np.maximum(1, l / ng) if ng else np.ones(S)
            u = (A**2) @ (G * l) * tau**2 / 7200
            den = np.maximum(1 - np.minimum(V, 1) * h, 1e-14)
            d1 = u / den
            sr = np.sqrt((V - 1) ** 2 + 4 * V / ce)
            d2 = 900 * (V - 1 + sr)
            tt = net.free_time + (d1 + d2) / 60
        else:
            tt = net.free_time * (1 + 0.15 * V**4)
            d1 = np.zeros(E)
        cost = mt @ np.r_[tt, w] + extra
        f, g, pg, pa = a.split(cost, d, p, theta)
        y = a.M @ f
        res = y / scale - z
        if full:
            return res, tt, w, om, rho, cost, f, g, pg, y, d1
        if not jac:
            return res
        dom = A * ((tau / 3600 + phi * rr * np.exp(rr) / safe) * act)[None, :]
        if queue:
            du = (A**2) * (tau**2 / 7200 * (np.where(G > 1, 2 * G, 1) * act))[None, :]
            dv1 = np.where(V < 1, u / den**2 / net.capacity, 0)
            dl1 = du / den[:, None] - np.where(V >= 1, u / den**2, 0)[:, None] * dom
            grad = 900 * (1 + (V - 1 + 2 / ce) / sr)
            dv = (dv1 + grad / ce) / 60
            dl = (dl1 + ((grad + 1800 / (ce * sr)) * V / h)[:, None] * dom) / 60
        else:
            dv = 0.6 * net.free_time * V**3 / ce
            dl = (0.6 * net.free_time * V**4 / h)[:, None] * dom
        dw = 30 / safe**2 / np.maximum(1 - rho, 1e-6) ** 2 * act
        jac0 = np.diag(np.r_[dv, dw])
        jac0[:E, E:] = dl
        # Each user class normalises its own itinerary probabilities.
        gain = (a.M @ mt.multiply(f[:, None])).toarray()
        for prob, wt in [(pg, 1 - p), (pa, p)]:
            q = (a.group @ mt.multiply(prob[a.valid][:, None])).toarray()
            gain -= q.T @ (q * (d[:, None] * wt))
        return -theta * (gain @ jac0) * scale[None, :] / scale[:, None] - I

    init = a.split(a.A.T @ net.free_time + extra, d, p, theta)[0]
    upper = np.r_[np.full(E, np.inf), np.full(S, 1 - 1e-9)]
    zz = np.r_[a.A @ init, np.minimum(a.B @ init, sc * 0.5)] / scale
    for retry in range(4):
        z = zz.copy() if seed is None or retry else np.clip(seed, 0, upper)
        for j in range(500 if seed is None or retry else 1):
            u = assess(z)
            if np.max(abs(u)) < 1e-10:
                break
            if seed is None or retry:
                z += u * (0.03 if j <= 100 else 0.015) * 0.5**retry
        if np.max(abs(assess(z))) >= 1.0e-10:
            sol = least_squares(
                assess,
                np.clip(z, 1e-10, upper - 1e-10),
                jac=lambda z: assess(z, True),
                bounds=(np.zeros(E + S), upper),
                ftol=1e-12,
                gtol=1e-12,
                xtol=1e-12,
                max_nfev=300,
            )
            z = sol.x
        res, tt, w, om, rho, cost, f, g, pg, y, d1 = assess(z, full=True)
        err = np.max(np.abs(res))
        if err < 1e-7 and max(om) < 1 and max(rho) < 1:
            break
    ok = err < 1e-7 and max(om) < 1 and max(rho) < 1
    travel = cost - a.is_air * param["flight_penalty"]
    od = (pg * np.where(a.valid, travel[a.idx], 0)).sum(axis=1)
    orig = np.array([i for i, j in net.od])
    weight = d if cap is None else d * (1 - cap)
    zone = {str(i): np.average(od[orig == i], weights=weight[orig == i]) for i in net.nodes}
    return dict(
        **param,
        state=z * scale,
        link_time=tt,
        link_volume=y[:E],
        site_operations=y[E:],
        mean_time=f @ travel / d.sum(),
        conventional_mean=g @ travel / g.sum(),
        zone_conventional_time=zone,
        residual=err,
        demand_error=abs(f.sum() - d.sum()),
        movement_error=abs(y[E:].sum() - 2 * f[a.is_air].sum()),
        status="converged" if ok else "failed",
        retry=retry,
        norm=z,
        d1=d1[om > 1.0e-14].mean() if any(om > 1.0e-14) else 0,
    )


def make(n, m, pol, tau=0, b=0.6):
    return dict(
        network=n,
        sites={"Road only": 6, "Designated": 6, "Off-street": 12, "Kerbside": ns[n]}[pol],
        policy=pol,
        params=dict(
            capable=0 if pol == "Road only" else 0.1,
            demand_scale=m,
            occupation_seconds=tau,
            road_budget=b,
        ),
    )


def nonuniform(a, how):
    net = a.net
    d = net.demand
    if how == "long":
        order = sorted(
            range(len(d)),
            key=lambda i: -np.linalg.norm(net.xy[net.od[i][0]] - net.xy[net.od[i][1]]),
        )
        seq = [[i] for i in order]
    else:
        w = {i: sum(dd for (u, v), dd in zip(net.od, d) if i in (u, v)) for i in net.nodes}
        seq = [
            [i for i, (u, v) in enumerate(net.od) if u == j]
            for j in sorted(net.nodes, key=lambda i: (-round(w[i], 9), i))
        ]
    left = 0.5 * d.sum()
    p = np.zeros(len(d))
    for ids in seq:
        flow = d[ids].sum()
        p[ids] = 0.2 * min(1, max(0, left) / flow)
        left -= flow
    assert abs(p @ d / d.sum() - 0.1) < 1.0e-12
    return p


def run(job):
    key, group, n, m, optlist, meta = job
    file = C / "cases" / f"{key}.json"
    if file.exists():
        return key
    e1 = read(D / f"E1_{n}.json")
    ms = e1["m"]
    if group == "E8":
        b = meta["base"]
        ctx = key[3:]
        a = model(n, ns[n])
        ao = np.zeros_like(a.Ao)
        vol = b["link_volume"]
        for j, node in enumerate(a.sites):
            i = min(
                (i for i, (u, v) in enumerate(a.net.edges) if v == node),
                key=lambda i: (-vol[i], a.net.edges[i][0], i),
            )
            ao[i, j] = 1
        extra = dict(ao=ao)
    else:
        F = reference(n, m) if m != ms else {}
        b = e1["baseline"] if m == ms else F["Road only", 0, 0.6]["result"]
        extra = {}
        if group == "E7":
            p = nonuniform(model(n, 6), meta["dist"])
            extra = dict(cap=p)
            _, bo = comp(model(n, 6), b, b)
        if group == "E3":
            extra = dict(phi=meta["phi"])
        if group in ["E4b", "E5"]:
            extra = dict(queue=True, ng=meta.get("ng"))
        if group == "E5":
            b = read(C / "cases" / f"E4b_{n}_{m}.json")["base"]
    out = []
    for q in optlist:
        pol, tau, bud = opt(q)
        a = model(n, q["sites"])
        pre = None
        raw = None
        if group == "E2":
            if (pol, tau, bud) in F:
                raw = F[pol, tau, bud]["result"]
            elif m == ms:
                pre = next(
                    (z for z in e1["tests"] if (z["pol"], z["tau"], z["b"]) == (pol, tau, bud)),
                    None,
                )
            if tau == 0 and m != ms:
                raw = next(
                    row["result"]
                    for row in rows()
                    if row["group"] == "matched_sites"
                    and row["network"] == n
                    and row["sites"] == q["sites"]
                    and row["params"]["occupation_seconds"] == 0
                    and row["params"]["demand_scale"] == m
                )
        if pre is None:
            if raw is None:
                raw = assign(a, q["params"], **extra)
            if pol == "Road only":
                b = raw
            pre, _ = comp(
                a,
                raw,
                b,
                custom=bo if group == "E7" else None,
                **{k: v for k, v in extra.items() if k != "queue"},
            )
            pre.update(d1=raw.get("d1", 0), retry=raw.get("retry", 0))
        item = dict(pre, pol=pol, tau=tau, b=bud, n=n, m=m)
        if group != "E8":
            item.update(meta)
        else:
            item["ctx"] = ctx
        out.append(item)
    atom(file, dict(out=out, base=(b if group == "E4b" else None)))
    return key


def design(groups):
    jobs = []
    for n in nets:
        ms = read(D / f"E1_{n}.json")["m"]
        for m in [ms, 0.7, 1, 1.3]:
            opt0 = [
                ("Road only", 0, 0.6),
                ("Designated", 0, 0.6),
                ("Off-street", 3, 0.6),
                ("Kerbside", 5, 0.6),
                ("Kerbside", 30, 0.6),
                ("Kerbside", 30, 0.1),
            ]

            def add(g, id, options, *, n=n, m=m, **extra):
                if g in groups:
                    jobs.append(
                        (f"{g}_{n}_{m}" + id, g, n, m, [make(n, m, *x) for x in options], extra)
                    )

            if m != 1.3:
                add("E4b", "", opt0)
            if m in [ms, 1]:
                for phi in [0.25, 0.5, 1]:
                    add("E3", f"_{phi}", opt0[2:] + [("Kerbside", 5, 0.1)], phi=phi)
                for ng in [12, 6, 3, 1]:
                    add("E5", f"_{ng}", opt0[3:5], ng=ng)
            if m != ms:
                for how in ["long", "origin"]:
                    for i, t in enumerate(T):
                        add(
                            "E7",
                            f"_{how}_{t}",
                            (opt0[1:3] if i == 0 else []) + [("Kerbside", t, b) for b in B],
                            dist=how,
                        )
            for pol in ["Kerbside", "Off-street"]:
                for t in range(0, 61, 10):
                    add(
                        "E2",
                        f"_{pol}_{t}",
                        [(pol, tt, 0.6) for tt in range(t, min(61, t + 10))],
                    )
    if "E8" in groups:
        sets = defaultdict(list)
        for q in rows():
            if q["group"] == "uncertainty":
                sets[q["context"]].append(q)
        for ctx, L in sets.items():
            b = next(z["result"] for z in L if z["policy"] == "Road only")
            jobs.append(
                (
                    "E8_" + ctx,
                    "E8",
                    L[0]["network"],
                    b["demand_scale"],
                    [cut(z) for z in L if z["policy"] == "Kerbside"],
                    {"base": b},
                )
            )
    return jobs


def collect(g):
    out = [z for path in sorted((C / "cases").glob(g + "_*.json")) for z in read(path)["out"]]
    atom(D / (g + ".json"), out)
    print(
        g,
        len(out),
        sum(z["status"] != "converged" for z in out),
        max(z["res"] for z in out),
        flush=True,
    )
    return out


def execute(pool, L):
    jobs = [j for j in L if not (C / "cases" / f"{j[0]}.json").exists()]
    for i, k in enumerate(pool.map(run, jobs)):
        if i % 15 == 0:
            print(i + 1, len(jobs), k, time.ctime(), flush=True)


if __name__ == "__main__":
    (C / "cases").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for g in ["E4b", "E5", "E3", "E7", "E8", "E2"]:
            if len(sys.argv) > 1 and g not in sys.argv[1:]:
                continue
            execute(pool, design([g]))
            a = collect(g)
            if g == "E2":
                for t in range(70, 601, 10):
                    L = [
                        (
                            f"E2_{z['n']}_{z['m']}_{z['pol']}_{t}",
                            "E2",
                            z["n"],
                            z["m"],
                            [make(z["n"], z["m"], z["pol"], t)],
                            {},
                        )
                        for z in a
                        if z["tau"] == t - 10
                        and z["sy"] < 0
                        and not any(
                            v["n"] == z["n"]
                            and v["m"] == z["m"]
                            and v["pol"] == z["pol"]
                            and v["sy"] >= 0
                            for v in a
                        )
                    ]
                    if not L:
                        break
                    execute(pool, L)
                    a = collect(g)
