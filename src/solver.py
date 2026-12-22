"""Bounded assignment with a continuation option for steep responses."""

import numpy as np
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
        h = np.maximum(1 - om, 0.02)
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
    for retry in range(4 if seed is None else 1):
        z = zz.copy() if seed is None or retry else np.clip(seed, 0, upper)
        for j in range(500 if seed is None or retry else 1):
            u = assess(z)
            if np.max(abs(u)) < 1e-10:
                break
            if seed is None or retry:
                z += u * (0.03 if j <= 100 else 0.015) * 0.5**retry
        if seed is not None:
            for it in range(16):
                u = assess(z)
                if np.max(abs(u)) < 2.0e-13:
                    break
                step = np.linalg.solve(assess(z, True), -u)
                f0 = u @ u
                for r0 in range(16):
                    znew = np.clip(z + step * (0.5**r0), 0, upper)
                    unew = assess(znew)
                    if unew @ unew < f0:
                        break
                else:
                    break
                z = znew
        if np.max(abs(assess(z))) >= 1.0e-10:
            sol = least_squares(
                assess,
                np.clip(z, 1e-10, upper - 1e-10),
                jac=lambda z: assess(z, True),
                bounds=(np.zeros(E + S), upper),
                ftol=1e-14,
                gtol=1e-15,
                xtol=1e-14,
                max_nfev=300,
            )
            z = sol.x
        if np.max(abs(assess(z))) < 1e-4:
            for i in range(4):
                u = assess(z)
                if max(abs(u)) < 1e-13:
                    break
                zn = np.clip(z - np.linalg.solve(assess(z, True), u), 0, upper)
                if max(abs(assess(zn))) >= max(abs(u)):
                    break
                z = zn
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
