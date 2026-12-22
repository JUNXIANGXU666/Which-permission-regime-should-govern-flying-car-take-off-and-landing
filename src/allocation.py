"""Distribute a total budget of 3.6 across sites using three starting allocations."""

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from core import C, D, atom, comp, model, nets, ns, read, reference, rows
from scipy.optimize import minimize
from solver import assign


def prop(values):
    w = np.array(values, dtype=float)
    b = w * 3.6 / w.sum()
    for _ in range(len(b)):
        bad = b >= 0.60
        if max(b) <= 0.6 + 1.0e-12:
            break
        b[bad] = 0.60
        b[~bad] = w[~bad] * (3.6 - bad.sum() * 0.6) / w[~bad].sum()
    assert abs(sum(b) - 3.6) < 1e-9 and max(b) <= 0.60000001
    return b


def task(job):
    n, t, typ = job
    file = C / f"alloc_{n}_{t}_{typ}.json"
    if file.exists():
        return read(file)
    a = model(n, ns[n])
    s = a.S
    b = reference(n, 1)["Road only", 0, 0.6]["result"]
    zero = next(
        q["result"]
        for q in rows()
        if q["network"] == n
        and q["group"] == "matched_sites"
        and q["sites"] == s
        and q["params"]["demand_scale"] == 1
        and q["params"]["occupation_seconds"] == 0
    )
    start = [
        np.full(s, 3.6 / s),
        prop(zero["site_operations"]),
        prop((a.Ao > 0).T @ a.net.capacity),
    ][typ]
    pr = dict(demand_scale=1, occupation_seconds=t)

    def calc(x, seed=None):
        x = np.clip(x, 0, 0.6)
        x[x < 1.0e-12] = 0
        pp = dict(pr, road_budget=x)
        y = assign(a, pp, seed=seed)
        if y["status"] != "converged" and seed is not None:
            y = assign(a, pp)
        if y["status"] != "converged":
            return None
        return y

    def report(x, y):
        assert abs(sum(x) - 3.6) < 1.0e-7 and min(x) > -1.0e-10 and max(x) < 0.60000001
        x = np.where(x < 1e-12, 0, x)
        ll, _ = comp(a, y, b)
        ll.update(
            n=n,
            tau=t,
            dist=["Equal", "Movements", "Capacity"][typ],
            lo=min(x),
            hi=max(x),
            low=sum(x < 0.01),
            alloc=x,
        )
        return ll

    if typ == 0 and t == 30:
        y = next(
            q["result"]
            for q in rows("city_budget")
            if q["network"] == n
            and q["sites"] == s
            and q["params"]["demand_scale"] == 1
            and q["params"]["occupation_seconds"] == 30
        )
        y["norm"] = (
            np.array(y["state"])
            / np.r_[a.net.capacity, np.full(s, min(1440 / s, 3600 * 3.6 / s / t))]
        )
    else:
        y = calc(start)
    assert y is not None
    fixed = report(start, y)
    state = dict(x=start, y=y, calls=0, fails=0, it=0)
    best = [y["mean_time"], start, y]

    def val(x):
        if np.array_equal(state["x"], x):
            return state["y"]["mean_time"]
        v = calc(x, state["y"]["norm"])
        state["calls"] += 1
        if v is None:
            state["fails"] += 1
            return 1.0e4
        state.update(x=x.copy(), y=v)
        if abs(x.sum() - 3.6) < 1e-8 and v["mean_time"] < best[0]:
            best[:] = v["mean_time"], x.copy(), v
        return v["mean_time"]

    def grad(x):
        f = val(x)
        seed = state["y"]["norm"]
        out = np.zeros(s)
        for j in range(s):
            h = 1.0e-5
            if x[j] > 0.00001 and x[j] < 0.59999:
                h = min(h, x[j] / 3, (0.6 - x[j]) / 3)
            if x[j] - h >= 1440 / s * t / 3600:
                continue
            up = x.copy()
            dn = x.copy()
            up[j] = min(0.60, x[j] + h)
            dn[j] = max(0, x[j] - h)

            def fd(z, j=j):
                if z[j] == x[j]:
                    return f
                w = calc(z, seed)
                state["calls"] += 1
                if w is None:
                    raise ValueError((n, t, typ, x, j))
                return w["mean_time"]

            out[j] = (fd(up) - fd(dn)) / (up[j] - dn[j])
        state["it"] += 1
        if state["it"] % 5 == 0:
            atom(
                C / f"alloc_last_{n}_{t}_{typ}.json",
                dict(it=state["it"], best=best[0], x=best[1], calls=state["calls"]),
            )
        return out

    sol = minimize(
        val,
        start,
        method="SLSQP",
        jac=grad,
        bounds=[(0, 0.60)] * s,
        constraints=[dict(type="eq", fun=lambda x: x.sum() - 3.6, jac=lambda x: np.ones(s))],
        options=dict(maxiter=200, ftol=1.0e-6),
    )
    val(sol.x)
    other = report(best[1], best[2])
    other.update(
        dist="Optimised",
        start=typ,
        it=sol.nit,
        success=bool(sol.success),
        message=sol.message,
        calls=state["calls"],
        fails=state["fails"],
    )
    atom(file, [fixed, other])
    print(n, t, typ, sol.nit, sol.message, fixed["sy"], other["sy"], state["calls"], flush=True)
    return [fixed, other]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        solutions = list(pool.map(task, itertools.product(nets, [10, 30], range(3))))
    out = []
    for n, t in itertools.product(nets, [10, 30]):
        subset = [(f, o) for f, o in solutions if f["n"] == n and f["tau"] == t]
        out.extend(
            [z[0] for z in subset] + [min([z[1] for z in subset], key=lambda z: z["mean"])]
        )
    atom(D / "E6.json", out)
