"""Continue the solution along the budget axis for a steep response."""

import numpy as np
from comparisons import design
from core import C, D, atom, comp, model, ns, read
from solver import assign

# Compute a numerically stable initial state on the budget axis for the steepest response.
data = read(D / "E8.json")
# Start the continuation only if the high-budget solution still needs it.
context = "sioux_uncertainty_070"
target = next(z for z in data if z["ctx"] == context and z["b"] == 0.60)
if target["status"] == "converged":
    raise SystemExit(0)
j = next(j for j in design(["E8"]) if j[0].endswith(context))
key, group, n, m, opts, meta = j
a = model(n, ns[n])
base = meta["base"]
A = np.zeros_like(a.Ao)
for j, node in enumerate(a.sites):
    i = min(
        (i for i, (u, v) in enumerate(a.net.edges) if v == node),
        key=lambda i: (-base["link_volume"][i], a.net.edges[i][0], i),
    )
    A[i, j] = 1
pr = next(q["params"] for q in opts if q["params"]["road_budget"] == 0.60)
# Continue the bounded least-squares corrector from the adjacent solution. Only the final point enters the results.
y = assign(a, dict(pr, road_budget=0.4), ao=A)
assert y["status"] == "converged"
b = 0.4
h = 0.01
while b < 0.6:
    x = min(0.6, b + h)
    r = assign(a, dict(pr, road_budget=x), ao=A, seed=y["norm"])
    if r["status"] == "converged":
        b = x
        y = r
        h = min(0.01, h * 1.5)
    else:
        h /= 2
        if h < 1e-6:
            raise RuntimeError((b, h, r["residual"]))
print(y["residual"], y["mean_time"], b)
z = next(z for z in data if z["ctx"] == "sioux_uncertainty_070" and z["b"] == 0.60)
L, _ = comp(a, y, base, ao=A)
assert abs(y["road_budget"] - 0.60) < 1e-11 and L["res"] < 1e-7 and L["maxocc"] < 1
z.update(L)
z["corrector"] = "adjacent solution"
atom(C / "continuation.json", z)
atom(D / "E8.json", data)
