"""Compare permissions under zone and OD protection and estimate break-even occupation."""

from collections import defaultdict

import numpy as np
from core import B, D, atom, nets, read


def group(L, *keys):
    z = defaultdict(list)
    for a in L:
        z[tuple(a[k] for k in keys)].append(a)
    return z


def one(L, **kw):
    return next(z for z in L if all(z[k] == v for k, v in kw.items()))


def eligible(L, e=1e9, t="z"):
    L = [z for z in L if z["status"] == "converged" and z[t] <= e + 1e-6]
    mn = min(v["mean"] for v in L)
    return min((z for z in L if z["mean"] <= mn + 1e-8), key=lambda z: z["b"])


def swap(A, B):
    up = sum(b["b"] > a["b"] for a, b in zip(A, B))
    dn = sum(b["b"] < a["b"] for a, b in zip(A, B))
    return dict(
        ref=sum(z["b"] > 0 for z in A),
        num=sum(z["b"] > 0 for z in B),
        change=up + dn,
        dn=dn,
        up=up,
        forgo=max(b["sy"] - a["sy"] for a, b in zip(A, B)),
    )


def count(A):
    l = [z for z in A if z["b"] > 0]
    v = [z["zs"] for z in l]
    return dict(
        ret=len(l),
        pos=sum(z["z"] > 1e-6 for z in l),
        med=np.median(v),
        mx=max(v),
        half=sum(z["z"] > 0.5 for z in l),
        over=sum(z["z"] > 1 for z in l),
    )


def s(*a):
    print(*a)


F = {k.stem: read(k) for k in D.glob("*.json") if k.stem not in ["stats"]}
G = F["E9E10"]
out = {}
E = [0, 1, 5, 10]
G0 = group(G, "k", "ctx")
allsel = []
for k in (4, 8):
    L = [l for (kk, c), l in G0.items() if k == kk]
    U = [eligible(l) for l in L]
    U6 = [one(l, b=0.6) for l in L if one(l, b=0.6)["sy"] < 0]
    s("k", k, count(U), count(U6))
    out[f"k{k}"] = count(U)
    for ep in E:
        Z = [eligible(l, ep) for l in L]
        O = [eligible(l, ep, "od") for l in L]
        q = dict(k=k, e=ep, **swap(Z, O), vsfree=swap(U, Z)["change"])
        allsel.append(q)
        s("OD", *q.values())
out["od"] = allsel
M = group(F["E8"], "ctx")
out["busy"] = []
for ep in E:
    A = []
    Y = []
    for (c,), l in M.items():
        a = G0[4, c]
        A.append(eligible(a, ep))
        Y.append(eligible(l + [one(a, b=0)], ep))
    out["busy"].append(dict(e=ep, **swap(A, Y)))
s("busy", out["busy"])
gbase = F["base"]
e7 = F["E7"]
R = group([z for z in gbase if z["pol"] == "Kerbside" and z["b"] in B], "n", "m", "tau")
out["spatial"] = []
br = []
for typ in ["uniform", "long", "origin"]:
    L = (
        R
        if typ == "uniform"
        else group(
            [z for z in e7 if z["dist"] == typ and z["pol"] == "Kerbside"], "n", "m", "tau"
        )
    )

    def pick(ll, e):
        return [
            eligible(ll[n, m, t] + [dict(one(gbase, n=n, m=m, pol="Road only"), b=0)], e)
            for n, m, t in R
        ]

    B1 = pick(L, 1e9)
    z = {}
    for e in E:
        A = pick(R, e)
        Y = pick(L, e)
        z[e] = dict(**swap(A, Y), selfchg=swap(B1, Y)["change"])
        for a, b, (n, m, t) in zip(A, Y, R):
            br.append(dict(n=n, m=m, tau=t, dist=typ, e=e, orig=a["b"], new=b["b"]))
    for n in nets:
        a = [one(L[i], b=b) for i in R if i[0] == n for b in B]
        v = [one(R[i], b=b) for i in R if i[0] == n for b in B]
        common = [(x, y) for x, y in zip(a, v) if x["sy"] < 0 and y["sy"] < 0]
        sav = [x for x in a if x["sy"] < 0]
        stats = dict(
            n=n,
            dist=typ,
            occ=np.mean([x["occ"] for x in a]),
            vc=np.mean([x["cv"] for x in a]),
            save=len(sav),
            both=len(common),
            larger=sum(x["z"] > y["z"] + 1e-6 for x, y in common),
            maxz=max(x["z"] for x in sav),
            zone=max(sav, key=lambda a: a["z"])["zone"],
            sel=z,
        )
        out["spatial"].append(stats)
        s(
            "adopt",
            n,
            typ,
            *[
                round(float(stats[k]), 4)
                for k in ["occ", "vc", "save", "both", "larger", "maxz"]
            ],
            stats["zone"],
        )
    s("decisions", [(e, z[e]["num"], z[e]["change"], z[e]["selfchg"]) for e in E])
atom(D / "selection7.json", br)
J = gbase[:]
for n in nets:
    a = F["E1_" + n]
    J.extend(dict(z, n=n, m=a["m"]) for z in a["tests"])
out["threshold"] = []
for (n, m, p), l in sorted(group(F["E2"], "n", "m", "pol").items()):
    l.sort(key=lambda z: z["tau"])
    t = next(i for i, z in enumerate(l) if z["sy"] >= 0)
    if t == 0:
        crit = 0
    else:
        a, b = l[t - 1 : t + 1]
        crit = a["tau"] - a["sy"] * (b["tau"] - a["tau"]) / (b["sy"] - a["sy"])
    z = one(J, n=n, m=m, pol="Road only")
    out["threshold"].append(dict(n=n, m=m, p=p, t=crit, med=z["med"], mx=z["mx"]))
    s(n, m, p, [round(x, 3) for x in [crit, z["med"], z["p95"], z["mx"]]])
compares = []
cut = []
for g in ["E4b", "E3"]:
    for a in F[g]:
        q = one(J, n=a["n"], m=a["m"], pol=a["pol"], tau=a["tau"], b=a["b"])
        if a["pol"] == "Road only":
            continue
        if g == "E4b":
            compares.append(abs(q["sy"] - a["sy"]))
            if a["sy"] * q["sy"] <= 0:
                cut.append((a["n"], a["m"], a["pol"], a["tau"], a["b"], q["sy"], a["sy"]))
s("switch", cut, "dif", min(compares), max(compares))
for g, l in [("E1E2", J), ("E3", F["E3"]), ("E4b", F["E4b"]), ("E7", F["E7"])]:
    l = [z for z in l if z["pol"] == "Off-street"]
    s(
        "off",
        g,
        len(l),
        [
            (z["n"], z["m"], z.get("phi", z.get("dist")), round(z["sy"], 3))
            for z in l
            if z["sy"] >= 0
        ],
    )
for g, keys, ls in [
    (
        "E1",
        ["n", "m", "tau"],
        [z for z in J if z["m"] in [0.85, 0.17] and z["pol"] == "Kerbside"],
    ),
    ("E3", ["n", "m", "tau", "phi"], [z for z in F["E3"] if z["pol"] == "Kerbside"]),
    (
        "E4b",
        ["n", "m", "tau"],
        [z for z in F["E4b"] if z["pol"] == "Kerbside" and z["tau"] == 30],
    ),
    ("E8", ["ctx"], F["E8"]),
]:
    vals = group(ls, *keys)
    lt = [(ii, l) for ii, l in vals.items() if one(l, b=0.6)["sy"] > 0]
    s(
        "budget",
        g,
        len(lt),
        [(ii, min(z["sy"] for z in l)) for ii, l in lt if min(z["sy"] for z in l) < 0],
        sum(one(l, b=0.1)["sy"] > one(l, b=0.6)["sy"] + 1e-8 for ii, l in lt),
    )
for (n, m, t), l in sorted(group(F["E5"], "n", "m", "tau").items()):
    ref = one(F["E4b"], n=n, m=m, tau=t, b=0.6)
    z = one(l, ng=1)
    s(
        "ng",
        n,
        m,
        t,
        round(z["fl"] / ref["fl"] * 100, 5),
        *[round(x[k], 3) for k in ["wait", "fl", "cv"] for x in (ref, z)],
    )
if "E6" in F:
    for z in F["E6"]:
        s(
            "E6",
            z["n"],
            z["tau"],
            z["dist"],
            *[round(z[k], 5) for k in ["sy", "cv", "z", "low"]],
        )
atom(D / "stats.json", out)
