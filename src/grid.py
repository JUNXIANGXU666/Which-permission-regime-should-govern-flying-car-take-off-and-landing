"""Compare road travel with brief and longer kerbside operations on the synthetic grid."""

from core import comp, model

base = model("grid", 6).solve(capable=0)
print("Road only (min)", base["mean_time"])
for name, sites, seconds in [
    ("Designated", 6, 0),
    ("Off-street", 12, 3),
    ("Kerbside", 25, 5),
    ("Kerbside", 25, 10),
    ("Kerbside", 25, 30),
    ("Kerbside", 25, 60),
]:
    a = model("grid", sites)
    result = a.solve(occupation_seconds=seconds, road_budget=0.6)
    if result["status"] != "converged":
        raise RuntimeError(name)
    comparison, _ = comp(a, result, base)
    print(
        name,
        seconds,
        "approach-s",
        round(comparison["sy"], 3),
        "% change in system mean journey time",
    )
