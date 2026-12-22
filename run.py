"""Create a fresh set of study outputs under work, separate from the published results."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(name, *args):
    print("Running", name, flush=True)
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "src" / (name + ".py")), *args], cwd=ROOT, check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "part",
        choices=[
            "network",
            "cities",
            "network-figures",
            "city-figure",
            "map-layers",
            "compare",
            "grid",
        ],
    )
    action = parser.parse_args().part
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the numerical checks")
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[k] = "1"
    for part in [
        "checks",
        "comparisons",
        "intermediate",
        "experiments",
        "outputs/analysis",
        "city/analysis",
        "figures",
    ]:
        (ROOT / "work" / part).mkdir(exist_ok=True, parents=True)
    if action == "network":
        if not all(
            (ROOT / "inputs/sioux" / n).is_file()
            for n in ("SiouxFalls_net.tntp", "SiouxFalls_node.tntp", "SiouxFalls_trips.tntp")
        ):
            raise SystemExit(
                "First obtain the three benchmark files with python src/inputs.py sioux"
            )
        for name in (
            "base_cases",
            "policy_choice",
            "retained_routes",
            "route_sets",
            "burdens",
            "distance_duration",
            "core",
            "comparisons",
            "refinement",
            "continuation",
            "allocation",
            "measures",
            "decisions",
        ):
            step(name)
        step("export", "network")
    elif action == "cities":
        if not all(
            (ROOT / "inputs/counts" / f"{c}_{y}.json").exists()
            for c in ("Bristol", "Manchester")
            for y in (2024, 2025)
        ):
            raise SystemExit("First obtain the counts with python src/inputs.py counts")
        for name in ("profiles", "queues", "capacity", "timing"):
            step(name)
        step("export", "cities")
    elif action == "network-figures":
        step("figures")
    elif action == "city-figure":
        step("city_figure")
    elif action == "map-layers":
        step("map_layers")
    else:
        step(action)


if __name__ == "__main__":
    main()
