"""Plot the city capacity and closure comparisons for Figure 7."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from plot_style import GREY, NAVY, ROOT, TEAL, save
from queue_model import closure_intervals

O = ROOT / "city/analysis"
d = pd.read_csv(O / "observed_hourly_counts.csv")
q = pd.read_csv(O / "figure_city_queue_data.csv")
s = pd.read_csv(O / "clustering_summary.csv")
fig, axs = plt.subplots(2, 2, figsize=(8.3, 6.6), gridspec_kw={"hspace": 0.63, "wspace": 0.38})
colours = {"Bristol": NAVY, "Manchester": TEAL}
ax = axs[0, 0]
for city, c in colours.items():
    a = np.sort(d[(d.city == city) & (d.year == 2025)].all_motor_vehicles.to_numpy() / 0.9)
    ax.step(
        a,
        np.arange(1, len(a) + 1) / len(a) * 100,
        where="post",
        color=c,
        lw=1.1,
        label=city,
        marker="o" if city == "Bristol" else "s",
        ms=3,
        markevery=max(1, len(a) // 11),
    )
ax.set(
    xlim=(0, 6500),
    ylim=(0, 102),
    xlabel="Required approach capacity (vehicles/h)",
    ylabel="Share of observed hours (%)",
)
ax.set_xticks([0, 2000, 4000, 6000])
ax.set_yticks([0, 25, 50, 75, 100])
ax.grid(axis="y", lw=0.4, color="#e2e6e8")
ax.set_title(
    "(a)  Required approach capacity", loc="left", fontsize=10, fontweight="bold", pad=10
)
ax = axs[0, 1]
for i, (arr, label) in enumerate(
    [("even", "Evenly spaced"), ("three_groups", "3 groups"), ("one_group", "1 group")]
):
    ax.plot([0, 60], [i, i], color="#cbd1d4", lw=0.6, zorder=1)
    for a, b in closure_intervals(1, 30, 360, arr):
        ax.add_patch(
            Rectangle(
                (a / 60, i - 0.13),
                (b - a) / 60,
                0.26,
                facecolor=GREY,
                edgecolor="none",
                zorder=3,
            )
        )
ax.text(59, -0.36, "Grey bars indicate closures", fontsize=8, ha="right", va="bottom")
ax.set_yticks(range(3), ["Evenly spaced", "3 groups", "1 group"])
ax.set(xlim=(0, 60), ylim=(2.5, -0.6), xlabel="Time within each hour (min)")
ax.set_xticks([0, 15, 30, 45, 60])
ax.set_title(
    "(b)  Closure schedules per hour", loc="left", fontsize=10, fontweight="bold", pad=10
)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax = axs[1, 0]
for j, (city, c) in enumerate(colours.items()):
    g = q[(q.city == city) & (q.pulse_factor == 1)]
    for i, arr in enumerate(["even", "three_groups", "one_group"]):
        v = g[g.arrangement == arr].incremental_mean_delay_seconds
        med = v.median()
        lo, hi = v.quantile([0.25, 0.75])
        pos = i + (-0.10 if j == 0 else 0.10)
        ax.errorbar(
            pos,
            med,
            yerr=np.array([[med - lo], [hi - med]]),
            fmt="o" if j == 0 else "s",
            ms=4,
            color=c,
            lw=1,
            capsize=3,
            label=city if i == 0 else None,
        )
ax.set_xticks([0, 1, 2], ["Evenly\nspaced", "3 groups", "1 group"])
ax.set(ylabel="Additional road delay (s)", ylim=(0, 40), xlim=(-0.45, 2.45))
ax.grid(axis="y", color="#e2e6e8", lw=0.4)
ax.set_title(
    "(c)  Constant arrivals within each hour",
    loc="left",
    fontsize=10,
    fontweight="bold",
    pad=10,
)
ax = axs[1, 1]
for j, (city, c) in enumerate(colours.items()):
    g = s[
        (s.city == city)
        & (s.year == 2025)
        & (s.capacity == 1200)
        & (s.arrival_multiplier == 1)
        & (s.scope == "hourly_service_sufficient")
    ]
    vals = []
    labels = []
    for factor in [1, 1.5, 2]:
        a = g[
            (g.pulse_factor == factor) & (g.pulse_start_seconds == (0 if factor == 1 else 1800))
        ].iloc[0]
        vals.append(a.clustering_less_delay / a.profiles * 100)
        labels.append(f"{int(a.clustering_less_delay)}/{int(a.profiles)}")
    pos = np.arange(3) + (-0.13 if j == 0 else 0.13)
    ax.plot(pos, vals, marker="o" if j == 0 else "s", ms=4, color=c, lw=1, label=city)
    for xp, yp, lab in zip(pos, vals, labels):
        ax.annotate(
            lab,
            (xp, yp),
            xytext=(0, 5 if j == 0 else -13),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=c,
        )
ax.set_xticks([0, 1, 2], ["No pulse", "1.5 times", "2 times"])
ax.set(
    xlim=(-0.4, 2.4),
    ylim=(-4, 25),
    ylabel="Profiles with lower delay\nunder one group (%)",
    xlabel="Arrival rate during minutes 30–45",
)
ax.set_yticks([0, 10, 20])
ax.grid(axis="y", color="#e2e6e8", lw=0.4)
ax.set_title(
    "(d)  Traffic timing can reverse the ranking",
    loc="left",
    fontsize=10,
    fontweight="bold",
    pad=10,
)
fig.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.17)
fig.legend(
    *axs[1, 1].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.51, 0.002),
    ncol=2,
    frameon=False,
)
save(fig, "fig9_city_operating_conditions")
