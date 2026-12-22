"""Permission diagrams, network comparisons and benchmark layouts."""

import math

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core import B, T, load_grid, load_sioux, nets, ns, pick_sites, read
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
)
from plot_style import GREY, INK, LIGHT, NAVY, PALE, ROOT, TEAL, save


def car(ax, x, y, scale=0.23, colour=NAVY, angle=0):
    trans = matplotlib.transforms.Affine2D().rotate_deg_around(x, y, angle) + ax.transData
    body = FancyBboxPatch(
        (x - scale, y - scale * 0.42),
        scale * 2,
        scale * 0.84,
        boxstyle=f"round,pad=0,rounding_size={scale * 0.22}",
        fc=colour,
        ec=colour,
        lw=0.6,
        transform=trans,
        zorder=7,
    )
    ax.add_patch(body)
    for sx in [-0.63, 0.63]:
        for sy in [-0.48, 0.48]:
            ax.add_patch(
                Rectangle(
                    (x + sx * scale - scale * 0.2, y + sy * scale - scale * 0.07),
                    scale * 0.4,
                    scale * 0.14,
                    fc=INK,
                    transform=trans,
                    zorder=6,
                )
            )
    ax.add_patch(
        Rectangle(
            (x + scale * 0.25, y - scale * 0.3),
            scale * 0.35,
            scale * 0.6,
            fc="white",
            ec="none",
            transform=trans,
            zorder=8,
        )
    )
    ax.add_patch(
        Rectangle(
            (x - scale * 0.5, y - scale * 0.28),
            scale * 0.18,
            scale * 0.56,
            fc="white",
            ec="none",
            transform=trans,
            zorder=8,
        )
    )


def flyer(ax, x, y, scale=0.25, colour=NAVY):
    car(ax, x, y, scale, colour)
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            ax.plot(
                [x + sx * scale * 0.45, x + sx * scale * 0.8],
                [y + sy * scale * 0.25, y + sy * scale * 0.85],
                color=colour,
                lw=1,
                zorder=6,
            )
            ax.add_patch(
                Circle(
                    (x + sx * scale * 0.85, y + sy * scale * 0.95),
                    scale * 0.42,
                    ec=colour,
                    fc="white",
                    lw=0.8,
                    zorder=7,
                )
            )


def arrow(ax, a, b, colour=INK, rad=0, style="-|>", lw=1.0, ms=8):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            connectionstyle=f"arc3,rad={rad}",
            color=colour,
            lw=lw,
            mutation_scale=ms,
            zorder=5,
        )
    )


def road(ax, y, x0=0.35, x1=7.3):
    ax.add_patch(Rectangle((x0, y - 0.43), x1 - x0, 0.86, fc="#f7f8f8", ec="none", zorder=0))
    for off in [-0.43, 0.43]:
        ax.plot([x0, x1], [y + off, y + off], color=INK, lw=0.85)
    ax.plot([x0, x1], [y, y], color=GREY, lw=0.6, ls=(0, (5, 4)))
    arrow(ax, (x1 - 1, y + 0.21), (x1 - 0.15, y + 0.21), colour=GREY)
    arrow(ax, (x1 - 1, y - 0.21), (x1 - 0.15, y - 0.21), colour=GREY)


def mechanisms():
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.2))
    plt.subplots_adjust(hspace=0.24, left=0.015, right=0.985, bottom=0.125, top=0.98)
    for ax in axes:
        ax.set_xlim(0, 11.6)
        ax.set_ylim(-0.55, 2.2)
        ax.axis("off")
        road(ax, 0.15)
        for x, y in [(1, 0.36), (2.2, 0.36), (1.7, -0.06), (3.1, -0.06)]:
            car(ax, x, y, 0.19, GREY)
        ax.plot([7.65, 7.65], [-0.3, 1.75], color="#c8ced2", lw=0.7)
    ax = axes[0]
    ax.text(0.35, 2.02, "(a)  Designated", fontweight="bold", fontsize=10)
    ax.add_patch(Rectangle((3.65, 0.95), 2.65, 0.85, fc=LIGHT, ec=GREY, lw=0.85))
    ax.text(1.08, 1.29, "Waiting within site", fontsize=8)
    car(ax, 4.05, 1.24, 0.16)
    car(ax, 4.63, 1.24, 0.16)
    ax.add_patch(Circle((5.66, 1.3), 0.35, fc="white", ec=GREY, lw=0.7))
    flyer(ax, 5.66, 1.3, 0.18)
    car(ax, 3.55, 0.36, 0.19)
    arrow(ax, (3.65, 0.46), (3.83, 1.04), TEAL, rad=0.25)
    arrow(ax, (5.95, 1.55), (7.12, 1.78), TEAL, rad=-0.28)
    ax.text(7.94, 1.52, "Permission", fontsize=8, color=GREY)
    ax.text(7.94, 1.17, "Designated facilities", fontsize=9)
    ax.text(7.94, 0.63, "Equivalent occupation", fontsize=8, color=GREY)
    ax.text(7.94, 0.25, "0 approach-s per movement", fontsize=9)
    ax = axes[1]
    ax.text(0.35, 2.02, "(b)  Off-street", fontweight="bold", fontsize=10)
    for x in [3.8, 5.9]:
        ax.add_patch(Rectangle((x, 0.95), 1.3, 0.78, fc=LIGHT, ec=GREY, lw=0.85))
        ax.plot([x + 0.1, x + 0.1], [0.95, 1.2], color=GREY, lw=0.6)
    flyer(ax, 4.45, 1.28, 0.18)
    car(ax, 5.5, 0.36, 0.19)
    arrow(ax, (3.72, 0.46), (4.15, 1.04), TEAL, rad=0.12)
    arrow(ax, (4.7, 1.55), (5.55, 1.77), TEAL, rad=-0.28)
    ax.add_patch(Rectangle((3.6, 0.03), 0.3, 0.55, fc="none", ec=GREY, lw=0.6, hatch="////"))
    ax.text(1.18, 1.18, "Short access manoeuvre", fontsize=8)
    ax.text(7.94, 1.52, "Permission", fontsize=8, color=GREY)
    ax.text(7.94, 1.17, "Off-street sites", fontsize=9)
    ax.text(7.94, 0.63, "Equivalent occupation", fontsize=8, color=GREY)
    ax.text(7.94, 0.25, "3 approach-s on entry or exit", fontsize=9)
    ax = axes[2]
    ax.text(0.35, 2.02, "(c)  Kerbside", fontweight="bold", fontsize=10)
    ax.add_patch(
        Rectangle(
            (3.65, -0.28), 1.4, 0.86, fc="#e9edef", ec=INK, lw=0.7, hatch="////", zorder=2
        )
    )
    car(ax, 4.35, 0.36, 0.2)
    flyer(ax, 4.35, 1.35, 0.2)
    arrow(ax, (4.35, 0.67), (4.35, 1.03), TEAL, style="-|>")
    arrow(ax, (4.68, 1.5), (6.1, 1.75), TEAL, rad=-0.25)
    ax.text(5.48, 0.9, "Interruption", fontsize=8)
    arrow(ax, (5.4, 0.82), (4.95, 0.55), GREY, lw=0.7, ms=6)
    ax.text(7.94, 1.52, "Permission", fontsize=8, color=GREY)
    ax.text(7.94, 1.17, "Kerbside sites", fontsize=9)
    ax.text(7.94, 0.63, "Equivalent occupation", fontsize=8, color=GREY)
    ax.text(7.94, 0.25, "5 to 60 approach-s per movement", fontsize=9)
    arrow(axes[0], (2.95, 1.33), (3.6, 1.33), GREY, lw=0.7)
    arrow(axes[1], (3.35, 1.13), (3.7, 0.62), GREY, lw=0.7)
    k = fig.add_axes([0.03, 0.013, 0.94, 0.073])
    k.axis("off")
    k.set_xlim(0, 11.6)
    k.set_ylim(0, 1)
    flyer(k, 0.34, 0.48, 0.16)
    k.text(0.68, 0.48, "Flying car", va="center")
    car(k, 2.53, 0.48, 0.19, GREY)
    k.text(2.9, 0.48, "Conventional vehicle", va="center")
    k.add_patch(Rectangle((5.8, 0.25), 0.42, 0.46, fc=LIGHT, ec=INK, hatch="////", lw=0.6))
    k.text(6.45, 0.48, "Interruption", va="center")
    arrow(k, (8.49, 0.48), (9.08, 0.48), TEAL)
    k.text(9.23, 0.48, "Direction of travel", va="center")
    save(fig, "fig1_operating_regimes")


def budget_mechanism():
    fig = plt.figure(figsize=(8.2, 5.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.22], wspace=0.34, hspace=0.65)
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 2.1)
    ax.text(0, 2.03, "(a)  A road service budget", fontweight="bold", fontsize=10)
    ax.add_patch(Rectangle((0, 0.75), 60, 0.45, fc=LIGHT, ec=GREY, lw=0.7))
    for x in np.linspace(2, 56, 12):
        ax.add_patch(Rectangle((x, 0.75), 0.5, 0.45, fc=NAVY, ec=NAVY, lw=0.35))
    ax.text(
        30,
        1.55,
        "12 movements × 30 approach-s = 360 approach-s per hour",
        ha="center",
        fontsize=9,
    )
    ax.text(30, 0.28, "Road service budget of 10% on one approach", ha="center", fontsize=8.5)
    ax.set_xticks([0, 15, 30, 45, 60])
    ax.set_xlabel("Time within one hour (min)")
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax = fig.add_subplot(gs[1, 0])
    q = np.linspace(0, 0.4, 150)
    ax.fill_between(q, q, 0.4, fc=PALE, lw=0)
    ax.fill_between(q, 0, q, fc=LIGHT, lw=0)
    ax.plot(q, q, color=INK, lw=1.2)
    ax.text(0.015, 0.305, "Lower volume-to-\ncapacity ratio", color=TEAL, fontsize=9)
    ax.text(0.19, 0.045, "Higher volume-to-\ncapacity ratio", color=INK, fontsize=9)
    ax.set(
        xlim=(0, 0.4),
        ylim=(0, 0.4),
        xlabel="Occupied fraction",
        ylabel="Fraction of road flow removed",
    )
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.text(
        -0.22,
        1.12,
        "(b)  Competing road effects",
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=10,
    )
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0,
        1.12,
        "(c)  Two permission tests",
        fontweight="bold",
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.text(0.02, 0.88, "Whole system", fontweight="bold", fontsize=9.5)
    ax.text(0.02, 0.65, "Does system mean journey time fall?", fontsize=9)
    ax.plot([0, 1], [0.49, 0.49], color="#c8ced2", lw=0.7)
    ax.text(0.02, 0.33, "Conventional road users", fontweight="bold", fontsize=9.5)
    ax.text(
        0.02,
        0.08,
        "How much delay can any\norigin zone be asked to bear?",
        fontsize=9,
        linespacing=1.5,
    )
    save(fig, "fig2_permission_mechanism")


D = pd.read_csv(ROOT / "outputs/analysis/all_cases.csv")
P = pd.read_csv(ROOT / "outputs/analysis/policy_selection.csv")
NAMES = {"sioux": "Sioux Falls network", "grid": "Synthetic grid"}


def central():
    fig, axes = plt.subplots(
        1, 2, figsize=(8.8, 4.1), sharey=True, gridspec_kw={"wspace": 0.24}
    )
    labels = [
        "Designated",
        "Off-street",
        "Kerbside, 5 approach-s",
        "Kerbside, 10 approach-s",
        "Kerbside, 30 approach-s",
        "Kerbside, 60 approach-s",
    ]
    for j, net in enumerate(["grid", "sioux"]):
        ax = axes[j]
        r = D[(D.group == "factorial") & (D.context == f"{net}_1_0.1_1440")]
        vals = []
        for policy, tau in [
            ("Designated", 0),
            ("Off-street", 3),
            ("Kerbside", 5),
            ("Kerbside", 10),
            ("Kerbside", 30),
            ("Kerbside", 60),
        ]:
            x = r[
                (r.policy == policy) & (r.occupation_seconds == tau) & (r.road_budget == 0.6)
            ].iloc[0]
            vals.append(x)
        for i, x in enumerate(vals):
            ax.plot(
                [x.total_change, x.conventional_change],
                [i - 0.08, i + 0.08],
                color="#bdc5ca",
                lw=1,
            )
            ax.scatter(x.total_change, i - 0.08, s=31, c=NAVY, zorder=4)
            ax.scatter(
                x.conventional_change,
                i + 0.08,
                s=31,
                marker="s",
                facecolors="white",
                edgecolors=INK,
                lw=0.8,
                zorder=4,
            )
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_yticks(range(6), labels)
        ax.invert_yaxis()
        ax.set_ylim(5.5, -0.5)
        ax.set_xlabel("Mean journey time change (%)")
        ax.set_title(
            f"({chr(97 + j)})  {NAMES[net]}", loc="left", fontweight="bold", fontsize=10, pad=12
        )
        ax.grid(axis="x", color="#e2e6e8", lw=0.5, zorder=0)
        if net == "sioux":
            ax.set_xlim(-7, 46)
            ax.set_xticks([0, 10, 20, 30, 40])
        else:
            ax.set_xlim(-1.55, 3.5)
            ax.set_xticks([-1, 0, 1, 2, 3])
    handles = [
        Line2D([], [], ls="", marker="o", color=NAVY, label="System mean"),
        Line2D(
            [], [], ls="", marker="s", mfc="white", mec=INK, label="Conventional road users"
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.58, -0.02), ncol=2, frameon=False
    )
    fig.subplots_adjust(bottom=0.23, left=0.275, right=0.98)
    save(fig, "fig3_central_policy_effects")


def dispersion():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"wspace": 0.3})
    for j, net in enumerate(["grid", "sioux"]):
        ax = axes[j]
        r = pd.read_csv(ROOT / "outputs/analysis/nested_itinerary_sensitivity.csv")
        r = r[(r.network == net) & (r.demand_scale == 1)]
        configs = [
            ("local", 0, "No equivalent occupation", TEAL, "o", "-"),
            ("local", 30, "30 approach-s, local budget", NAVY, "s", "-"),
            ("city", 30, "30 approach-s, city budget", INK, "^", "--"),
        ]
        for group, tau, label, c, marker, ls in configs:
            rr = r[(r.budget_type == group) & (r.tau == tau)].sort_values("sites")
            ax.plot(
                rr.sites,
                rr.mean_change_pct,
                color=c,
                marker=marker,
                ms=4,
                lw=1.2,
                ls=ls,
                label=label,
            )
        ax.axhline(0, color=GREY, lw=0.7)
        ax.set_xticks([6, 12, 24 if net == "sioux" else 25])
        ax.set_xlabel("Number of sites")
        ax.set_ylabel("System mean journey time change (%)")
        ax.set_title(
            f"({chr(97 + j)})  {NAMES[net]}", loc="left", fontweight="bold", fontsize=10, pad=12
        )
        ax.grid(axis="y", lw=0.5, color="#e2e6e8")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, -0.02),
        fontsize=8.5,
    )
    fig.subplots_adjust(bottom=0.24, left=0.1, right=0.98)
    save(fig, "fig4_site_dispersion")


def uncertainty():
    fig, axes = plt.subplots(
        2, 2, figsize=(8.7, 6.5), gridspec_kw={"hspace": 0.56, "wspace": 0.33}
    )
    for j, net in enumerate(["grid", "sioux"]):
        r = D[
            (D.group == "uncertainty")
            & (D.network == net)
            & (D.policy == "Kerbside")
            & (D.road_budget == 0.6)
        ]
        ax = axes[0, j]
        ax.scatter(
            r.occupation_seconds,
            r.total_change,
            s=17,
            facecolors="white",
            edgecolors=NAVY,
            lw=0.7,
        )
        ax.axhline(0, color=GREY, lw=0.75)
        ax.set_xlabel("Equivalent occupation (approach-s)")
        ax.set_ylabel("System mean journey time change (%)")
        ax.set_title(
            f"({chr(97 + j)})  {NAMES[net]}", loc="left", fontweight="bold", fontsize=10, pad=10
        )
        ax.set_xlim(0, 92)
        ax.set_xticks([0, 30, 60, 90])
        ax.grid(axis="y", lw=0.4, color="#e5e8ea")
        ax = axes[1, j]
        benefit = r[r.total_change < -1e-6]
        harm = benefit.worst_zone_change > 1e-6
        ax.axhline(0, color=GREY, lw=0.8)
        for mask, c, mark, label in [
            (harm, NAVY, "o", "Origin-zone increase"),
            (~harm, TEAL, "s", "No origin-zone increase"),
        ]:
            t = benefit[mask]
            ax.scatter(
                -t.total_change,
                t.worst_zone_change,
                s=29,
                color=c,
                marker=mark,
                label=label,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
        ax.set(
            xlim=(-0.07, 2.65),
            ylim=(min(-0.6, benefit.worst_zone_change.min() - 0.15), 2.05),
            xlabel="System mean journey time saving (%)",
            ylabel="Largest origin-zone increase (%)",
        )
        ax.set_title(
            f"({chr(99 + j)})  {NAMES[net]} with a system saving",
            loc="left",
            fontweight="bold",
            fontsize=10,
            pad=10,
        )

        ax.grid(axis="y", lw=0.4, color="#e5e8ea")
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="o", color=NAVY, mfc="white", label="Sampled context")
        ]
        + axes[1, 1].get_legend_handles_labels()[0],
        loc="lower center",
        bbox_to_anchor=(0.53, -0.005),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.12, left=0.1, right=0.98, top=0.94)
    save(fig, "fig6_uncertainty_and_distribution")


def protection():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw={"wspace": 0.28})
    for j, net in enumerate(["grid", "sioux"]):
        ax = axes[j]
        r = P[(P.group == "uncertainty") & (P.network == net)]
        tols = [0, 1, 5, 10]
        counts = [
            int(((r.tolerance == t) & (r.selected_policy == "Kerbside")).sum()) for t in tols
        ]
        ax.barh(np.arange(4), counts, height=0.48, color=NAVY)
        for y, n in enumerate(counts):
            ax.text(n + 0.9, y, str(n), va="center", fontsize=9)
        ax.set_yticks(range(4), ["0", "1", "5", "10"])
        ax.invert_yaxis()
        ax.set_xlim(0, 55)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Contexts retaining Kerbside (out of 128)")
        ax.set_ylabel("Tolerance (%)")
        ax.set_title(
            f"({chr(97 + j)})  {NAMES[net]}", loc="left", fontsize=10, fontweight="bold", pad=12
        )
        ax.grid(axis="x", color="#e4e7e9", lw=0.5)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.22, top=0.83)
    save(fig, "fig7_protection_thresholds")


mechanisms()
budget_mechanism()
central()
dispersion()
uncertainty()
protection()
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), gridspec_kw={"wspace": 0.25})
fig.subplots_adjust(left=0.066, bottom=0.435, top=0.90, right=0.99)
data = read(ROOT / "comparisons/base.json")
for j, n in enumerate(nets):
    ax = axes[j]
    bs = [0.025] + B
    a = np.array(
        [
            [
                next(
                    x["sy"]
                    for x in data
                    if x["n"] == n and x["m"] == 1 and x["tau"] == t and x["b"] == b
                )
                for b in bs
            ]
            for t in T
        ]
    )
    limit = 3 if j == 0 else 40
    limit = max(limit, math.ceil(np.max(abs(a))))
    norm = TwoSlopeNorm(0, -limit, limit)
    cmap = LinearSegmentedColormap.from_list("service", ["#2f746b", "#fcfcfc", "#21465f"])
    im = ax.pcolormesh(
        range(7), range(5), a, cmap=cmap, norm=norm, edgecolors="#82939a", linewidth=0.5
    )
    marker = []
    for y, t in enumerate(T):
        for x, b in enumerate(bs):
            c = "white" if abs(a[y, x]) > 0.60 * limit else INK
            mark = 3600 * b / t >= 1440 / ns[n] - 1e-12
            ax.text(
                x + 0.5,
                y + 0.53,
                f"{a[y, x]:+.3f}".replace("-", "−"),
                color=c,
                fontsize=9,
                ha="center",
                va="center",
            )
            if mark:
                ax.scatter(x + 0.87, y + 0.165, marker="D", color=c, s=11)
                marker.append((t, b))
    assert len(marker) == 8
    ax.set_xticks(np.arange(6) + 0.5, ["2.5", "5", "10", "20", "40", "60"])
    ax.set_yticks(np.arange(4) + 0.5, ["5", "10", "30", "60"])
    ax.invert_yaxis()
    ax.set_ylabel("Equivalent occupation (approach-s)")
    ax.set_xlabel("Local budget (%)")
    ax.set_title(
        f"({chr(97 + j)})  {NAMES[n]}", loc="left", fontsize=11, fontweight="bold", pad=11
    )
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    pos = ax.get_position()
    ca = fig.add_axes([pos.x0 + 0.02, 0.245, pos.width - 0.04, 0.028])
    cb = fig.colorbar(im, cax=ca, orientation="horizontal", ticks=np.linspace(-limit, limit, 5))
    cb.set_label("System mean journey time change (%)", labelpad=3)
fig.legend(
    handles=[
        Line2D([], [], ls="", marker="D", ms=4, color=INK, label="Aerial service rate binds")
    ],
    loc="lower center",
    frameon=False,
    bbox_to_anchor=(0.53, 0.006),
)
save(fig, "fig5_budget")
fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.9))
for j, loader in enumerate([load_grid, load_sioux]):
    net = loader()
    ax = axes[j]
    six = pick_sites(net, 6)
    twelve = pick_sites(net, 12)
    for u, v in set(tuple(sorted(e)) for e in net.edges):
        x, y = zip(net.xy[u], net.xy[v])
        ax.plot(x, y, color="#b9c0c5", lw=0.8, zorder=1)
    for n in net.nodes:
        if n in six:
            kw = dict(marker="s", s=38, color=NAVY)
        elif n in twelve:
            kw = dict(marker="o", s=34, facecolors="white", edgecolors=TEAL, linewidths=1.1)
        else:
            kw = dict(marker="o", s=12, color=GREY)
        ax.scatter(*net.xy[n], zorder=3, **kw)
        if j == 0:
            offset = (6, 6)
        else:
            offset = {
                1: (-9, 6),
                2: (5, 6),
                3: (-11, 4),
                4: (-8, 6),
                5: (6, 6),
                6: (-11, 5),
                7: (6, 2),
                8: (-10, 6),
                9: (-12, 5),
                10: (5, -12),
                11: (-15, 6),
                12: (-17, 4),
                13: (-12, -11),
                14: (4, -12),
                15: (6, 6),
                16: (6, 6),
                17: (-15, -11),
                18: (6, -10),
                19: (6, -10),
                20: (6, -8),
                21: (-16, -9),
                22: (5, 6),
                23: (-15, 5),
                24: (-15, 6),
            }[n]
        ax.annotate(
            str(n),
            net.xy[n],
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            color=INK,
            bbox=dict(facecolor="white", pad=0.22, edgecolor="none"),
        )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "(a)  Synthetic grid" if j == 0 else "(b)  Sioux Falls network",
        loc="left",
        fontsize=10,
        fontweight="bold",
    )
handles = [
    Line2D([], [], ls="", marker="s", color=NAVY, label="First 6 sites"),
    Line2D([], [], ls="", marker="o", mfc="white", mec=TEAL, label="Next 6 sites"),
    Line2D([], [], ls="", marker="o", color=GREY, ms=4, label="Remaining nodes"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.subplots_adjust(left=0.01, right=0.985, top=0.90, bottom=0.13, wspace=0.09)
save(fig, "figS1_networks")
