"""Shared graphical settings and figure numbering."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "work"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True, parents=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": "#252b30",
        "axes.labelcolor": "#252b30",
        "axes.edgecolor": "#505860",
        "xtick.color": "#505860",
        "ytick.color": "#505860",
    }
)
INK = "#252b30"
NAVY = "#284c63"
TEAL = "#477b78"
GREY = "#7e878d"
LIGHT = "#eef1f2"
PALE = "#e0e9e8"
names = {
    "fig1": 1,
    "fig2": 2,
    "fig3": 3,
    "fig4": 4,
    "fig6": 5,
    "fig9": 7,
    "figS1": 8,
    "fig5": 9,
    "fig7": 10,
}


def save(fig, name):
    fig.savefig(
        OUT / ("Figure %d.pdf" % names[name.split("_")[0]]),
        bbox_inches="tight",
        pad_inches=0.055,
        facecolor="white",
        metadata={"Creator": None, "Producer": None, "CreationDate": None},
    )
    plt.close(fig)
