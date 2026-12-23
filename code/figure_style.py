"""Grayscale vector graphics for both manuscript layouts."""
from matplotlib.ticker import NullLocator

INK, MID, DARK, GRID = "0.06", "0.41", "0.22", "0.87"
LINES = ((INK, "-"), (MID, "--"), (DARK, "-."), ("0.31", ":"))
STYLE = {
    "font.family": "STIXGeneral", "font.size": 10, "mathtext.fontset": "stix",
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "axes.edgecolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "legend.frameon": False, "legend.fontsize": 9.2, "pdf.fonttype": 42, "pdf.compression": 9,
    "axes.axisbelow": True, "axes.labelpad": 3, "lines.solid_capstyle": "round", "lines.linewidth": 1.5,
}


def heading(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontsize=9.1, weight="bold",
                 fontfamily="DejaVu Sans", pad=8)
    ax.grid(axis="y", color=GRID, lw=.55)


def log_time(ax, last, label):
    ax.set_xscale("log")
    ax.set_xlim(1, last)
    ticks = [10**i for i in range(6) if 10**i <= last]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(label)


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
