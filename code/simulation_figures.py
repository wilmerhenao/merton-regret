"""Section 8 of the Merton regret paper. Run python3 simulation_figures.py [output_directory].

Figures 3, 4 and 6 use the same quadrature and bounds as the tables and text. Figure 5
uses the same random streams as wealth_only.py, recording additional horizons without
changing the draws. T = 1 throughout. No results files or external data are inputs.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np

import etp_wealth_only as etp
import mr_common as mc
import quadrature_tables as tables
import wealth_only as wealth
from paper_location import PAPER_DIR
from figure_style import DARK, GRID, INK, MID, STYLE, heading, log_time, save


def loss_components():
    """With its direction fixed, the plug-in rule can at best attain the ray optimum."""
    m = np.unique(np.r_[np.geomspace(1, 1000, 110).round().astype(int), 9, 99, 999])
    rows = {}
    for d in (1, 3, 10):
        th = tables.BURNIN_TH
        total = m * np.array([mc.plugin_loss(d, th, i + 1) for i in m])
        direction = m * np.array([mc.lower_bound_L(d, th, i + 1) for i in m])
        if np.any(direction < -1e-10) or np.any(direction > total + 1e-10):
            raise ArithmeticError("The optimal leverage must weakly improve on the plug-in rule")
        rows[d] = (m, total, np.maximum(0, direction), mc.kappa(th**2, d))
    return rows


def calendar():
    dims = np.arange(2, 31)
    signals = np.linspace(.2, .8, 25).round(3)
    share = np.array([[mc.plugin_share(d, th, tables.YEARS_SHARE_AT) for d in dims] for th in signals])
    years = {th: np.array([mc.first_year_at_least(d, th, tables.YEARS_LEVEL) for d in dims])
             for th in tables.YEARS_TH}
    return dims, signals, share, years


def observation():
    ns = np.unique(np.r_[np.geomspace(1, wealth.N, 155).round().astype(int), wealth.CHECKPOINTS])
    runs = wealth.simulate(ns)
    means = {mode: x.mean(axis=0) for mode, x in runs.items()}
    means["price"] = mc.plugin_regret_curve(wealth.D, np.sqrt(wealth.S), wealth.N)[ns - 1]
    return ns, means, {mode: x[:, -1] for mode, x in runs.items()}


def bound_ratios():
    return {crit: np.array([[etp.bound(d, s, n, crit) / etp.exact_regret(d, s, n, crit)
                             for s in etp.SS for n in etp.NS] for d in etp.DS])
            for crit in ("crra", "sr")}


def key(fig, handles):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 0), ncol=len(handles),
               columnspacing=1.7, handlelength=2.1, handletextpad=.6, borderaxespad=0)


def plot_components(rows):
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.78))
    fig.subplots_adjust(left=.085, right=.96, bottom=.295, top=.86, wspace=.35)
    for ax, (d, row), letter, ymax in zip(axes, rows.items(), "abc", (.84, 3, 12)):
        m, total, direction, limit = row
        heading(ax, letter, f"{d} asset" + ("s" if d > 1 else ""))
        ax.fill_between(m, 0, direction, color="0.52", lw=0)
        ax.fill_between(m, direction, total, color="0.87", lw=0)
        ax.plot(m, total, color=INK, lw=1.55)
        ax.axhline(limit, color="0.19", ls=(0, (4, 2)), lw=1.25)
        at = np.isin(m, (9, 99, 999))
        ax.plot(m[at], total[at], "o", mfc="white", mec=INK, mew=1.0, ms=4, clip_on=False, zorder=4)
        log_time(ax, 1000, "")
        ax.set_ylim(0, ymax)
        ax.set_yticks(np.arange(5)*.2 if d == 1 else np.linspace(0, ymax, 4))
    axes[0].set_ylabel(r"Scaled loss   $m\,\mathrm{E}\,\ell_{m+1}$")
    axes[1].set_xlabel(r"Years of data, $m=n-1$")
    key(fig, [Patch(color="0.52", label="Direction"), Patch(color="0.87", label="Leverage"),
              Line2D([], [], color=INK, marker="o", mfc="white", ms=4, label="Plug-in loss"),
              Line2D([], [], color="0.19", ls="--", lw=1.1, label=r"Limit $\kappa$")])
    return fig


def plot_calendar(data):
    d, th, share, years = data
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 2.84))
    fig.subplots_adjust(left=.085, right=.98, top=.86, bottom=.21, wspace=.39)
    heading(a, "a", "Oracle share after 20 years")
    a.grid(False)
    cm = LinearSegmentedColormap.from_list("share", ["0.12", "0.99"])
    field = a.contourf(d, th, share, levels=np.linspace(0, 1, 21), cmap=cm)
    field.set_edgecolor("face")  # avoid hairlines between adjacent vector polygons
    field.set_linewidth(.15)
    levels = [.2, .4, .6, .8]
    contour = a.contour(d, th, share, levels, colors=["white", "white", INK, INK], linewidths=.95)
    a.clabel(contour, fmt=lambda v: f"{v:.0%}", fontsize=9.4, inline_spacing=2)
    a.plot(10, .5, marker="o", ms=5, mfc="white", mec=INK, mew=1)
    a.set_yticks([.2, .3, .4, .5, .6, .7, .8])
    a.set_ylabel(r"Tangency Sharpe ratio, $|\theta|$")
    heading(b, "b", "Time to 90% of the oracle")
    for (signal, y), color, ls in zip(years.items(), (INK, MID, DARK), ("-", "--", "-.")):
        b.plot(d, y, color=color, ls=ls, lw=1.8)
        at = np.isin(d, tables.YEARS_D)
        b.plot(d[at], y[at], "o", ms=4.4, mfc=color, mec="white", mew=.7)
        b.annotate(rf"$|\theta|={signal:g}$", (d[-1], y[-1]), (5, 0), textcoords="offset points",
                   color=color, va="center", fontsize=9.3)
    b.set_ylabel("Years of data")
    b.set_ylim(0, 1600)
    b.set_yticks(range(0, 1601, 400), ["0", "400", "800", "1,200", "1,600"])
    b.set_xlim(2, 41)
    a.set_xlim(d[0], d[-1])
    for ax in (a, b):
        ax.set_xticks([2, 5, 10, 15, 20, 25, 30])
        ax.set_xlabel(r"Assets, $d$")
    return fig


def plot_observation(data):
    ns, means, terminal = data
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 3.05))
    fig.subplots_adjust(left=.105, right=.98, top=.87, bottom=.26, wspace=.37)
    heading(a, "a", "Mean cumulative regret")
    heading(b, "b", "Regret at 20,000 episodes")
    marks = np.isin(ns, wealth.CHECKPOINTS)
    handles = []
    for mode, label, color, ls, marker in [
        ("price", "Prices", INK, "-", "o"), ("explore", "Wealth, exploring", MID, "--", "s"),
        ("greedy", "Wealth, greedy", DARK, "-.", "^"),
    ]:
        a.plot(ns, means[mode], color=color, lw=1.8, ls=ls)
        a.plot(ns[marks], means[mode][marks], marker, ms=4.4, color=color, mec="white", mew=.6)
        handles.append(Line2D([], [], lw=1.8, ls=ls, color=color, marker=marker, ms=4, label=label))
        x = np.sort(terminal[mode])
        y = np.arange(len(x), -1, -1) / len(x)
        # At a fixed threshold the exceedance indicators are Bernoulli across runs.
        x, y = np.r_[1, x, 30000], np.r_[y, 0]
        margin = 2 * np.sqrt(y * (1 - y) / len(terminal[mode]))
        b.fill_between(x, np.maximum(0, y-margin), np.minimum(1, y+margin),
                       step="post", color="0.80", linewidth=0, zorder=1)
        b.step(x, y, where="post", color=color, lw=1.5, ls=ls)
        b.plot(np.median(terminal[mode]), .5, marker, ms=5.2, mec="white", mew=.6, color=color, zorder=4)
    log_time(a, 30000, r"Episodes, $N$")
    log_time(b, 30000, "Cumulative regret")
    a.set_yscale("log")
    a.set_ylim(1, 20000)
    a.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    a.yaxis.set_minor_locator(NullLocator())
    b.set_ylim(-.015, 1.015)
    b.set_yticks([0, .25, .5, .75, 1])
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set_ylabel("Share above threshold")
    key(fig, handles)
    return fig


def plot_bounds(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.04))
    fig.subplots_adjust(left=.068, right=.996, top=.65, bottom=.04, wspace=.18)
    for ax, (criterion, grid), title, high in zip(
            axes, data.items(), ("(a)  CRRA utility", "(b)  Sharpe ratio"),
            (1.7, 25)):
        ax.set_title(title, loc="left", fontsize=9.1, weight="bold", fontfamily="DejaVu Sans", pad=34)
        cmap = LinearSegmentedColormap.from_list("ratio", ["0.96", "0.18"], gamma=1.15)
        low = 1 if criterion == "crra" else 9
        ax.pcolormesh(grid, cmap=cmap, vmin=low, vmax=high, edgecolors="white", lw=1.6)
        ax.set_ylim(3, 0)
        ax.set_xticks(np.arange(4)+.5, [f"{n:,}" for n in etp.NS]*2)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(3)+.5, [str(d) for d in etp.DS])
        ax.tick_params(length=0, pad=3)
        ax.set_ylabel(r"Assets, $d$")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axvline(2, color="white", lw=4)
        for j, s in enumerate(etp.SS):
            ax.plot([.5*j+.005, .5*j+.495], [1.19]*2, transform=ax.transAxes, color=GRID, lw=.85, clip_on=False)
            ax.text(.25+.5*j, 1.225, rf"$s={s:g}$", ha="center", va="bottom", transform=ax.transAxes)
        for (i, j), value in np.ndenumerate(grid):
            text = f"{value:.2f}" if criterion == "crra" else f"{value:.1f}"
            ax.text(j+.5, i+.5, text+"×", ha="center", va="center", weight="bold", fontsize=9.4,
                    color="white" if (value-low)/(high-low) > .62 else INK)
    return fig


PLOTS = {
    "fig-loss-components": (loss_components, plot_components),
    "fig-calendar": (calendar, plot_calendar),
    "fig-observation": (observation, plot_observation),
    "fig-bounds": (bound_ratios, plot_bounds),
}


def render(name, data, out):
    with plt.rc_context(STYLE):
        fig = PLOTS[name][1](data)
        save(fig, out / (name + ".pdf"))
        plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / PAPER_DIR / "figs"
    out.mkdir(exist_ok=True, parents=True)
    for name, (calculate, _) in PLOTS.items():
        print(f"Drawing {name}")
        render(name, calculate(), out)
