"""Figures 1 and 2 of the Merton regret paper (NumPy, SciPy and Matplotlib).

Run:  python3 figures.py [outdir]     (default outdir: output/figs)
Writes fig-learning.pdf, fig-regret.pdf and figures_results.txt (the numbers quoted in the captions).
Every curve is exact: closed forms, or expectations computed by quadrature (mr_common). Nothing is simulated.
Units: annual episodes, T = 1 year, gamma = 1.
"""
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mr_common import Q, kappa, lower_bound_L, plugin_regret_curve, plugin_share
from paper_location import PAPER_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
_paper = os.path.join(HERE, PAPER_DIR)
OUT = os.path.join(_paper, "figs")

# Parameters of the figures (stated in the captions).
FIG1_TH, FIG1_DA, FIG1_DB, FIG1_YEARS = 0.5, (1, 3, 10, 30), (3, 10, 30), 1000
FIG2A_D, FIG2A_TH, FIG2A_N = 10, 0.5, 1000
FIG2B_D, FIG2B_TH, FIG2B_N = 5, 0.5, 100000

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
STYLES = [dict(color="0.0", ls="-"), dict(color="0.35", ls="--"),
          dict(color="0.55", ls="-."), dict(color="0.2", ls=":")]


def etp_crra_curve(d, s, Nmax):
    """Exact expected CRRA regret (gamma = 1, T = 1) of ETP(s, delta) as delta -> 0: an exploration episode
    costs s/2 (as cash does), a plug-in episode of cycle i costs d/(2i) (Theorem 2.13(a) and its proof)."""
    out = np.empty(Nmax)
    n, tot, i = 0, 0.0, 0
    while n < Nmax:
        i += 1
        for _ in range(d):
            if n >= Nmax:
                break
            tot += s / 2; out[n] = tot; n += 1
        for _ in range(math.ceil(s * i)):
            if n >= Nmax:
                break
            tot += d / (2 * i); out[n] = tot; n += 1
    return out


def figure_learning():
    th = FIG1_TH
    s = th * th
    years = np.unique(np.round(np.logspace(0, np.log10(FIG1_YEARS), 40)).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    for st, d in zip(STYLES, FIG1_DA):
        ax[0].plot(years, [plugin_share(d, th, float(t)) for t in years], label=f"$d={d}$", **st)
    ax[0].axhline(0.9, color="0.75", lw=0.6); ax[0].axhline(0.5, color="0.75", lw=0.6)
    ax[0].set_xscale("log"); ax[0].set_ylim(-0.05, 1.02)
    ax[0].set_xlabel("years of data"); ax[0].set_ylabel(r"$\mathbb{E}\,\mathrm{SR}/\mathrm{SR}^*$")
    ax[0].set_title(rf"(a) Share of the oracle Sharpe ratio, $|\theta|={th:g}$", fontsize=9)
    ax[0].legend(loc="upper left")

    t = np.logspace(0, np.log10(FIG1_YEARS), 400)
    oracle = s / 2
    for st, d in zip(STYLES[1:], FIG1_DB):
        ax[1].plot(t, 0.5 * (s - d / t), label=f"$d={d}$", **st)   # Corollary 2.11 with gamma = 1
        ax[1].plot([d / s], [0], "o", ms=3, color=st["color"])
    ax[1].axhline(oracle, color="0.0", lw=0.8)
    ax[1].text(1.2, oracle + 0.007, r"oracle $|\theta|^2/2$", fontsize=8)
    ax[1].axhline(0.0, color="0.75", lw=0.6)
    ax[1].text(1.2, 0.007, "cash", fontsize=8, color="0.4")
    ax[1].set_xscale("log"); ax[1].set_ylim(-0.3, oracle + 0.035)
    ax[1].set_xlabel("years of data")
    ax[1].set_ylabel("CE growth over cash")
    ax[1].set_title(r"(b) Log utility: breakeven at $d/|\theta|^2$ years", fontsize=9)
    ax[1].legend(loc="lower right")
    fig.savefig(os.path.join(OUT, "fig-learning.pdf"))
    plt.close(fig)


def figure_regret():
    res = {}
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    d, th, Nmax = FIG2A_D, FIG2A_TH, FIG2A_N
    s = th * th
    N = np.arange(1, Nmax + 1)
    reg = plugin_regret_curve(d, th, Nmax)                      # exact expected plug-in regret, phi_1 = 0
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, Nmax))])
    lower = np.cumsum([lower_bound_L(d, th, n) for n in N])      # sum of L_n, Theorem 2.6(a)
    ax[0].plot(N, kappa(s, d) * H, label=r"$\kappa\,H_{N-1}$", **STYLES[1])
    ax[0].plot(N, reg, label="plug-in", **STYLES[0])
    ax[0].plot(N, lower, label="lower bound on the sphere", **STYLES[2])
    ax[0].set_xscale("log")
    ax[0].set_xlabel("episodes (years) $N$"); ax[0].set_ylabel("Sharpe-ratio regret")
    ax[0].set_title(rf"(a) Burn-in, then slope $\kappa$ ($d={d}$, $|\theta|={th:g}$)", fontsize=9)
    ax[0].legend(loc="upper left")
    res["2a"] = dict(Qd=float(Q(s)) * d, reg=reg, lower=lower, kH=kappa(s, d) * H)

    d, th, Nmax = FIG2B_D, FIG2B_TH, FIG2B_N
    s = th * th
    N = np.arange(1, Nmax + 1)
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, Nmax))])
    price = s / 2 + d / 2 * H[N - 1]                              # Theorem 2.10(a), gamma = 1
    etp = etp_crra_curve(d, s, Nmax)
    nu = 1 + np.sqrt(2 * N / s)
    etp_bound = d / 2 * (2 * s * nu + 1 + np.log(nu))             # Theorem 2.13(a), delta -> 0
    ax[1].plot(N, etp_bound, label="wealth only: upper bound", **STYLES[2])
    ax[1].plot(N, etp, label="wealth only: explore-then-plug-in", **STYLES[0])
    ax[1].plot(N, price, label="prices: plug-in", **STYLES[1])
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("episodes (years) $N$"); ax[1].set_ylabel("CRRA regret ($\\gamma=1$)")
    ax[1].set_title(rf"(b) CRRA, prices vs. wealth, $d={d}$", fontsize=9)
    ax[1].legend(loc="upper left")
    fig.savefig(os.path.join(OUT, "fig-regret.pdf"))
    plt.close(fig)
    above = np.nonzero(etp > price)[0]
    res["2b"] = dict(price=price, etp=etp, bound=etp_bound, cross=int(above[0]) + 1,
                     stays_above=bool(np.all(etp[above[0]:] > price[above[0]:])),
                     below_bound=bool(np.all(etp <= etp_bound)))
    return res


def caption_numbers():
    """The numbers quoted in the caption of Figure 2, without plotting."""
    s = FIG2A_TH**2
    s2 = FIG2B_TH**2
    N = np.arange(1, FIG2B_N + 1)
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, FIG2B_N))])
    price = s2 / 2 + FIG2B_D / 2 * H[N - 1]
    etp = etp_crra_curve(FIG2B_D, s2, FIG2B_N)
    above = np.nonzero(etp > price)[0]
    return dict(Qd=float(Q(s)) * FIG2A_D, cross=int(above[0]) + 1,
                stays_above=bool(np.all(etp[above[0]:] > price[above[0]:])),
                fig1_th=FIG1_TH, fig2a=(FIG2A_D, FIG2A_TH), fig2b=(FIG2B_D, FIG2B_TH))


def run_all():
    os.makedirs(OUT, exist_ok=True)
    figure_learning()
    res = figure_regret()
    a, b = res["2a"], res["2b"]
    out = [f"Figure 2(a): d={FIG2A_D}, |theta|={FIG2A_TH}: Qd = {a['Qd']:.2f}; plug-in regret at N=10,100,1000: "
           + " ".join(f"{a['reg'][N - 1]:.2f}" for N in (10, 100, 1000))
           + "; lower bound: " + " ".join(f"{a['lower'][N - 1]:.2f}" for N in (10, Q_round(a['Qd']), 100, 1000))
           + f" (at N=10, {Q_round(a['Qd'])}, 100, 1000); plug-in at N={Q_round(a['Qd'])}: {a['reg'][Q_round(a['Qd']) - 1]:.2f}",
           f"Figure 2(b): d={FIG2B_D}, |theta|={FIG2B_TH}: N=1e4: prices {b['price'][9999]:.2f}, ETP {b['etp'][9999]:.2f}; "
           f"N=1e5: prices {b['price'][-1]:.2f}, ETP {b['etp'][-1]:.2f}; ETP regret exceeds the price regret from "
           f"N = {b['cross']} on (stays above: {b['stays_above']}); ETP below its bound everywhere: {b['below_bound']}"]
    return res, out


def Q_round(x):
    return int(round(x))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        OUT = sys.argv[1]
    res, out = run_all()
    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "figures_results.txt"), "w") as f:
        f.write(text)
    print(text)
