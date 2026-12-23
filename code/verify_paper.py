"""Recompute every number printed in the numerical parts of the paper and compare it with the .tex source.

For each claim the script finds the printed value in the paper source (paper_location.py) (by a pattern around it),
recomputes it with the replication scripts, and checks agreement to the printed precision (half a unit in the
last printed digit, unless a wider tolerance is listed, as for "about forty years"). The three tables
in the reference copy must equal what the scripts produce now. Exit status 1 on any mismatch.

Exact numbers are recomputed deterministically; simulated numbers are recomputed with the same seeds, so they
must agree to the printed digit as well.
Run: python3 verify_paper.py            (about three minutes; reruns every simulation)
     python3 verify_paper.py --no-sim   (skip the Monte Carlo checks; exact numbers only, about a minute)
"""
import math
import os
import re
import sys

import numpy as np

import bessel_prior
import etp_wealth_only
import figures
import mr_common as mc
import paper_location
import quadrature_tables
import simulation_figures as simfig
import wealth_only

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, getattr(paper_location, "REFERENCE_DIR", paper_location.PAPER_DIR))
TEX_PATH = os.path.join(PAPER, paper_location.TEX_NAME)
NO_SIM = "--no-sim" in sys.argv

RAW = open(TEX_PATH).read()
TEX = re.sub(r"\\input\{(tables/[^}]+)\}", lambda m: open(os.path.join(PAPER, m.group(1))).read(), RAW)
TEX = re.sub(r"(?m)^%.*\n", "", TEX)
TEX = re.sub(r"\s+", " ", TEX)

rows, failures = [], []


def grab(pattern, n=1):
    """The groups of the unique match of pattern in the paper (whitespace-normalized)."""
    ms = list(re.finditer(pattern, TEX))
    if len(ms) != 1:
        raise LookupError(f"pattern matched {len(ms)} times: {pattern}")
    return ms[0].groups()[:n] if n > 1 else ms[0].group(1)


def check(label, printed, computed, tol=None, kind="exact"):
    """Compare a printed number (string) with a computed value."""
    p = float(printed)
    if tol is None:
        dec = len(printed.split(".")[1]) if "." in printed else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
    ok = abs(p - computed) <= tol
    rows.append((label, printed, f"{computed:.6g}", f"{tol:.3g}", kind, "ok" if ok else "MISMATCH"))
    if not ok:
        failures.append(label)


def check_true(label, cond, detail, kind="exact"):
    rows.append((label, "-", detail, "-", kind, "ok" if cond else "MISMATCH"))
    if not cond:
        failures.append(label)


def claim(label, pattern, computed, tol=None, kind="exact"):
    try:
        check(label, grab(pattern), computed, tol, kind)
    except LookupError as e:
        rows.append((label, "not found", f"{computed:.6g}", "-", kind, "MISMATCH"))
        failures.append(label + " (" + str(e) + ")")


def table_file(name, text):
    path = os.path.join(PAPER, "tables", name)
    cur = open(path).read() if os.path.exists(path) else ""
    check_true(f"table file {name} up to date", cur == text, "regenerated text equals file")
    check_true(f"table file {name} is input in the paper", f"\\input{{tables/{name}}}" in RAW, "\\input present")


def section(title):
    rows.append((f"--- {title}", "", "", "", "", ""))


# ------------------------------------------------------------------------------------------- quadrature
section("Quadrature accuracy (Section 8 states agreement with adaptive quadrature to nine digits)")
for d_, th_, t_ in [(10, 0.7, 108.0), (2, 1.0, 1.0), (30, 0.5, 20.0)]:
    a_, b_ = mc.expected_sr(d_, th_, t_), mc.expected_sr_adaptive(d_, th_, t_)
    check_true(f"expected_sr vs dblquad at d={d_}, |theta|={th_}, t={t_:g}", abs(a_ - b_) < 1e-9, f"diff {abs(a_ - b_):.1e}")
check_true("Sec 8 text: 'agrees with adaptive quadrature to nine digits'", "agrees with adaptive quadrature to nine digits" in TEX, "text")

# ------------------------------------------------------------------------------------------- introduction
section("Introduction and Corollary 2.11")
q, qout = quadrature_tables.run_all()
it = q["intro"]
claim("intro: breakeven years, d=10, |theta|=0.5", r"growth matches that of cash after \$(\d+)\$ years", it["breakeven"])
claim("intro: first year with half the oracle SR", r"reaches half the oracle value after \$(\d+)\$ years", it["half"], tol=0)
claim("intro: first year with 90% of the oracle SR", r"\$90\\%\$ after \$(\d+)\$ years", it["y90"], tol=0)
check_true("intro: three factors breakeven 'twelve years'", "falls to twelve years" in TEX and it["factors3"] == 12, "3/0.25 = 12")
check_true("intro: thirty assets 'a hundred and twenty'", "rises to a hundred and twenty" in TEX and it["assets30"] == 120, "30/0.25 = 120")
check_true("intro: calendar example uses the stated calibration",
           "With ten assets, a tangency Sharpe ratio of $0.5$ and annual episodes" in TEX
           and it["breakeven"] == 10 / 0.5**2, "d=10, |theta|=0.5, T=1")

# ------------------------------------------------------------------------------------------- CRRA examples
section("CRRA examples (Theorem 2.10, Section 5)")
bp, _ = bessel_prior.run_all()
(lo10, up10), (lo100, up100) = bp["example"][10][1:], bp["example"][100][1:]
p = grab(r"the two bounds in \(c\) are \$([\d.]+)\$ and \$([\d.]+)\$ for \$d=10\$, and \$([\d.]+)\$ and \$([\d.]+)\$ for \$d=100\$", 4)
for lab, pv, cv in zip(["lower d=10", "upper d=10", "lower d=100", "upper d=100"], p, [lo10, up10, lo100, up100]):
    check(f"Thm 2.10(c) example: {lab}", pv, cv)
p = grab(r"the plug-in rule loses \$([\d.]+)\$ in log certainty equivalent, cash loses \$([\d.]+)\$, and the shrinkage rule with \$\\tau=d/\|\\theta\|\^2\$ loses \$([\d.]+)\$", 3)
check("shrinkage example: plug-in, d=10, N=10", p[0], mc.crra_plugin_regret(10, 0.5, 10))
check("shrinkage example: cash", p[1], mc.crra_cash_regret(0.5, 10))
check("shrinkage example: shrinkage tau=d/|theta|^2", p[2], mc.crra_shrink_regret(10, 0.5, 10, tau=10 / 0.25))
p = grab(r"Direct evaluation gives \$2j_\{d/2-1,1\}-d=([\d.]+)\$, \$([\d.]+)\$, \$([\d.]+)\$, \$([\d.]+)\$ for \$d=1,2,3,4\$", 4)
for d, pv, cv in zip(range(1, 5), p, bp["small"]):
    check(f"proof of Thm 2.10: 2j-d at d={d}", pv, cv)
A1, C1, C2 = bp["coef"]
claim("proof of Thm 2.10: a_1", r"where \$a_1\\approx-([\d.]+)\$", A1)
# The proof rounds the Qu-Wong coefficients up, which keeps the inequality valid: printed >= true, within 1e-4.
for lab, pat, true in [("1.85576 >= |a_1| 2^(-1/3)", r"j_\{\\nu,1\}<\\nu\+([\d.]+)\\,\\nu\^\{1/3\}", C1),
                       ("1.03316 >= (3/20) a_1^2 2^(1/3)", r"\\nu\^\{1/3\}\+([\d.]+)\\,\\nu\^\{-1/3\}\$\. So", C2),
                       ("3.7116 >= 2 x 1.85576", r"2j_\{\\nu,1\}-d<([\d.]+)\\,\\nu\^\{1/3\}", 2 * 1.85576),
                       ("2.0664 >= 2 x 1.03316", r"\\nu\^\{1/3\}\+([\d.]+)\\,\\nu\^\{-1/3\}-2", 2 * 1.03316)]:
    v = float(grab(pat))
    check_true(f"proof of Thm 2.10: {lab} (rounded up)", true <= v <= true + 1e-4, f"true {true:.7f}, printed {v}")
viol, worst, _ = bp["qw"]
check_true("proof of Thm 2.10: (2j-d)/d^(1/3) <= 3 numerically", viol == 0 and worst <= 3, f"violations {viol}, max {worst:.3f}")

# ------------------------------------------------------------------------------------------- Remark 3.7
section("Remark 3.7 (learning curve)")
lo, hi, sh = q["remark"]
p = grab(r"Numerically \$\\rho_d\(\\sqrt d\)\\in\[([\d.]+),([\d.]+)\]\$ for \$2\\le d\\le100\$", 2)
check_true("Remark 3.7: rho_d(sqrt d) range contains computed range", float(p[0]) <= lo and hi <= float(p[1])
           and lo - float(p[0]) < 1e-3 and float(p[1]) - hi < 1e-3, f"computed [{lo:.4f}, {hi:.4f}]")
claim("Remark 3.7: 'about 71%'", r"captures about \$(\d+)\\%\$ of the oracle Sharpe ratio", 100 * (lo + hi) / 2, tol=1)
dims = ",".join(map(str, sh))
check_true("Remark 3.7: share 'about two thirds' at s=0.25 after d/s episodes",
           f"the share is about two thirds by quadrature for $d={dims}$" in TEX
           and all(abs(v - 2 / 3) < 0.015 for v in sh.values()), ", ".join(f"{v:.3f}" for v in sh.values()))

# ------------------------------------------------------------------------------------------- figures
section("Figures 1 and 2")
fc = figures.caption_numbers()
claim("Fig 2 caption: burn-in Qd", r"burn-in lasts \$Qd\\approx(\d+)\$ years", fc["Qd"], tol=0.5)
claim("Fig 2: last year with ETP regret below price regret", r"for the first \$(\d+)\$ years the wealth-only", fc["cross"] - 1, tol=0)
claim("Fig 2: first N with ETP regret above price regret", r"From \$N=(\d+)\$ on its expected regret is higher", fc["cross"], tol=0)
check_true("Fig 2(b): ETP stays above the price regret after the crossing", fc["stays_above"], "checked up to N = 1e5")
check_true("Fig 1 caption: |theta| = 0.5", fc["fig1_th"] == 0.5 and "oracle Sharpe ratio, $|\\theta|=0.5$, computed by quadrature" in TEX, "figures.FIG1_TH")
fig2 = grab(r"\\caption\{((?:(?!\\caption).)*?)\}\\label\{fig:regret\}")
check_true("Fig 2(a) caption: d=10, |theta|=0.5", fc["fig2a"] == (10, 0.5)
           and r"(a) plug-in rule with $d=10$, $|\theta|=0.5$" in fig2.lower(), "figures.FIG2A_*")
check_true("Fig 2(b) caption: d=5, |theta|=0.5", fc["fig2b"] == (5, 0.5)
           and r"$\gamma=1$, $d=5$, $|\theta|=0.5$" in fig2, "figures.FIG2B_*")

# ------------------------------------------------------------------------------------------- Section 8
section("Section 8: Tables 2 and 3 (exact)")
table_file("tab-burnin.tex", quadrature_tables.burnin_table(q["burnin"]))
table_file("tab-years.tex", quadrature_tables.years_table(q["years"]))
r10 = q["burnin"][1]
claim("Sec 8: increase of regret N=100 -> 1000, d=10", r"regret rises by \$([\d.]+)\$ from \$N=100\$", r10["reg"][2] - r10["reg"][1])
claim("Sec 8: kappa log 10, d=10", r"against \$\\kappa\\log10=([\d.]+)\$", r10["kappa"] * math.log(10))
y = {(r["d"], r["th"]): r for r in q["years"]}
for (d, th), r in y.items():
    check_true(f"Table 3 ({d}, {th}): share crosses 0.9 exactly at the printed year", r["below"] < 0.9 <= r["at"],
               f"share {r['below']:.6f} at {r['y90'] - 1}, {r['at']:.6f} at {r['y90']}")

section("Section 8: ETP (exact)")
erows, _ = etp_wealth_only.run_all() if not NO_SIM else (None, None)
if erows is None:
    erows = [dict(crit=c, ratio=etp_wealth_only.bound(d, s, N, c) / etp_wealth_only.exact_regret(d, s, N, c))
             for c in ("sr", "crra") for d in etp_wealth_only.DS for s in etp_wealth_only.SS for N in etp_wealth_only.NS]
rc = [r["ratio"] for r in erows if r["crit"] == "crra"]
rs = [r["ratio"] for r in erows if r["crit"] == "sr"]
p = grab(r"The CRRA bound exceeds it by a factor between \$([\d.]+)\$ and \$([\d.]+)\$", 2)
check("Sec 8: ETP CRRA bound/regret, min", p[0], min(rc))
check("Sec 8: ETP CRRA bound/regret, max", p[1], max(rc))
p = grab(r"The Sharpe-ratio bound exceeds it by a factor between \$(\d+)\$ and \$(\d+)\$", 2)
check("Sec 8: ETP Sharpe bound/regret, min", p[0], min(rs))
check("Sec 8: ETP Sharpe bound/regret, max", p[1], max(rs))
check_true("Sec 8: ETP below both bounds in all 24 cases", all(r > 1 for r in rc + rs), "bound/regret > 1")
claim("Sec 9: CRRA rule within a factor of 1.7 of its bound", r"its expected regret is within a factor of \$([\d.]+)\$ of the upper bound", max(rc), tol=0.05)
claim("Sec 9: (a) vs (b) leading constants, 32 pi", r"differ by the factor \$32\\pi d/\(d-1\)\$, about \$(\d+)\$", 32 * math.pi, tol=1)

section("Section 8: Figures 3 to 6")
for name in simfig.PLOTS:
    check_true(f"{name} linked and present", f"figs/{name}.pdf" in RAW
               and os.path.isfile(os.path.join(PAPER, "figs", name + ".pdf")), "PDF")
components = simfig.loss_components()
for d, (m, total, direction, limit) in components.items():
    check_true(f"Fig 3: direction below total, d={d}", np.all((0 <= direction) & (direction <= total + 1e-10))
               and np.isclose(limit, mc.kappa(0.25, d)), "ray optimum and limit")
dims, signals, shares, years90 = simfig.calendar()
check_true("Fig 4: plotted grid agrees with Table 3",
           all(np.isclose(shares[list(signals).index(th), list(dims).index(d)], row["share"])
               and years90[th][list(dims).index(d)] == row["y90"] for (d, th), row in y.items()), "nine markets")
p = grab(r"oracle Sharpe ratio from \$(\d+)\$ years to \$(\d+)\$", 2)
for d, printed in zip((10, 5), p):
    check(f"Fig 4: time to 90% at d={d}, |theta|=0.5", printed, y[d, 0.5]["y90"], tol=0)
ratios = simfig.bound_ratios()
check_true("Fig 6: every bound / regret cell agrees with ETP", np.allclose(ratios["sr"].ravel(), rs)
           and np.allclose(ratios["crra"].ravel(), rc), "24 cases")
claim("Sec 8: limiting greedy loss", r"\\,du\\approx(\d+\.\d+)", wealth_only.greedy_floor())

section("Section 8: wealth-only, prices observed (exact)")
ex = mc.plugin_regret_curve(2, 1.0, 20000)
p = grab(r"the expected regret grows from \$([\d.]+)\$ to \$([\d.]+)\$ when prices are observed \(exact\)", 2)
check("Sec 8: price-observing plug-in regret, N=1000", p[0], ex[999])
check("Sec 8: price-observing plug-in regret, N=20000", p[1], ex[19999])

if not NO_SIM:
    import check_constants
    section("Simulated: Section 8 checks and Table 1 (Monte Carlo, seeded)")
    cres, _ = check_constants.run_all()
    exact, mcv, se = cres["euler"]
    p = grab(r"\(\$([\d.]+)\$ against \$([\d.]+)\$, standard error \$([\d.]+)\$\)", 3)
    check("Sec 8: SR closed form (Euler check)", p[0], exact)
    check("Sec 8: Euler Monte Carlo SR", p[1], mcv, kind="simulated")
    check("Sec 8: Euler standard error", p[2], se, kind="simulated")
    m, se, exact = cres["crra"]
    p = grab(r"simulated CRRA regret of the plug-in rule is \$([\d.]+)\\pm([\d.]+)\$ over \$2\\times10\^4\$ paths, against \$([\d.]+)\$", 3)
    check("Sec 8: CRRA d=3 simulated mean", p[0], m, kind="simulated")
    check("Sec 8: CRRA d=3 standard error", p[1], se, kind="simulated")
    check("Sec 8: CRRA d=3 exact (Thm 2.10(a))", p[2], exact)
    check_true("Sec 8: CRRA simulation within 3 s.e. of exact", abs(m - exact) <= 3 * se, f"{abs(m - exact) / se:.2f} s.e.", "simulated")
    table_file("tab-kappa.tex", check_constants.kappa_table(cres["kappa"]))
    z = max(abs(mm - e) / s_ for _, _, _, cells in cres["kappa"] for mm, s_, e in cells)
    smax = max(s_ for _, _, _, cells in cres["kappa"] for _, s_, _ in cells)
    claim("Table 1 caption: MC agrees within X s.e.", r"agrees with every entry within \$([\d.]+)\$ standard errors", z, tol=0.1, kind="simulated")
    check_true("Table 1 caption: MC agrees within the printed number of s.e.", z <= float(grab(r"within \$([\d.]+)\$ standard errors")), f"{z:.2f}", "simulated")
    claim("Table 1 caption: largest s.e.", r"the largest standard error is \$([\d.]+)\$", smax, kind="simulated")
    check_true("Table 1: kappa column equals eq. (2.2)", all(abs(k - mc.kappa(sh_ * sh_, d)) < 1e-12 for d, sh_, k, _ in cres["kappa"]), "closed form")
    for d, th, k, cells in cres["kappa"]:
        if th == 0.5:
            m, total, _, limit = components[d]
            check_true(f"Fig 3: markers agree with Table 1, d={d}",
                       np.allclose(total[np.isin(m + 1, check_constants.KAPPA_N)], [e for _, _, e in cells])
                       and np.isclose(k, limit), "three markers")

    section("Simulated: wealth-only learners (Monte Carlo, seeded)")
    wres, _ = wealth_only.run_all()
    medians = grab(r"the median regrets are \$([\d.]+)\$, \$([\d.]+)\$ and \$([\d.]+)\$", 3)
    for mode, median in zip(("price", "explore", "greedy"), medians):
        check(f"Fig 5: {mode} terminal median", median, wres["medians"][mode], kind="simulated")
    i1, i2 = wealth_only.CHECKPOINTS.index(1000), wealth_only.CHECKPOINTS.index(20000)
    for mode, pat in [("explore", r"from \$(\d+)\\pm(\d+)\$ to \$(\d+)\\pm(\d+)\$ \(slope \$([\d.]+)\$ on a log-log scale\) for the exploring learner"),
                      ("greedy", r"and from \$(\d+)\\pm(\d+)\$ to \$(\d+)\\pm(\d+)\$ \(slope \$([\d.]+)\$\) for the greedy learner")]:
        mm, ss, slope = wres[mode]
        p = grab(pat, 5)
        check(f"Sec 8: {mode} regret N=1000", p[0], mm[i1], kind="simulated")
        check(f"Sec 8: {mode} s.e. N=1000", p[1], ss[i1], kind="simulated")
        check(f"Sec 8: {mode} regret N=20000", p[2], mm[i2], kind="simulated")
        check(f"Sec 8: {mode} s.e. N=20000", p[3], ss[i2], kind="simulated")
        check(f"Sec 8: {mode} log-log slope", p[4], slope, kind="simulated")
    pm, pse, _ = wres["price"]
    check_true("wealth_only: simulated price rule within 3 s.e. of the exact value", all(abs(a - b) <= 3 * c for a, b, c in
               zip(pm, wres["price_exact"][0], pse)), "N = 100, 1e3, 1e4, 2e4", "simulated")
    z = max(abs(r["mc"] - r["exact"]) / r["se"] for r in erows)
    check_true("etp: simulation within 3 s.e. of the exact regret (24 cases)", z <= 3, f"{z:.2f} s.e.", "simulated")

# ------------------------------------------------------------------------------------------- report
w = max(len(r[0]) for r in rows)
print(f"{'claim'.ljust(w)}  {'paper':>10}  {'computed':>12}  {'tol':>8}  {'kind':9}  result")
for r in rows:
    if r[0].startswith("---"):
        print(r[0])
        continue
    print(f"{r[0].ljust(w)}  {r[1]:>10}  {r[2]:>12}  {r[3]:>8}  {r[4]:9}  {r[5]}")
n = sum(1 for r in rows if not r[0].startswith("---"))
print(f"\n{n} checks, {len(failures)} mismatches" + (" (simulations skipped)" if NO_SIM else ""))
for f in failures:
    print("  MISMATCH:", f)
sys.exit(1 if failures else 0)
