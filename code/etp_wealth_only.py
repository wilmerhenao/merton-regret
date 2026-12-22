"""Explore-then-plug-in ETP(L, delta) for wealth-only investors: expected regret against the upper bounds of
Theorem 2.12(b) (Sharpe ratio, L = 1) and Theorem 2.13(a) (CRRA, L = s_B with |theta| = B). Units: T = 1, gamma = 1.

ETP runs in cycles i = 1, 2, ...: d exploration episodes y = delta e_j (j = 1..d), then ceil(L i) plug-in episodes
y = beta_hat^(i) = beta + Z / sqrt(i), Z ~ N(0, I_d) (Lemma 7.1), truncated at N episodes in total. The schedule
is deterministic, so the expected regret is a deterministic sum:
  CRRA    exploration episode j: |delta e_j - theta|^2 / 2; plug-in episode of cycle i: d / (2 i).
  Sharpe  exploration episode j: SR* - F(delta e_j; theta); plug-in episode of cycle i: SR* - E F(theta + Z/sqrt i),
          the latter by quadrature (mr_common.expected_sr).
Only the exploration terms depend on the direction of theta. They are averaged over a direction drawn uniformly
on the sphere |theta|^2 = s (1-D quadrature), which is what a simulation with random theta estimates. The grid is
d in {2, 5, 10}, s in {0.25, 1}, N in {10^3, 10^4}, delta = 10^-3, for both criteria. A Monte Carlo run with
R = 200 replications (theta in a uniform random direction, seeded) checks the exact values.
Writes etp_wealth_only_results.txt. Run: python3 etp_wealth_only.py   (about one minute)
"""
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small arrays: threads only add overhead

import numpy as np
from scipy import integrate

from mr_common import Q, expected_sr, sr_kernel, sr_star

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261225
DS, SS, NS = (2, 5, 10), (0.25, 1.0), (10**3, 10**4)
DELTA, L_SR, R_MC = 1e-3, 1.0, 200


def schedule(d, L, N):
    """List of (cycle i, number of exploration episodes, number of plug-in episodes) within N episodes."""
    out, n, i = [], 0, 0
    while n < N:
        i += 1
        e = min(d, N - n); n += e
        k = min(math.ceil(L * i), N - n); n += k
        out.append((i, e, k))
    return out


def mean_over_direction(g, d):
    """E g(U_1) for U uniform on the unit sphere of R^d (d >= 2): U_1 = cos(phi), density of phi ~ sin^{d-2}."""
    num = integrate.quad(lambda p: g(np.cos(p)) * np.sin(p) ** (d - 2), 0, np.pi, epsabs=1e-13, epsrel=1e-12)[0]
    den = integrate.quad(lambda p: np.sin(p) ** (d - 2), 0, np.pi, epsabs=1e-13, epsrel=1e-12)[0]
    return num / den


def exact_regret(d, s, N, crit):
    th = math.sqrt(s)
    srs = float(sr_star(s))
    if crit == "sr":
        L = L_SR
        explore = srs - mean_over_direction(lambda c: math.expm1(DELTA * th * c), d) / math.sqrt(math.expm1(DELTA**2))
        exploit = lambda i: srs - expected_sr(d, th, float(i))
    else:
        L = s
        explore = (s + DELTA**2) / 2  # mean of |delta e_j - theta|^2 / 2 over the direction of theta
        exploit = lambda i: d / (2 * i)
    return sum(e * explore + k * exploit(i) for i, e, k in schedule(d, L, N))


def mc_regret(d, s, N, crit, rng):
    """Simulation of ETP; returns mean regret and its standard error over R_MC replications."""
    regs = []
    L = L_SR if crit == "sr" else s
    srs = float(sr_star(s))
    for _ in range(R_MC):
        beta = rng.standard_normal(d); beta *= math.sqrt(s) / np.linalg.norm(beta)
        sums = np.zeros(d)
        reg = 0.0
        for i, e, k in schedule(d, L, N):
            for j in range(e):
                u = np.zeros(d); u[j] = DELTA
                reg += (srs - float(sr_kernel(u, beta))) if crit == "sr" else float(np.sum((u - beta) ** 2)) / 2
                sums[j] += beta[j] + rng.standard_normal()
            if k:
                bh = sums / i
                reg += k * ((srs - float(sr_kernel(bh, beta))) if crit == "sr" else float(np.sum((bh - beta) ** 2)) / 2)
        regs.append(reg)
    regs = np.array(regs)
    return float(regs.mean()), float(regs.std(ddof=1) / math.sqrt(R_MC))


def bound(d, s, N, crit):
    srs = float(sr_star(s))
    if crit == "sr":
        M = 4 * (math.e - 1) * float(Q(s)) * (d + 2 * s)
        return srs * (1 + math.sqrt(2 * N / L_SR)) * (2 * d + 1 + L_SR * M)
    nu = 1 + math.sqrt(2 * N / s)
    return d / 2 * (((math.sqrt(s) + DELTA) ** 2 + s) * nu + 1 + math.log(nu))


def run_all():
    rng = np.random.default_rng(SEED)
    out, rows = [], []
    out.append("ETP expected regret, T = 1, gamma = 1, delta = 1e-3; Sharpe with L = 1, CRRA with L = s. "
               "exact = deterministic sum (quadrature), MC = simulation check (s.e.).")
    out.append(" crit   d     s      N       exact      MC (s.e.)          bound    bound/exact")
    for crit in ("sr", "crra"):
        for d in DS:
            for s in SS:
                for N in NS:
                    ex = exact_regret(d, s, N, crit)
                    m, se = mc_regret(d, s, N, crit, rng)
                    b = bound(d, s, N, crit)
                    rows.append(dict(crit=crit, d=d, s=s, N=N, exact=ex, mc=m, se=se, bound=b, ratio=b / ex))
                    out.append(f" {crit:5s} {d:2d}  {s:4.2f}  {N:6d}  {ex:9.2f}  {m:9.2f} ({se:6.2f})  {b:9.2f}  {b / ex:8.3f}")
    for crit in ("sr", "crra"):
        r = [x["ratio"] for x in rows if x["crit"] == crit]
        z = max(abs(x["mc"] - x["exact"]) / x["se"] for x in rows if x["crit"] == crit)
        out.append(f" {crit}: bound/exact from {min(r):.3f} to {max(r):.3f}; largest |MC - exact|/s.e. {z:.2f}")
    return rows, out


if __name__ == "__main__":
    rows, out = run_all()
    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "etp_wealth_only_results.txt"), "w") as f:
        f.write(text)
    print(text)
