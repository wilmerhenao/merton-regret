"""Bessel-function constants of the CRRA minimax theorem (Theorem 2.10(c) and its proof in Section 5).

  [1] The coefficients |a_1| 2^{-1/3} and (3/20) a_1^2 2^{1/3} of the Qu-Wong bound for j_{nu,1}.
  [2] 2 j_{d/2-1,1} - d for d = 1, 2, 3, 4 (direct evaluation in the proof).
  [3] Qu-Wong bound j_{nu,1} < nu + 1.85576 nu^{1/3} + 1.03316 nu^{-1/3}: no violation for d up to 2000 and a
      few larger d; max of (2 j - d) / d^{1/3}, which the proof bounds by 3.
  [4] The numerical example after Theorem 2.10: gamma = 1, B = 0.5, T = 1, N = 10^4, d = 10 and 100, lower bound
      (d/2) log(1 + N s_B / (c_d d)) with c_d = 4 j_{d/2-1,1}^2 / d^2, upper bound (d/2) log(1 + N s_B / d) + s_B/2.
Exact computations (SciPy Bessel functions and root finding); nothing is random.
Writes bessel_prior_results.txt. Run: python3 bessel_prior.py   (a few seconds)
"""
import math
import os

import numpy as np
from scipy.optimize import brentq
from scipy.special import ai_zeros, jv

HERE = os.path.dirname(os.path.abspath(__file__))
A1 = float(-ai_zeros(1)[0][0])  # |a_1|, first zero of the Airy function Ai, 2.338107...
C1 = A1 / 2 ** (1 / 3)
C2 = 0.15 * A1**2 * 2 ** (1 / 3)
QW = lambda nu: nu + C1 * nu ** (1 / 3) + C2 * nu ** (-1 / 3)


def j1(nu):
    """First positive zero of J_nu, nu >= -1/2 (j_{-1/2,1} = pi/2). It lies in (nu, nu + 2 max(nu,1)^{1/3} + 3)."""
    if nu == -0.5:
        return math.pi / 2
    lo = nu + 1e-9 if nu > 0 else 0.5
    hi = nu + 2.0 * max(nu, 1.0) ** (1 / 3) + 3.0
    xs = np.linspace(lo, hi, 4000)
    v = jv(nu, xs)
    k = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return brentq(lambda z: jv(nu, z), xs[k], xs[k + 1], xtol=1e-13)


def crra_example(d, gamma=1.0, B=0.5, T=1.0, N=1e4):
    j = j1(d / 2 - 1)
    c = 4 * j * j / d / d
    sB = B * B * T
    lo = d / (2 * gamma) * math.log(1 + N * sB / (c * d))
    up = d / (2 * gamma) * math.log(1 + N * sB / d) + sB / (2 * gamma)
    return c, lo, up


def run_all():
    out, res = [], {}
    res["coef"] = (A1, C1, C2)
    out.append(f"[1] |a_1| = {A1:.6f}; Qu-Wong coefficients |a_1| 2^(-1/3) = {C1:.6f}, (3/20) a_1^2 2^(1/3) = {C2:.6f}; "
               f"doubled: {2 * C1:.6f}, {2 * C2:.6f}")
    res["small"] = [2 * j1(d / 2 - 1) - d for d in (1, 2, 3, 4)]
    out.append("[2] 2 j_{d/2-1,1} - d for d = 1..4: " + ", ".join(f"{v:.4f}" for v in res["small"]))
    viol, worst, argw = 0, 0.0, None
    for d in list(range(1, 2001)) + [5000, 10000, 20000]:
        nu = d / 2 - 1
        j = j1(nu)
        if nu > 0 and not j < QW(nu):
            viol += 1
        r = (2 * j - d) / d ** (1 / 3)
        if r > worst:
            worst, argw = r, d
    res["qw"] = (viol, worst, argw)
    out.append(f"[3] d in 1..2000 and 5e3, 1e4, 2e4: Qu-Wong violations {viol}; max (2j-d)/d^(1/3) = {worst:.3f} at d = {argw}")
    dd = np.arange(3, 10**7, dtype=float); nu = dd / 2 - 1
    b = (2 * C1 * nu ** (1 / 3) + 2 * C2 * nu ** (-1 / 3) - 2) / dd ** (1 / 3)
    out.append(f"    Qu-Wong-based bound on (2j-d)/d^(1/3), 3 <= d < 1e7: max {b.max():.3f} at d = {int(dd[b.argmax()])}; "
               f"limit 2 |a_1| 2^(-2/3) = {2 * A1 / 2 ** (2 / 3):.3f}")
    res["example"] = {d: crra_example(d) for d in (10, 100)}
    out.append("[4] CRRA minimax example, gamma = 1, B = 0.5, T = 1, N = 1e4: c_d, lower bound, upper bound")
    for d, (c, lo, up) in res["example"].items():
        out.append(f"   d={d:3d} c_d={c:.4f} lower={lo:.2f} upper={up:.2f}")
    return res, out


if __name__ == "__main__":
    res, out = run_all()
    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "bessel_prior_results.txt"), "w") as f:
        f.write(text)
    print(text)
