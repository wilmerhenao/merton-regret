"""Closed forms and deterministic quadrature shared by the scripts of the Merton regret paper.

Notation follows the paper. Whitened coordinates: y = sigma^T phi, theta = sigma^{-1} b, s = |theta|^2 T.
Everything here is exact (closed form) or deterministic quadrature; nothing here draws random numbers.
"""
import functools

import numpy as np
from scipy.special import gammaln, roots_genlaguerre, roots_hermitenorm, roots_legendre

# ----------------------------------------------------------------------------------------- closed forms


def sr_star(s):
    """Oracle Sharpe ratio sqrt(e^s - 1) (Section 2.2)."""
    return np.sqrt(np.expm1(s))


def Q(s):
    """Q = (1 - e^{-s})^{-1}."""
    return 1.0 / (-np.expm1(-s))


def chi(s):
    """chi(s) = s / (e^s - 1)."""
    return s / np.expm1(s)


def kappa(s, d):
    """kappa(s, d) = (d - chi(s)) dSR*/ds = e^s (d - chi(s)) / (2 sqrt(e^s - 1)), eq. (2.2)."""
    return np.exp(s) * (d - chi(s)) / (2.0 * np.sqrt(np.expm1(s)))


def kappa_perp(s):
    """kappa_perp = dSR*/ds = SR* Q / 2."""
    return 0.5 * sr_star(s) * Q(s)


def harmonic(k):
    """H_k = sum_{j<=k} 1/j, H_0 = 0."""
    return float(np.sum(1.0 / np.arange(1, k + 1))) if k > 0 else 0.0


def sr_kernel(y, theta, T=1.0):
    """F(y; theta) = (e^{T y.theta} - 1) / sqrt(e^{T |y|^2} - 1), with F(0) = 0 (Lemmas 3.1-3.2). Rows of y."""
    y = np.asarray(y, dtype=float)
    q = np.sum(y * y, axis=-1)
    a = y @ theta
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.expm1(T * a) / np.sqrt(np.expm1(T * q))
    return np.where(q > 0, out, 0.0)


# ----------------------------------------------------------------------------------------- quadrature
#
# For Z ~ N(0, I_d) and theta = |theta| e_1, the vector v = sqrt(t) theta + Z enters every quantity below only
# through v_1 = m + z (m = |theta| sqrt(t), z ~ N(0,1)) and r = |(v_2, ..., v_d)|, which has the chi law with
# d - 1 degrees of freedom and is independent of z. Expectations are therefore 2-D integrals (1-D for d = 1),
# computed with composite Gauss-Legendre rules (12 nodes per panel of width at most 0.2) on meshes graded
# geometrically towards the one point v = 0 where the integrands are discontinuous, truncated at 10 standard
# deviations (tail mass below 1e-22). When v = 0 is 12 or more standard deviations away, Gauss-Hermite times
# generalized Gauss-Laguerre rules are used instead (see gauss_expect). Both agree with adaptive scipy quadrature
# (scipy.integrate.dblquad, tolerance 1e-11) to about 1e-9.

_GL_X, _GL_W = roots_legendre(12)
_GRADE = np.array([0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1])
_TAIL = 10.0


def _rule(breaks):
    a, b = breaks[:-1, None], breaks[1:, None]
    x = 0.5 * (a + b) + 0.5 * (b - a) * _GL_X[None, :]
    w = 0.5 * (b - a) * _GL_W[None, :]
    return x.ravel(), w.ravel()


def _mesh(lo, hi, sing, step=0.2):
    """Breakpoints on [lo, hi]: uniform panels of width <= step, graded towards the point sing if inside."""
    pts = {lo, hi}
    if lo <= sing <= hi:
        for g in _GRADE:
            for p in (sing - g, sing + g):
                if lo <= p <= hi:
                    pts.add(p)
    pts = np.array(sorted(pts))
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.ceil((b - a) / step)))
        out.extend(np.linspace(a, b, k + 1)[1:])
    return np.array(out)


@functools.lru_cache(maxsize=None)
def _r_rule(d):
    """Nodes and weights for E g(r), r ~ chi_{d-1}, d >= 2."""
    k = d - 1
    hi = np.sqrt(k) + _TAIL
    r, w = _rule(_mesh(0.0, hi, 0.0))
    logdens = (k - 1) * np.log(np.where(r > 0, r, 1.0)) - r * r / 2 - (k / 2 - 1) * np.log(2.0) - gammaln(k / 2)
    dens = np.exp(logdens)
    if k == 1:
        dens = np.sqrt(2 / np.pi) * np.exp(-r * r / 2)
    return r, w * dens


_FAST_M, _NH, _NL = 12.0, 80, 80
_HZ, _HW = roots_hermitenorm(_NH)
_HW = _HW / np.sqrt(2 * np.pi)


@functools.lru_cache(maxsize=None)
def _laguerre(d):
    """Nodes r and weights for E g(r), r ~ chi_{d-1}, through x = r^2/2 ~ Gamma((d-1)/2)."""
    k = (d - 1) / 2
    x, w = roots_genlaguerre(_NL, k - 1)
    return np.sqrt(2 * x), w / np.exp(gammaln(k))


def gauss_expect(g, d, m):
    """E g(v1, r) with v1 = m + z, z ~ N(0,1), r ~ chi_{d-1} independent (r = 0 when d = 1). g is vectorized.
    When the discontinuity v = 0 is at least 12 standard deviations away (m >= 12), the integrand is smooth
    (analytic in a wide strip) on the bulk of the Gaussian law and Gauss-Hermite (in z) times generalized
    Gauss-Laguerre (in r^2/2) rules with 80 nodes each are used instead; the two methods agree to 1e-12."""
    if m >= _FAST_M:
        v1 = m + _HZ
        if d == 1:
            return float(np.sum(_HW * g(v1, np.zeros_like(v1))))
        r, wr = _laguerre(d)
        return float(_HW @ g(v1[:, None], r[None, :]) @ wr)
    z, wz = _rule(_mesh(-_TAIL, _TAIL, -m))
    wz = wz * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    v1 = m + z
    if d == 1:
        return float(np.sum(wz * g(v1, np.zeros_like(v1))))
    r, wr = _r_rule(d)
    vals = g(v1[:, None], r[None, :])
    return float(wz @ vals @ wr)


@functools.lru_cache(maxsize=None)
def expected_sr(d, th, t, T=1.0):
    """E F(theta_hat_t; theta) with theta_hat_t = theta + Z / sqrt(t), |theta| = th: the expected Sharpe ratio
    of the plug-in policy after t years of data (t > 0), in an episode of length T."""
    st = np.sqrt(t)

    def g(v1, r):
        q = (v1 * v1 + r * r) / t
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.expm1(T * th * v1 / st) / np.sqrt(np.expm1(T * q))
        return np.where(q > 0, out, 0.0)

    return gauss_expect(g, d, th * st)


def plugin_share(d, th, t, T=1.0):
    """E SR(phi_hat) / SR* after t years of data (exact up to quadrature error)."""
    return expected_sr(d, th, t, T) / sr_star(th * th * T)


def plugin_loss(d, th, n, T=1.0):
    """Expected Sharpe-ratio loss of the plug-in rule in episode n (phi_1 = 0, so the first loss is SR*)."""
    s = th * th * T
    if n == 1:
        return float(sr_star(s))
    return float(sr_star(s) - expected_sr(d, th, (n - 1) * T, T))


def plugin_regret_curve(d, th, Nmax, T=1.0):
    """Cumulative expected plug-in Sharpe-ratio regret for N = 1..Nmax (exact up to quadrature error)."""
    return np.cumsum([plugin_loss(d, th, n, T) for n in range(1, Nmax + 1)])


def first_year_at_least(d, th, level, tmax=100000, T=1.0):
    """Smallest integer t >= 1 with plugin_share(d, th, t) >= level (the share increases in t; checked)."""
    f = lambda t: plugin_share(d, th, t, T)
    lo, hi = 1, 2
    if f(lo) >= level:
        return lo
    while f(hi) < level:
        lo, hi = hi, 2 * hi
        if hi > tmax:
            raise ValueError("level not reached")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if f(mid) < level else (lo, mid)
    assert f(hi - 1) < level <= f(hi)
    return hi


def lower_bound_L(d, th, n, T=1.0):
    """L_n of Theorem 2.6(a): E[SR* - sqrt(exp(s (C_n)_+^2) - 1)], C_n = cos angle(sqrt(t) theta + Z, theta)."""
    s = th * th * T
    t = (n - 1) * T

    def g(v1, r):
        nr = np.sqrt(v1 * v1 + r * r)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(nr > 0, v1 / nr, 0.0)
        return np.sqrt(np.expm1(s * np.maximum(c, 0.0) ** 2))

    return float(sr_star(s) - gauss_expect(g, d, th * np.sqrt(t)))


# ----------------------------------------------------------------------------------------- CRRA closed forms


def crra_plugin_regret(d, th, N, gamma=1.0, T=1.0):
    """Theorem 2.10(a): T|theta|^2/(2 gamma) + d H_{N-1}/(2 gamma)."""
    return T * th * th / (2 * gamma) + d / (2 * gamma) * harmonic(N - 1)


def crra_shrink_regret(d, th, N, tau, gamma=1.0, T=1.0):
    """Exact expected CRRA regret of the shrinkage rule pi_n = t/(tau+t) Sigma^{-1} b_hat_t / gamma, t=(n-1)T:
    (T/2gamma) E|w theta_hat - theta|^2 with w = t/(tau+t), = (T/2gamma)(w^2 d/t + (1-w)^2 |theta|^2)."""
    tot = 0.0
    for n in range(1, N + 1):
        t = (n - 1) * T
        w = t / (tau + t)
        var = w * w * d / t if t > 0 else 0.0
        tot += T / (2 * gamma) * (var + (1 - w) ** 2 * th * th)
    return tot


def crra_cash_regret(th, N, gamma=1.0, T=1.0):
    """Holding cash in every episode: N T |theta|^2 / (2 gamma)."""
    return N * T * th * th / (2 * gamma)


def expected_sr_adaptive(d, th, t, T=1.0):
    """Independent check of expected_sr by adaptive quadrature (scipy.integrate.dblquad), d >= 2. Slow."""
    from scipy import integrate, stats
    st = np.sqrt(t)
    m = th * st

    def f(r, z):
        v1 = m + z
        q = (v1 * v1 + r * r) / t
        if q == 0:
            return 0.0
        return np.expm1(T * th * v1 / st) / np.sqrt(np.expm1(T * q)) * stats.norm.pdf(z) * stats.chi.pdf(r, d - 1)

    hi = np.sqrt(d) + 12
    kw = dict(epsabs=1e-12, epsrel=1e-11)
    return (integrate.dblquad(f, -12, -m, 0, hi, **kw)[0] + integrate.dblquad(f, -m, 12, 0, hi, **kw)[0])
