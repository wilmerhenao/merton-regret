"""Wealth-only learning against price observation, d = 2, s = |theta|^2 T = 1 (Section 8 of the paper).

Units: T = 1, theta = (1, 0), SR* = sqrt(e - 1). By the reduction lemma (Lemma 7.1), an episode played with
whitened coefficient y != 0 reveals o = <a, theta> + N(0, 1) about theta, a = y / |y|, whatever the leverage |y|;
y = 0 (cash) reveals nothing and loses SR*. No rule below uses theta.

Rules (wealth only). Let hat_1 = 0.3 sqrt(2) (cos U, sin U) with U uniform on [0, 2 pi), drawn independently of
theta in each replication (episode 1 has no data), and for k >= 2 let hat_k be the ridge estimate of theta from
(a_j, o_j), j < k: hat_k = (I + sum_j a_j a_j^T)^{-1} sum_j a_j o_j (ridge term 1).
  greedy   y_k = hat_k. With isotropic ridge all the data are on the line of the first trade.
           Solve on this line exactly, since roundoff in repeated matrix inversions induces unintended
           exploration. A reversal of the position reverses the sign of the observation in the update.
  explore  y_1 = hat_1 and, for k >= 2, y_k = hat_k + (-1)^{k-1} c k^{-1/4} J hat_k, c = 0.5, J the rotation by
           +90 degrees: an orthogonal perturbation of relative size c k^{-1/4}, alternating in sign.
  If y_k = 0 the rule holds cash. By rotation invariance a random start with fixed theta is the same as a fixed
  start with the direction of theta drawn at random.
Rule with prices (plug-in): y_1 = 0 (cash), y_k = average whitened excess return over the k - 1 years of data.
  Its expected regret is computed exactly by quadrature (mr_common); the simulation is a check.

Reported: mean cumulative regret over R = 2000 replications with its standard error, at N = 100, 1000, 10^4,
2 x 10^4, and the slope of log(mean regret) between N = 1000 and N = 2 x 10^4.
Writes wealth_only_results.txt. Run: python3 wealth_only.py   (about two minutes)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small arrays: threads only add overhead

import numpy as np
from scipy.integrate import quad

from mr_common import plugin_regret_curve, sr_kernel, sr_star

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261224
D, S = 2, 1.0
THETA = np.array([np.sqrt(S), 0.0])
SRS = float(sr_star(S))
R, N = 2000, 20000
RIDGE, C_EXPLORE, START_LEVERAGE = 1.0, 0.5, 0.3 * np.sqrt(2)
CHECKPOINTS = (100, 1000, 10000, 20000)
MODES = ("price", "greedy", "explore")


def greedy_floor():
    """Mean loss per episode even with optimal signed leverage on the initial line (Lemma 3.2)."""
    best, _ = quad(lambda angle: sr_star(S * np.cos(angle)**2), 0, np.pi / 2, epsabs=1e-12)
    return SRS - 2 * best / np.pi


def solve2(A, v):
    """Batched solution of the 2 x 2 symmetric systems A x = v (A positive definite)."""
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 1, 1]
    det = a * c - b * b
    return np.stack([(c * v[:, 0] - b * v[:, 1]) / det, (a * v[:, 1] - b * v[:, 0]) / det], 1)


def run(mode, rng, checkpoints=CHECKPOINTS):
    """One column of cumulative regret per requested horizon, in increasing order."""
    checkpoints = frozenset(checkpoints)
    A = np.tile(RIDGE * np.eye(D), (R, 1, 1))
    bvec = np.zeros((R, D))
    U = rng.uniform(0, 2 * np.pi, R)
    axis = np.stack([np.cos(U), np.sin(U)], 1)
    start = START_LEVERAGE * axis
    if mode == "greedy":
        projection = axis @ THETA
        min_loss = SRS - sr_star(projection**2)
        signed_sum = np.zeros(R)
        position = np.full(R, START_LEVERAGE)
    S_sum = np.zeros((R, D))  # price observer: sum of whitened yearly excess returns, each N(theta, I)
    cum = np.zeros(R)
    rec = []
    for k in range(1, max(checkpoints) + 1):
        if mode == "price":
            y = S_sum / (k - 1) if k > 1 else np.zeros((R, D))
        elif mode == "greedy":
            y = position[:, None] * axis
        else:
            y = start.copy() if k == 1 else solve2(A, bvec)
            if mode == "explore" and k > 1:
                y = y + (-1) ** (k - 1) * C_EXPLORE * k ** -0.25 * np.stack([-y[:, 1], y[:, 0]], 1)
        cum += SRS - sr_kernel(y, THETA)
        if mode == "price":
            S_sum += THETA + rng.normal(size=(R, D))
        elif mode == "greedy":
            sign = np.sign(position)
            observation = sign * projection + rng.normal(size=R)
            signed_sum += sign * observation  # zero position gives no update and stays zero
            position = signed_sum / (RIDGE + k)
        else:
            nrm = np.linalg.norm(y, axis=1, keepdims=True)
            a = np.divide(y, nrm, out=np.zeros_like(y), where=nrm > 0)  # cash: a = 0, no information
            o = np.where(nrm[:, 0] > 0, a @ THETA + rng.normal(size=R), 0.0)
            A += a[:, :, None] * a[:, None, :]
            bvec += a * o[:, None]
        if k in checkpoints:
            if mode == "greedy" and np.any(cum < k * min_loss - 1e-9):
                raise ArithmeticError("Greedy regret below the optimum on the initial line")
            rec.append(cum.copy())
    return np.array(rec).T


def summarize(paths):
    m = paths.mean(0)
    se = paths.std(0, ddof=1) / np.sqrt(paths.shape[0])
    i1, i2 = CHECKPOINTS.index(1000), CHECKPOINTS.index(20000)
    return m, se, float(np.log(m[i2] / m[i1]) / np.log(20000 / 1000))


def simulate(checkpoints=CHECKPOINTS):
    """Use the same random streams for the paper's checkpoints and its distribution plots."""
    return {mode: run(mode, np.random.default_rng(SEED + i), checkpoints) for i, mode in enumerate(MODES)}


def run_all():
    out, res = [], {}
    exact = plugin_regret_curve(D, np.sqrt(S), N)
    ex = [float(exact[p - 1]) for p in CHECKPOINTS]
    res["price_exact"] = (ex, float(np.log(ex[3] / ex[1]) / np.log(20)))
    out.append(f"d={D}, s={S:g}, SR*={SRS:.4f}; R={R} replications, N up to {N}; ridge {RIDGE:g}, c={C_EXPLORE:g}, "
               f"start leverage {START_LEVERAGE:.4f}, uniform start direction")
    out.append("price    exact  " + " ".join(f"N={p}: {v:8.2f}" for p, v in zip(CHECKPOINTS, ex))
               + f"   slope 1e3->2e4: {res['price_exact'][1]:.3f}")
    res["medians"] = {}
    for mode, paths in simulate().items():
        m, se, slope = summarize(paths)
        res[mode] = (m.tolist(), se.tolist(), slope)
        res["medians"][mode] = float(np.median(paths[:, -1]))
        out.append(f"{mode:8s} sim    " + " ".join(f"N={p}: {v:8.2f} ({e:.2f})" for p, v, e in zip(CHECKPOINTS, m, se))
                   + f"   slope 1e3->2e4: {slope:.3f}")
    out.append(f"Greedy: mean one-episode loss floor on the initial line {greedy_floor():.6f}")
    out.append(f"Sample medians at N={N}: " + ", ".join(f"{m} {v:.3f}" for m, v in res["medians"].items()))
    return res, out


if __name__ == "__main__":
    res, out = run_all()
    text = "\n".join(out) + "\n"
    with open(os.path.join(HERE, "wealth_only_results.txt"), "w") as f:
        f.write(text)
    print(text)
