"""
Fit the triangle-network quantum model to W_v by minimising the Euclidean
distance, for the four visibilities in arXiv:2605.00981. Needs numpy and scipy.

    W_v = v/3 ([001] + [010] + [100]) + (1-v)/8
    |w> = cos(w)|00> - sin(w)|11>,   M_j = cos(theta_j) sz + sin(theta_j) sx
    Charlie outputs c = 1 iff alpha = beta = 0; eigenvalue +1 -> outcome 0.
"""
import numpy as np
from scipy.optimize import least_squares

VISIBILITIES = [0.622070, 0.623250, 0.623875, 0.624500]

I2 = np.eye(2)
SZ = np.diag([1.0, -1.0])
SX = np.array([[0.0, 1.0], [1.0, 0.0]])


def w_target(v):
    P = np.full((2, 2, 2), (1 - v) / 8)
    for abc in [(0, 0, 1), (0, 1, 0), (1, 0, 0)]:
        P[abc] += v / 3
    return P


def model(x):
    """P(a,b,c) for x = (p0, p_empty, w, theta_0, theta_1)."""
    p0, pe, w, *theta = x
    psi = np.array([np.cos(w), 0, 0, -np.sin(w)])
    M = [np.cos(t) * SZ + np.sin(t) * SX for t in theta]
    bit = [p0, 1 - p0]
    P = np.zeros((2, 2, 2))
    for alpha in range(2):
        for beta in range(2):
            c = int(alpha == 0 and beta == 0)
            for a in range(2):
                for b in range(2):
                    # coin 0: sigma_z on the classical bits, so a = beta, b = alpha
                    coin0 = float(a == beta and b == alpha)
                    # coin 1: A measures M_beta and B measures M_alpha on |w>
                    E = np.kron((I2 + (-1) ** a * M[beta]) / 2,
                                (I2 + (-1) ** b * M[alpha]) / 2)
                    P[a, b, c] += bit[alpha] * bit[beta] * (
                        pe * coin0 + (1 - pe) * (psi @ E @ psi))
    return P


def optimise(v, starts=40):
    rng = np.random.default_rng(0)
    target = w_target(v)
    lo = [0, 0] + [-2 * np.pi] * 3
    hi = [1, 1] + [2 * np.pi] * 3
    best = None
    for _ in range(starts):
        x0 = np.r_[rng.uniform(0.02, 0.98, 2), rng.uniform(-np.pi, np.pi, 3)]
        r = least_squares(lambda x: (model(x) - target).ravel(), x0, bounds=(lo, hi),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=500)
        if best is None or r.cost < best.cost:
            best = r
        if np.linalg.norm(best.fun) < 1e-13:
            break
    return np.linalg.norm(best.fun), best.x


for v in VISIBILITIES:
    distance, x = optimise(v)
    P, W = model(x), w_target(v)
    print(f"v = {v:.6f}   Euclidean distance = {distance:.3e}")
    print("  p0 = {:.8f}   p_empty = {:.8f}".format(*x[:2]))
    print("  omega = {:.8f}   theta_0 = {:.8f}   theta_1 = {:.8f}  (rad)".format(*x[2:]))
    print("  abc  model       W_v")
    for a, b, c in np.ndindex(2, 2, 2):
        print(f"  {a}{b}{c}  {P[a, b, c]:.8f}  {W[a, b, c]:.8f}")
    print()