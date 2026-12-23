"""
Quantum model for the noisy W distribution W_v in the binary triangle network,
following Don et al., "The minimal example of quantum network Bell nonlocality"
(arXiv:2605.00981), Fig. 2 / Eqs. (7)-(8), but with

    |omega>  (two-qubit state)        ->  displaced two-mode squeezed vacuum
    M_j = cos(t_j) Z + sin(t_j) X     ->  displaced on/off detection
                                          (no click = |a_j><a_j|, click = 1 - |a_j><a_j|)

Gaussian conventions: Brask, arXiv:2102.05748 (hbar = 1, ordering x1,p1,x2,p2).

Structure kept from the paper:
  * Sources alpha, beta: classical bits with P(0) = p0.
  * Party C: c = 1 iff alpha = beta = 0.
  * Source gamma: classical coin (P(coin=0) = p_empty) + displaced TMSV.
  * Party A (B): if coin = 0 output a = beta (b = alpha);
                 if coin = 1 measure its TMSV mode with detector displacement
                 A_disp[beta] (B_disp[alpha]) and output the click result.

Run:  python wv_tmsv_model.py              (scan over v, prints table)
      python wv_tmsv_model.py --v 0.6245   (single visibility, prints parameters)
"""

import argparse
import itertools
import numpy as np
from scipy.optimize import minimize


# ======================================================================
#  Gaussian building blocks (Brask, arXiv:2102.05748)
# ======================================================================

def S_theta(theta):
    return np.array([[np.cos(theta),  np.sin(theta)],
                     [np.sin(theta), -np.cos(theta)]])


def tmsv_cov(r, theta):
    """Eq. (136)."""
    I2, S = np.eye(2), S_theta(theta)
    c, s = np.cosh(2 * r), np.sinh(2 * r)
    return 0.5 * np.block([[c * I2, -s * S], [-s * S, c * I2]])


def disp_vector(*zs):
    """Eq. (29)."""
    return np.sqrt(2) * np.array([f(z) for z in zs for f in (np.real, np.imag)])


def overlap(sig1, r1, sig2, r2):
    """Tr[rho1 rho2], Eq. (110)."""
    Sig, dr = sig1 + sig2, r1 - r2
    return np.exp(-0.5 * dr @ np.linalg.solve(Sig, dr)) / np.sqrt(np.linalg.det(Sig))


def detection_probs(r, theta, gamma, delta, a, b):
    """
    2x2 array P[i, j]: probability that detector A gives i and detector B gives j
    (0 = no click, 1 = click) for state D(gamma)D(delta)|xi_2>, detector
    displacements a (mode 1) and b (mode 2).
    """
    sig, rbar = tmsv_cov(r, theta), disp_vector(gamma, delta)
    P00 = overlap(sig, rbar, 0.5 * np.eye(4), disp_vector(a, b))
    P1 = overlap(sig[:2, :2], rbar[:2], 0.5 * np.eye(2), disp_vector(a))
    P2 = overlap(sig[2:, 2:], rbar[2:], 0.5 * np.eye(2), disp_vector(b))
    return np.array([[P00, P1 - P00],
                     [P2 - P00, 1 - P1 - P2 + P00]])


# ======================================================================
#  Triangle-network distribution
# ======================================================================

def W_target(v):
    """Eq. (2): W_v(a,b,c) as a 2x2x2 array."""
    W = np.full((2, 2, 2), (1 - v) / 8)
    for idx in [(0, 0, 1), (0, 1, 0), (1, 0, 0)]:
        W[idx] += v / 3
    return W


def model_distribution(p0, p_empty, r, theta, gamma, delta, A_disp, B_disp,
                       no_click_label=0):
    """
    p(a,b,c) for the modified Fig. 2 model.
    A_disp = (A displacement when beta=0, when beta=1); same for B_disp with alpha.
    no_click_label: output (0 or 1) that 'no click' is mapped to, either one value
    for all settings or a pair (label for setting 0, label for setting 1), used by
    both A and B. Per-setting relabelling is the analogue of theta_j -> theta_j + pi
    in the paper's Pauli measurements.
    """
    labs = (no_click_label, no_click_label) if np.isscalar(no_click_label) \
        else tuple(no_click_label)
    q = np.array([p0, 1 - p0])                       # P(alpha), P(beta)
    p = np.zeros((2, 2, 2))
    for al, be in itertools.product((0, 1), repeat=2):
        w = q[al] * q[be]
        c = int(al == 0 and be == 0)

        # coin = 0: a = beta, b = alpha
        p[be, al, c] += w * p_empty

        # coin = 1: detect on displaced TMSV, A uses setting beta, B uses alpha
        D = detection_probs(r, theta, gamma, delta, A_disp[be], B_disp[al])
        if labs[be] == 1:                            # relabel A's output
            D = D[::-1, :]
        if labs[al] == 1:                            # relabel B's output
            D = D[:, ::-1]
        p[:, :, c] += w * (1 - p_empty) * D
    return p


def l2(p, q):
    """Eq. (A1)."""
    return np.sqrt(np.sum((p - q) ** 2))


# ======================================================================
#  Free parameters and optimization
# ======================================================================
#
# Redundancies (so they are fixed by default and not optimized):
#   * p0 is fixed by C's marginal:  p0^2 = W_v(c=1) = 1/2 - v/6   (paper, App. A)
#   * The probabilities depend on the displacements only via a_j - gamma and
#     b_j - delta, so gamma = delta = 0 is WLOG.
#   * theta only enters through Re(e^{-i theta} mu nu), so it can be absorbed
#     into the phases of the detector displacements: theta = 0 is WLOG.
#
# Optimized:  p_empty, r, A_disp[0], A_disp[1], B_disp[0], B_disp[1]
#             (with symmetric=True: B_disp = A_disp, as for M_j in the paper)

R_MAX = 3.0


def unpack(x, symmetric):
    p_empty, r = x[0], x[1]
    A = [x[2] + 1j * x[3], x[4] + 1j * x[5]]
    B = A if symmetric else [x[6] + 1j * x[7], x[8] + 1j * x[9]]
    return p_empty, r, A, B


def optimize_v(v, symmetric=True, no_click_label=0, n_starts=40, seed=0,
               theta=0.0, gamma=0.0, delta=0.0):
    p0 = np.sqrt(0.5 - v / 6)
    target = W_target(v)
    n = 6 if symmetric else 10
    bounds = [(0, 1), (0, R_MAX)] + [(-3, 3)] * (n - 2)

    def cost(x):
        p_empty, r, A, B = unpack(x, symmetric)
        p = model_distribution(p0, p_empty, r, theta, gamma, delta, A, B,
                               no_click_label)
        return l2(p, target) ** 2

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = [rng.uniform(0, 1), rng.uniform(0, 1.5)] + list(rng.normal(0, 1, n - 2))
        res = minimize(cost, x0, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    p_empty, r, A, B = unpack(best.x, symmetric)
    params = dict(p0=p0, p_empty=p_empty, r=r, theta=theta, gamma=gamma,
                  delta=delta, A_disp=A, B_disp=B, no_click_label=no_click_label)
    return np.sqrt(best.fun), params


def best_over_labels(v, **kw):
    """Try all per-setting labellings of the click outcome and keep the best."""
    results = [optimize_v(v, no_click_label=lab, **kw)
               for lab in itertools.product((0, 1), repeat=2)]
    return min(results, key=lambda t: t[0])


# ======================================================================
#  Reporting
# ======================================================================

def fmt_c(z, nd=5):
    """Format a complex number compactly, e.g. 0.52876+0.00000i."""
    z = complex(z)
    return f"{z.real:+.{nd}f}{z.imag:+.{nd}f}i"


def report(v, d, prm):
    """
    Print the chosen parameters, all 8 output probabilities and the l2 distance.

    Naming (to match the click_probabilities.py notation):
      alpha_j = detector displacement of party A (no click = |alpha_j>), used when
                the classical bit from source beta is j
      beta_j  = detector displacement of party B (no click = |beta_j>),  used when
                the classical bit from source alpha is j
      gamma, delta = displacement of the TMSV on A's and B's mode
      r, theta     = squeezing, xi = r e^{i theta}
    """
    p = model_distribution(**prm)
    W = W_target(v)
    lab = prm["no_click_label"]
    lab = (lab, lab) if np.isscalar(lab) else lab

    print("=" * 60)
    print(f" v = {v}")
    print("=" * 60)
    print(" Displaced TMSV:")
    print(f"   r        = {prm['r']:.6f}")
    print(f"   theta    = {prm['theta']:.6f}")
    print(f"   gamma    = {fmt_c(prm['gamma'])}")
    print(f"   delta    = {fmt_c(prm['delta'])}")
    print(" Detector displacements (no click = coherent-state projection):")
    for j in (0, 1):
        print(f"   alpha_{j}  = {fmt_c(prm['A_disp'][j])}   (party A, setting {j}; "
              f"no click -> a = {lab[j]})")
    for j in (0, 1):
        print(f"   beta_{j}   = {fmt_c(prm['B_disp'][j])}   (party B, setting {j}; "
              f"no click -> b = {lab[j]})")
    print(" Classical parts:")
    print(f"   p0       = {prm['p0']:.6f}   (P(bit = 0) for the two classical sources)")
    print(f"   p_empty  = {prm['p_empty']:.6f}   (P(coin = 0) in source gamma)")
    print(" Output probabilities:")
    print("   a b c    p_model(a,b,c)   W_v(a,b,c)    difference")
    for a, b, c in itertools.product((0, 1), repeat=3):
        print(f"   {a} {b} {c}    {p[a,b,c]:.8f}       {W[a,b,c]:.8f}    "
              f"{p[a,b,c] - W[a,b,c]:+.2e}")
    print(f"   sum      {p.sum():.8f}")
    print(f" l2 distance = {d:.4e}\n")


# ======================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=float, nargs="+", default=None,
                    help="one or more visibilities; omit to scan a default list")
    ap.add_argument("--asymmetric", action="store_true",
                    help="let A and B have independent detector displacements")
    ap.add_argument("--starts", type=int, default=40, help="random restarts")
    args = ap.parse_args()
    kw = dict(symmetric=not args.asymmetric, n_starts=args.starts)
    vs = args.v if args.v is not None else \
        [622070/1000000, 623250/1000000, 623875/1000000, 624500/1000000]

    summary = []
    for v in vs:
        d, prm = best_over_labels(v, **kw)
        report(v, d, prm)
        summary.append((v, d))

    if len(vs) > 1:
        print(" Summary:   v        l2 distance")
        for v, d in summary:
            print(f"          {v:.4f}    {d:.4e}")