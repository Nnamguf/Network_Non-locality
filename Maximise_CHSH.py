"""
Quantum model for the noisy W distribution W_v in the binary triangle network,
following Don et al., "The minimal example of quantum network Bell nonlocality"
(arXiv:2605.00981), Fig. 2 / Eqs. (7)-(8), but with

    |omega>  (two-qubit state)        ->  two-mode squeezed vacuum (not displaced)
    M_j = cos(t_j) Z + sin(t_j) X     ->  displaced on/off detection
                                          (no click = |a_j><a_j|, click = 1 - |a_j><a_j|)

Gaussian conventions: Brask, arXiv:2102.05748 (hbar = 1, ordering x1,p1,x2,p2).

Structure kept from the paper:
  * Sources alpha, beta: classical bits with P(0) = p0.
  * Party C: c = 1 iff alpha = beta = 0.
  * Source gamma: classical coin (P(coin=0) = p_empty) + TMSV (not displaced).
  * Party A (B): if coin = 0 output a = beta (b = alpha);
                 if coin = 1 measure its TMSV mode with detector displacement
                 A_disp[beta] (B_disp[alpha]) and output the click result.

Bipartite nonlocality between A and B (computed from the fitted system):
  With alpha and beta fixed, A and B only share source gamma, so the fitted
  system defines p(a,b|x,y) with x = beta (A's hidden setting) and y = alpha
  (B's hidden setting). The script reports its CHSH value, checks it with an
  independent Fock-basis calculation, and compares it with the best CHSH value
  the fitted TMSV reaches with displaced on/off detection.

Run:  python wv_tmsv_model.py              (scan over v, prints table)
      python wv_tmsv_model.py --v 0.6245   (single visibility, prints parameters)
      python wv_tmsv_model.py --chsh-ref-starts 0   (skip the reference CHSH search)
      python wv_tmsv_model.py --max-S              (largest S, no W_v: all parameters
                                                    free, then p_empty = 0, 0.1, ..., 1)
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


def detection_probs(r, theta, a, b):
    """
    2x2 array P[i, j]: probability that detector A gives i and detector B gives j
    (0 = no click, 1 = click) for the TMSV |xi_2> (not displaced), detector
    displacements a (mode 1) and b (mode 2).
    """
    sig, mean = tmsv_cov(r, theta), np.zeros(4)      # the TMSV has zero mean
    P00 = overlap(sig, mean, 0.5 * np.eye(4), disp_vector(a, b))
    P1 = overlap(sig[:2, :2], mean[:2], 0.5 * np.eye(2), disp_vector(a))
    P2 = overlap(sig[2:, 2:], mean[2:], 0.5 * np.eye(2), disp_vector(b))
    return np.array([[P00, P1 - P00],
                     [P2 - P00, 1 - P1 - P2 + P00]])


def detection_probs_fock(r, theta, a, b):
    """
    Same as detection_probs, computed independently in the Fock basis (used only
    as a cross-check). The Gaussian covariance of Eq. (136) corresponds to
        |xi_2> = (1/cosh r) sum_n (-e^{i theta} tanh r)^n |n,n>,
    and the no-click projectors are coherent-state projectors |a><a|, |b><b|.
    Summing over n in closed form:
        P(no, no) = |exp(-(|a|^2+|b|^2)/2 - e^{i theta} tanh r a* b*)|^2 / cosh^2 r
        P(no at A) = exp(-|a|^2 / cosh^2 r) / cosh^2 r      (thermal marginal)
    """
    ch2 = np.cosh(r) ** 2
    lam = -np.exp(1j * theta) * np.tanh(r)
    P00 = abs(np.exp(-(abs(a) ** 2 + abs(b) ** 2) / 2
                     + lam * np.conj(a) * np.conj(b))) ** 2 / ch2
    P1 = np.exp(-abs(a) ** 2 / ch2) / ch2
    P2 = np.exp(-abs(b) ** 2 / ch2) / ch2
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


def bipartite_distribution(p_empty, r, theta, A_disp, B_disp,
                           no_click_label=0, probs=detection_probs):
    """
    p(a,b|x,y) between A and B, as an array indexed [a, b, x, y], with
    x = beta (A's hidden setting) and y = alpha (B's hidden setting):
        p(a,b|x,y) = p_empty [a=x][b=y] + (1 - p_empty) P_click(a,b | A_disp[x], B_disp[y])
    including the same output relabelling as model_distribution. p0 does not
    enter: it only sets how often each (x, y) occurs.
    probs: function giving the 2x2 click probabilities (detection_probs, or
    detection_probs_fock for the cross-check).
    """
    labs = (no_click_label, no_click_label) if np.isscalar(no_click_label) \
        else tuple(no_click_label)
    p = np.zeros((2, 2, 2, 2))
    for x, y in itertools.product((0, 1), repeat=2):
        # coin = 0: a = beta = x, b = alpha = y
        p[x, y, x, y] += p_empty

        # coin = 1: detect on the TMSV, A uses setting x, B uses setting y
        D = probs(r, theta, A_disp[x], B_disp[y])
        if labs[x] == 1:                             # relabel A's output
            D = D[::-1, :]
        if labs[y] == 1:                             # relabel B's output
            D = D[:, ::-1]
        p[:, :, x, y] += (1 - p_empty) * D
    return p


def model_distribution(p0, p_empty, r, theta, A_disp, B_disp,
                       no_click_label=0):
    """
    p(a,b,c) for the modified Fig. 2 model.
    A_disp = (A displacement when beta=0, when beta=1); same for B_disp with alpha.
    no_click_label: output (0 or 1) that 'no click' is mapped to, either one value
    for all settings or a pair (label for setting 0, label for setting 1), used by
    both A and B. Per-setting relabelling is the analogue of theta_j -> theta_j + pi
    in the paper's Pauli measurements.

    p(a,b,c) = sum_{alpha,beta} P(alpha) P(beta) [c = c(alpha,beta)] p(a,b|beta,alpha)
    """
    pab = bipartite_distribution(p_empty, r, theta, A_disp, B_disp,
                                 no_click_label)
    return tripartite_from_bipartite(pab, p0)


def tripartite_from_bipartite(pab, p0):
    """p(a,b,c) from p(a,b|x=beta, y=alpha) and P(bit = 0) = p0."""
    q = np.array([p0, 1 - p0])                       # P(alpha), P(beta)
    p = np.zeros((2, 2, 2))
    for al, be in itertools.product((0, 1), repeat=2):
        c = int(al == 0 and be == 0)
        p[:, :, c] += q[al] * q[be] * pab[:, :, be, al]
    return p


def l2(p, q):
    """Eq. (A1)."""
    return np.sqrt(np.sum((p - q) ** 2))


# ======================================================================
#  Bipartite A-B nonlocality (CHSH)
# ======================================================================

TSIRELSON = 2 * np.sqrt(2)


def correlators(pabxy):
    """E_xy = sum_ab (-1)^(a+b) p(a,b|x,y), as a 2x2 array [x, y]."""
    return np.einsum("abxy,ab->xy", pabxy, np.array([[1, -1], [-1, 1]]))


def chsh(pabxy):
    """
    Maximal CHSH value over the 8 equivalent forms of the inequality,
        S = max_{x',y'} | E00 + E01 + E10 + E11 - 2 E_{x'y'} |.
    This is invariant under relabelling the outputs or settings of the whole
    distribution. Note that no_click_label relabels only the coin = 1 (detection)
    part, not the coin = 0 part, so it is a different system and can change S.
    Local bound 2, Tsirelson 2 sqrt(2).
    """
    E = correlators(pabxy)
    S = max(abs(E.sum() - 2 * E[xp, yp]) for xp in (0, 1) for yp in (0, 1))
    return S, E


def chsh_of_params(prm, probs=detection_probs):
    """CHSH value and correlators of the fitted system prm (as returned by optimize_v)."""
    keys = ("p_empty", "r", "theta", "A_disp", "B_disp",
            "no_click_label")
    return chsh(bipartite_distribution(**{k: prm[k] for k in keys}, probs=probs))


def best_chsh_detection(r, theta=0.0, n_starts=10, seed=0):
    """
    Reference value: the largest CHSH value the TMSV with squeezing r reaches with
    displaced on/off detection, optimised over all four detector displacements
    (A and B independent) with p_empty = 0. Plays the role of S_max(omega) in the
    qubit model, but only for this measurement family and found numerically.

    Since the settings can be swapped freely, only the position of the minus sign
    is irrelevant; both overall signs of E00 + E01 + E10 - E11 are tried.
    Returns (S_best, A_disp, B_disp).
    """
    def form(x):
        A = [x[0] + 1j * x[1], x[2] + 1j * x[3]]
        B = [x[4] + 1j * x[5], x[6] + 1j * x[7]]
        E = correlators(bipartite_distribution(0.0, r, theta, A, B))
        return E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1], A, B

    rng = np.random.default_rng(seed)
    best = (-np.inf, None, None)
    for sign in (1, -1):
        for _ in range(n_starts):
            res = minimize(lambda x: -sign * form(x)[0], rng.normal(0, 1, 8),
                           method="L-BFGS-B", bounds=[(-4, 4)] * 8,
                           options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 2000})
            if -res.fun > best[0]:
                _, A, B = form(res.x)
                best = (-res.fun, A, B)
    return best


# ======================================================================
#  Free parameters and optimization
# ======================================================================
#
# p0 is optimized by default (free_p0=True). The paper fixes it from C's marginal,
#   p0^2 = W_v(c=1) = 1/2 - v/6   (App. A),
# which is only necessary for an exact fit; when the fit is not exact, letting p0
# move can trade a small error in C's marginal for a better overall distance.
# Use free_p0=False (or --fix-p0) to recover the paper's choice.
#
# Redundancies (fixed, not optimized):
#   * The TMSV itself is never displaced: a displacement of the state would only
#     shift the detector displacements, so it would double-count them. All
#     displacement sits in the detectors (A_disp, B_disp).
#   * theta only enters through Re(e^{-i theta} mu nu), so it can be absorbed
#     into the phases of the detector displacements: theta = 0 is WLOG.
#
# Optimized:  p0, p_empty, r, A_disp[0], A_disp[1], B_disp[0], B_disp[1]
#             (with symmetric=True: B_disp = A_disp, as for M_j in the paper)

R_MAX = 3.0

# p_empty must satisfy 0 < p_empty < 1 strictly. An open interval has no
# minimum when the optimum lies at p_empty -> 0 (or 1), so it is enforced as
# P_EMPTY_EPS <= p_empty <= 1 - P_EMPTY_EPS. Set with --p-empty-eps.
P_EMPTY_EPS = 1e-3


def p_empty_bounds():
    return (P_EMPTY_EPS, 1 - P_EMPTY_EPS)


# If set to a number, p_empty is held at exactly that value in every optimiser
# (0 and 1 included; P_EMPTY_EPS is then irrelevant). Used by sweep_max_S.
P_EMPTY_FIXED = None


def unpack(x, symmetric):
    p_empty, r = x[0], x[1]
    if P_EMPTY_FIXED is not None:      # x[0] is then a dummy the optimiser ignores
        p_empty = P_EMPTY_FIXED
    A = [x[2] + 1j * x[3], x[4] + 1j * x[5]]
    B = A if symmetric else [x[6] + 1j * x[7], x[8] + 1j * x[9]]
    return p_empty, r, A, B


def p0_analytic(v):
    """Paper's value, from matching C's marginal: p0^2 = 1/2 - v/6."""
    return np.sqrt(0.5 - v / 6)


def optimize_v(v, symmetric=True, no_click_label=0, n_starts=40, seed=0,
               theta=0.0, free_p0=True):
    target = W_target(v)
    n = 6 if symmetric else 10
    bounds = [p_empty_bounds(), (0, R_MAX)] + [(-3, 3)] * (n - 2)
    if free_p0:
        bounds.append((0, 1))                        # p0 is the last entry of x

    def get_p0(x):
        return x[n] if free_p0 else p0_analytic(v)

    def cost(x):
        p_empty, r, A, B = unpack(x, symmetric)
        p = model_distribution(get_p0(x), p_empty, r, theta, A, B,
                               no_click_label)
        return l2(p, target) ** 2

    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        x0 = [rng.uniform(*p_empty_bounds()), rng.uniform(0, 1.5)] + list(rng.normal(0, 1, n - 2))
        if free_p0:   # half the starts at the paper's p0, half random
            x0.append(p0_analytic(v) if k % 2 == 0 else rng.uniform(0, 1))
        res = minimize(cost, x0, method="L-BFGS-B", bounds=bounds,
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    p_empty, r, A, B = unpack(best.x, symmetric)
    p0 = get_p0(best.x)
    params = dict(p0=p0, p_empty=p_empty, r=r, theta=theta,
                  A_disp=A, B_disp=B, no_click_label=no_click_label)
    return np.sqrt(best.fun), params


def best_over_labels(v, **kw):
    """Try all per-setting labellings of the click outcome and keep the best."""
    results = [optimize_v(v, no_click_label=lab, **kw)
               for lab in itertools.product((0, 1), repeat=2)]
    return min(results, key=lambda t: t[0])


# ======================================================================
#  Tasks: max of S over v, l2-vs-S trade-off, l2 with a lower bound on S
# ======================================================================
#
#  (1) scan_max_S   : largest S among the best-fitting systems at each v
#                     (l2 <= l2_min(v) + tol), maximised over v in [v_lo, v_hi]
#  (2) "tradeoff"   : minimise  l2 - w_S * S    (w_S = 1: equal weight)
#  (3) "constrained": minimise  l2  subject to  S >= S_min
#
#  S is the largest of the 8 smooth CHSH forms F_k. Because
#      min_x [l2(x) - w_S max_k F_k(x)]  =  min_k min_x [l2(x) - w_S F_k(x)]
#  and  {x : max_k F_k(x) >= S_min}  =  union_k {x : F_k(x) >= S_min},
#  both (2) and (3) are solved exactly by optimising each form separately and
#  keeping the best result, which avoids the kinks of the max.
#
#  Inside these optimisers the click probabilities come from the closed-form
#  Fock expression (identical to the Gaussian one to ~1e-16, ~25x faster).
#  Every reported number is recomputed with the Gaussian detection_probs.

CHSH_FORMS = [(xp, yp, s) for xp in (0, 1) for yp in (0, 1) for s in (1, -1)]
LABELS = list(itertools.product((0, 1), repeat=2))


def chsh_form(E, form):
    """One of the 8 CHSH expressions: s * (E00 + E01 + E10 + E11 - 2 E_{x'y'})."""
    xp, yp, s = form
    return s * (E.sum() - 2 * E[xp, yp])


def S_from_E(E):
    """S = max over the 8 forms (same as chsh())."""
    return max(chsh_form(E, f) for f in CHSH_FORMS)


def _evaluate(x, v, symmetric, free_p0, lab, theta=0.0, probs=detection_probs_fock):
    """(l2 distance to W_v, correlators E_xy) of the system with parameter vector x."""
    n = 6 if symmetric else 10
    p_empty, r, A, B = unpack(x, symmetric)
    p0 = x[n] if free_p0 else p0_analytic(v)
    pab = bipartite_distribution(p_empty, r, theta, A, B, lab, probs=probs)
    return l2(tripartite_from_bipartite(pab, p0), W_target(v)), correlators(pab)


def _params(x, v, symmetric, free_p0, lab, theta=0.0):
    """Parameter vector x -> parameter dict in the optimize_v format."""
    n = 6 if symmetric else 10
    p_empty, r, A, B = unpack(x, symmetric)
    return dict(p0=x[n] if free_p0 else p0_analytic(v), p_empty=p_empty, r=r,
                theta=theta, A_disp=A, B_disp=B, no_click_label=lab)


def solve(v, mode, symmetric=True, free_p0=True, n_starts=8, seed=0,
          w_S=1.0, S_min=None, x_inits=(), theta=0.0, return_all=False):
    """
    mode = "fit"        : minimise l2^2 (same objective as optimize_v)
           "tradeoff"   : minimise l2 - w_S * S
           "constrained": minimise l2 subject to S >= S_min
    Tries all four click labellings (and, for "tradeoff"/"constrained", all 8
    CHSH forms) from n_starts random starts plus the warm starts x_inits.
    Returns (params, x) of the best result, or (None, None) if no start reached
    a feasible point in "constrained" mode. With return_all=True, also returns
    the list of all end points [(objective, x, lab, form)].

    "constrained" runs in two stages (see solve_constrained): the fast
    trade-off optimisation first supplies good starting points for every
    labelling and CHSH form, from which SLSQP then enforces S >= S_min.
    """
    if mode == "constrained":
        return solve_constrained(v, S_min, symmetric, free_p0, n_starts, seed,
                                 theta=theta, return_all=return_all)
    n = 6 if symmetric else 10
    bounds = [p_empty_bounds(), (0, R_MAX)] + [(-3, 3)] * (n - 2) + ([(0, 1)] if free_p0 else [])
    lo, hi = np.array(bounds).T

    rng = np.random.default_rng(seed)
    starts = [np.asarray(x, float) for x in x_inits]
    for k in range(n_starts):
        x0 = [rng.uniform(*p_empty_bounds()), rng.uniform(0, 1.5)] + list(rng.normal(0, 1, n - 2))
        if free_p0:
            x0.append(p0_analytic(v) if k % 2 == 0 else rng.uniform(0, 1))
        starts.append(np.array(x0))

    forms = [None] if mode == "fit" else CHSH_FORMS
    best = (np.inf, None, None)                      # (objective, x, lab)
    ends = []
    for lab in LABELS:
        ev = lambda x: _evaluate(x, v, symmetric, free_p0, lab, theta)
        for form in forms:
            for x0 in starts:
                x0 = np.clip(x0, lo, hi)
                if mode == "fit":
                    res = minimize(lambda x: ev(x)[0] ** 2, x0, method="L-BFGS-B",
                                   bounds=bounds,
                                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
                elif mode == "tradeoff":
                    def f(x):
                        d, E = ev(x)
                        return d - w_S * chsh_form(E, form)
                    res = minimize(f, x0, method="L-BFGS-B", bounds=bounds,
                                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
                else:
                    raise ValueError(mode)

                # score with the true (non-smooth) objective
                xs = np.clip(res.x, lo, hi)
                d, E = ev(xs)
                S = S_from_E(E)
                obj = {"fit": d ** 2, "tradeoff": d - w_S * S}[mode]
                ends.append((obj, xs, lab, form))
                if obj < best[0]:
                    best = (obj, xs, lab)

    if best[1] is None:
        return (None, None, ends) if return_all else (None, None)
    out = (_params(best[1], v, symmetric, free_p0, best[2], theta), best[1])
    return out + (ends,) if return_all else out


def solve_constrained(v, S_min, symmetric=True, free_p0=True, n_starts=8, seed=0,
                      theta=0.0, k_warm=2, return_all=False):
    """
    Task 3: minimise l2 subject to S >= S_min.

    Stage 1: the trade-off optimisation (l2 - S) from n_starts random starts, for
    every labelling and CHSH form, gives points with high S and small l2.
    Stage 2: from the k_warm best stage-1 points of each (labelling, form),
    SLSQP minimises l2^2 subject to F_form >= S_min. Since S = max_k F_k, the
    best feasible result over all forms is the solution of the full problem.
    Returns (params, x) as solve(), or (None, None) if nothing feasible was found.
    """
    n = 6 if symmetric else 10
    bounds = [p_empty_bounds(), (0, R_MAX)] + [(-3, 3)] * (n - 2) + ([(0, 1)] if free_p0 else [])
    lo, hi = np.array(bounds).T
    _, _, stage1 = solve(v, "tradeoff", symmetric, free_p0, n_starts, seed,
                         w_S=1.0, theta=theta, return_all=True)
    groups = {}
    for obj, x, lab, form in stage1:
        groups.setdefault((lab, form), []).append((obj, x))

    best, ends = (np.inf, None, None), []
    for (lab, form), pts in groups.items():
        ev = lambda x: _evaluate(x, v, symmetric, free_p0, lab, theta)
        cons = {"type": "ineq", "fun": lambda x: chsh_form(ev(x)[1], form) - S_min}
        for _, x0 in sorted(pts, key=lambda t: t[0])[:k_warm]:
            res = minimize(lambda x: ev(x)[0] ** 2, x0, method="SLSQP",
                           bounds=bounds, constraints=[cons],
                           options={"ftol": 1e-14, "maxiter": 1000})
            xs = np.clip(res.x, lo, hi)
            d, E = ev(xs)
            if S_from_E(E) < S_min - 1e-9:
                continue                             # infeasible end point
            ends.append((d, xs, lab, form))
            if d < best[0]:
                best = (d, xs, lab)

    if best[1] is None:
        return (None, None, ends) if return_all else (None, None)
    out = (_params(best[1], v, symmetric, free_p0, best[2], theta), best[1])
    return out + (ends,) if return_all else out


def max_S_within_l2(v, d_max, starts, symmetric=True, free_p0=True, theta=0.0):
    """
    Maximise S subject to l2 <= d_max, from the given starting points
    [(x, lab), ...] (which should already satisfy, or nearly satisfy, l2 <= d_max).
    Each of the 8 CHSH forms is maximised separately (SLSQP) and the best kept.
    Returns (S, x, lab), or None if no feasible end point was found.
    """
    n = 6 if symmetric else 10
    bounds = [p_empty_bounds(), (0, R_MAX)] + [(-3, 3)] * (n - 2) + ([(0, 1)] if free_p0 else [])
    lo, hi = np.array(bounds).T
    best = None
    for x0, lab in starts:
        ev = lambda x: _evaluate(x, v, symmetric, free_p0, lab, theta)
        for form in CHSH_FORMS:
            cons = {"type": "ineq", "fun": lambda x: d_max ** 2 - ev(x)[0] ** 2}
            res = minimize(lambda x: -chsh_form(ev(x)[1], form), np.clip(x0, lo, hi),
                           method="SLSQP", bounds=bounds, constraints=[cons],
                           options={"ftol": 1e-12, "maxiter": 1000})
            xs = np.clip(res.x, lo, hi)
            d, E = ev(xs)
            if d > d_max * (1 + 1e-6):
                continue                             # infeasible end point
            S = S_from_E(E)
            if best is None or S > best[0]:
                best = (S, xs, lab)
        # the start itself is a valid fallback if it satisfies the constraint
        d, E = ev(np.clip(x0, lo, hi))
        if d <= d_max and (best is None or S_from_E(E) > best[0]):
            best = (S_from_E(E), np.clip(x0, lo, hi), lab)
    return best


def gaussian_l2_and_S(v, prm):
    """l2 distance and S of a parameter dict, recomputed with the Gaussian formulas."""
    return l2(model_distribution(**prm), W_target(v)), chsh_of_params(prm)[0]


def scan_max_S(v_lo, v_hi, n_points, symmetric=True, free_p0=True, n_starts=8,
               seed=0, exact_tol=1e-6, n_max_starts=4, n_refine=9):
    """
    Task 1: the largest S over v in [v_lo, v_hi].

    Where W_v can be reproduced exactly, a whole family of systems does so, with
    different S, so "S of the fit" is not unique. For each v the scan therefore
      1. fits the model: minimum l2 distance l2_min(v);
      2. if the fit is exact (l2_min <= exact_tol): maximises S over all systems
         with l2 <= exact_tol, starting from the n_max_starts exact fit end
         points with the highest S (and from the previous v's solution).
         Off the family l2 grows linearly, so this changes S by only ~exact_tol;
      3. otherwise: takes the S of the best fit (the largest S if several
         distinct optima reach l2_min). No slack is allowed here, because l2 is
         flat at an inexact minimum and any slack would let S drift.
    If the maximum over the grid is interior, it is refined on a finer grid of
    n_refine points between the neighbouring grid points.

    Returns (rows, best) with
      rows = [(v, l2_min, S_fit, S_max, exact, p_empty, r), ...]
             (S_fit: S of the l2-optimal point; p_empty, r: of the S_max system)
      best = (v, params) of the system with the largest S.
    """
    def at_v(v, prev):
        inits = [x for x, _ in prev]
        prm_fit, _, ends = solve(v, "fit", symmetric, free_p0, n_starts, seed,
                                 x_inits=inits, return_all=True)
        d_min = np.sqrt(min(e[0] for e in ends))
        exact = d_min <= exact_tol
        d_max = exact_tol if exact else d_min * (1 + 1e-9)
        cands = []
        for obj, x, lab, _ in ends:
            if np.sqrt(obj) <= d_max:
                S = S_from_E(_evaluate(x, v, symmetric, free_p0, lab)[1])
                cands.append((S, x, lab))
        cands.sort(key=lambda c: -c[0])
        if exact:
            starts = [(x, lab) for _, x, lab in cands[:n_max_starts]] + list(prev)
            _, x, lab = max_S_within_l2(v, d_max, starts, symmetric, free_p0)
        else:
            _, x, lab = cands[0]
        prm = _params(x, v, symmetric, free_p0, lab)
        d_fit, S_fit = gaussian_l2_and_S(v, prm_fit)
        row = (v, d_fit, S_fit, gaussian_l2_and_S(v, prm)[1], exact,
               prm["p_empty"], prm["r"])
        return row, [(x, lab)], prm

    rows, sols, prev = [], [], []
    grid = np.linspace(v_lo, v_hi, n_points)
    for v in grid:
        row, prev, prm = at_v(v, prev)
        rows.append(row)
        sols.append((prev, prm))

    i = int(np.argmax([row[3] for row in rows]))
    best_S, best = rows[i][3], (rows[i][0], sols[i][1])
    if 0 < i < n_points - 1 and n_refine > 0:        # interior maximum: refine
        prev = sols[i - 1][0]
        for v in np.linspace(grid[i - 1], grid[i + 1], n_refine + 2)[1:-1]:
            row, prev, prm = at_v(v, prev + sols[i][0])
            if row[3] > best_S:
                best_S, best = row[3], (v, prm)
    return rows, best


# ======================================================================
#  Maximum S, with no reference to W_v
# ======================================================================
#
#  S depends only on the A-B part of the system: p_empty, r, the detector
#  displacements and the click labels (p0 and v do not enter). max_S maximises
#  S over all of these; with P_EMPTY_FIXED set, p_empty is held fixed instead.
#  As in the tasks, each of the 8 CHSH forms is maximised separately (smooth)
#  and the best kept, which gives exactly the maximum of S. The closed-form
#  probabilities are used inside the optimiser; reported values are
#  recomputed with the Gaussian formulas.

def max_S(symmetric=True, n_starts=8, seed=0, theta=0.0):
    """
    Largest CHSH value S over p_empty (within its bounds, or fixed via
    P_EMPTY_FIXED), r, the detector displacements and the click labels.
    Returns (S, params); params has the usual keys, with p0 = None since p0
    does not enter S.
    """
    n = 6 if symmetric else 10
    bounds = [p_empty_bounds(), (0, R_MAX)] + [(-3, 3)] * (n - 2)
    lo, hi = np.array(bounds).T
    rng = np.random.default_rng(seed)
    starts = [np.array([rng.uniform(*p_empty_bounds()), rng.uniform(0, 1.5)]
                       + list(rng.normal(0, 1, n - 2))) for _ in range(n_starts)]
    best = (-np.inf, None, None)
    for lab in LABELS:
        def corr(x, lab=lab):
            p_empty, r, A, B = unpack(x, symmetric)
            return correlators(bipartite_distribution(p_empty, r, theta, A, B, lab,
                                                      probs=detection_probs_fock))
        for form in CHSH_FORMS:
            for x0 in starts:
                res = minimize(lambda x: -chsh_form(corr(x), form), x0,
                               method="L-BFGS-B", bounds=bounds,
                               options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
                xs = np.clip(res.x, lo, hi)
                S = S_from_E(corr(xs))
                if S > best[0]:
                    best = (S, xs, lab)
    _, x, lab = best
    p_empty, r, A, B = unpack(x, symmetric)
    prm = dict(p0=None, p_empty=p_empty, r=r, theta=theta, A_disp=A, B_disp=B,
               no_click_label=lab)
    return chsh_of_params(prm)[0], prm


def sweep_max_S(values, **kw):
    """max_S with p_empty held fixed at each value; returns [(p_empty, S, params)]."""
    global P_EMPTY_FIXED
    old, out = P_EMPTY_FIXED, []
    try:
        for pe in values:
            P_EMPTY_FIXED = float(pe)
            S, prm = max_S(**kw)
            out.append((float(pe), S, prm))
    finally:
        P_EMPTY_FIXED = old
    return out


def best_p0(pab, v):
    """
    p0 in [0, 1] that brings p(a,b,c) closest to W_v (minimum l2) for a fixed
    A-B distribution pab. S does not depend on p0, so this does not change S.
    Coarse grid first, then a bounded 1-D refinement around the best grid point.
    Returns (p0, p(a,b,c), l2).
    """
    from scipy.optimize import minimize_scalar
    W = W_target(v)
    f = lambda q: l2(tripartite_from_bipartite(pab, q), W)
    grid = np.linspace(0, 1, 201)
    k = int(np.argmin([f(q) for q in grid]))
    lo_q, hi_q = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    res = minimize_scalar(f, bounds=(lo_q, hi_q), method="bounded",
                          options={"xatol": 1e-12})
    p0 = res.x if res.fun <= f(grid[k]) else grid[k]
    p = tripartite_from_bipartite(pab, p0)
    return p0, p, l2(p, W)


def report_max_S(title, S, prm, vs=()):
    """
    Print one max-S result: the parameters, S, and for each v in vs the full
    distribution P(a,b,c), with p0 chosen to best match W_v (best_p0; p0 does
    not change S). Returns [(v, p0, P(a,b,c)), ...].
    """
    keys = ("p_empty", "r", "theta", "A_disp", "B_disp", "no_click_label")
    pab = bipartite_distribution(**{k: prm[k] for k in keys})
    fits = [(v, *best_p0(pab, v)[:2]) for v in vs]
    lab = prm["no_click_label"]
    lab = (lab, lab) if np.isscalar(lab) else lab

    print("=" * 60)
    print(f" {title}")
    print("=" * 60)
    print(" Parameters:")
    print(f"   p_empty  = {prm['p_empty']:.6f}")
    print(f"   r        = {prm['r']:.6f}")
    for j in (0, 1):
        print(f"   alpha_{j}  = {fmt_c(prm['A_disp'][j])}   (A, setting {j}; "
              f"no click -> a = {lab[j]})")
    for j in (0, 1):
        print(f"   beta_{j}   = {fmt_c(prm['B_disp'][j])}   (B, setting {j}; "
              f"no click -> b = {lab[j]})")
    if prm["p_empty"] > 1 - 1e-12:
        print("   (p_empty = 1: no quantum rounds, so r and the displacements have no effect)")
    print(f" CHSH S = {S:.6f}")
    if fits:
        print(" P(a,b,c):")
        print("   a b c    " + "".join(f"{'v = %.6f' % v:>16}" for v, _, _ in fits))
        for a, b, c in itertools.product((0, 1), repeat=3):
            print(f"   {a} {b} {c}    " + "".join(f"{p[a, b, c]:16.8f}" for _, _, p in fits))
        print("   p0       " + "".join(f"{p0:16.8f}" for _, p0, _ in fits))
    print()
    return fits


# ======================================================================
#  Reporting
# ======================================================================

def fmt_c(z, nd=5):
    """Format a complex number compactly, e.g. 0.52876+0.00000i."""
    z = complex(z)
    return f"{z.real:+.{nd}f}{z.imag:+.{nd}f}i"


def report(v, d, prm, chsh_ref_starts=10):
    """
    Print the chosen parameters, all 8 output probabilities, the l2 distance and
    the A-B CHSH value of the fitted system. Returns (S, S_ref) (S_ref is None
    when chsh_ref_starts = 0).

    Naming (to match the click_probabilities.py notation):
      alpha_j = detector displacement of party A (no click = |alpha_j>), used when
                the classical bit from source beta is j
      beta_j  = detector displacement of party B (no click = |beta_j>),  used when
                the classical bit from source alpha is j
      r, theta     = squeezing, xi = r e^{i theta}
    """
    p = model_distribution(**prm)
    W = W_target(v)
    lab = prm["no_click_label"]
    lab = (lab, lab) if np.isscalar(lab) else lab

    print("=" * 60)
    print(f" v = {v}")
    print("=" * 60)
    print(" TMSV (not displaced):")
    print(f"   r        = {prm['r']:.6f}")
    print(f"   theta    = {prm['theta']:.6f}")
    print(" Detector displacements (no click = coherent-state projection):")
    for j in (0, 1):
        print(f"   alpha_{j}  = {fmt_c(prm['A_disp'][j])}   (party A, setting {j}; "
              f"no click -> a = {lab[j]})")
    for j in (0, 1):
        print(f"   beta_{j}   = {fmt_c(prm['B_disp'][j])}   (party B, setting {j}; "
              f"no click -> b = {lab[j]})")
    print(" Classical parts:")
    print(f"   p0       = {prm['p0']:.6f}   (P(bit = 0) for the two classical sources;"
          f" paper's value {p0_analytic(v):.6f})")
    lo_pe, hi_pe = p_empty_bounds()
    on_bound = min(abs(prm["p_empty"] - lo_pe), abs(prm["p_empty"] - hi_pe)) < 1e-9
    if P_EMPTY_FIXED is not None:
        print(f"   p_empty  = {prm['p_empty']:.6f}   (P(coin = 0) in source gamma; held fixed)")
    else:
        print(f"   p_empty  = {prm['p_empty']:.6f}   (P(coin = 0) in source gamma; allowed "
              f"[{lo_pe:g}, {hi_pe:g}]" + (", at its bound)" if on_bound else ")"))
    print(" Output probabilities:")
    print("   a b c    p_model(a,b,c)   W_v(a,b,c)    difference")
    for a, b, c in itertools.product((0, 1), repeat=3):
        print(f"   {a} {b} {c}    {p[a,b,c]:.8f}       {W[a,b,c]:.8f}    "
              f"{p[a,b,c] - W[a,b,c]:+.2e}")
    print(f"   sum      {p.sum():.8f}")
    print(f" l2 distance = {d:.4e}")

    # ---- Bipartite A-B nonlocality of the fitted system ----
    S, E = chsh_of_params(prm)
    S_fock, _ = chsh_of_params(prm, probs=detection_probs_fock)
    keys = ("p_empty", "r", "theta", "A_disp", "B_disp", "no_click_label")
    pab = bipartite_distribution(**{k: prm[k] for k in keys})
    print(" Bipartite A-B nonlocality of the fitted system, p(a,b|x=beta, y=alpha):")
    print("   x y    p(0,0|xy)   p(0,1|xy)   p(1,0|xy)   p(1,1|xy)      E_xy")
    for x, y in itertools.product((0, 1), repeat=2):
        print(f"   {x} {y}   " + "  ".join(f"{pab[a, b, x, y]:.8f}"
                                        for a, b in itertools.product((0, 1), repeat=2))
              + f"   {E[x, y]:+.6f}")
    verdict = "violates CHSH" if S > 2 + 1e-9 else "no CHSH violation"
    print(f"   CHSH S         = {S:.6f}   (S - 2 = {S - 2:+.6f}; local bound 2, "
          f"Tsirelson {TSIRELSON:.6f})  -> {verdict}")
    print(f"   S, Fock check  = {S_fock:.6f}")
    S_ref = None
    if chsh_ref_starts > 0:
        S_ref, _, _ = best_chsh_detection(prm["r"], prm["theta"],
                                          n_starts=chsh_ref_starts)
        bound = 2 * prm["p_empty"] + (1 - prm["p_empty"]) * S_ref
        print(f"   S_ref(r)       = {S_ref:.6f}   (best S of this TMSV with displaced "
              f"on/off detection, p_empty = 0)")
        print(f"   bound          = {bound:.6f}   (2 p_empty + (1 - p_empty) S_ref)")
    if d > 1e-8:
        print(f"   note: the fit is not exact (l2 = {d:.2e}); S describes the fitted"
              f" system, which only approximates W_v.")
    print()
    return S, S_ref


def print_probability_tables(results, title=""):
    """
    Side-by-side tables over v, computed with the Gaussian formulas:
      p_model(a,b,c), W_v(a,b,c), the A-B distribution p(a,b|x=beta, y=alpha),
      and the correlators E_xy with the CHSH value S.
    results: list of (v, params) as returned by the optimisers.
    """
    if not results:
        return
    keys = ("p_empty", "r", "theta", "A_disp", "B_disp", "no_click_label")
    vs = [v for v, _ in results]
    P = [model_distribution(**prm) for _, prm in results]
    W = [W_target(v) for v in vs]
    PAB = [bipartite_distribution(**{k: prm[k] for k in keys}) for _, prm in results]
    CH = [chsh(pab) for pab in PAB]
    bits3 = list(itertools.product((0, 1), repeat=3))
    bits2 = list(itertools.product((0, 1), repeat=2))

    def head(label):
        return f"   {label:<9}" + "".join(f"{'v = %.6f' % v:>16}" for v in vs)

    def line(label, vals, fmt="{:16.8f}"):
        return f"   {label:<9}" + "".join(fmt.format(x) for x in vals)

    print("=" * (12 + 16 * len(vs)))
    print(f" Probability tables{': ' + title if title else ''}")
    print("=" * (12 + 16 * len(vs)))

    print(" Output probabilities p_model(a,b,c):")
    print(head("a b c"))
    for a, b, c in bits3:
        print(line(f"{a} {b} {c}", [p[a, b, c] for p in P]))
    print(line("l2", [l2(p, w) for p, w in zip(P, W)]))
    print(line("p_empty", [prm["p_empty"] for _, prm in results]))

    print("\n Target W_v(a,b,c):")
    print(head("a b c"))
    for a, b, c in bits3:
        print(line(f"{a} {b} {c}", [w[a, b, c] for w in W]))

    print("\n A-B distribution p(a,b|x,y), x = beta, y = alpha:")
    print(head("x y|a b"))
    for x, y in bits2:
        for a, b in bits2:
            print(line(f"{x} {y}|{a} {b}", [pab[a, b, x, y] for pab in PAB]))

    print("\n Correlators and CHSH:")
    print(head(""))
    for x, y in bits2:
        print(line(f"E{x}{y}", [E[x, y] for _, E in CH], "{:+16.6f}"))
    print(line("S", [S for S, _ in CH], "{:16.6f}"))
    print()


# ======================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=float, nargs="+", default=None,
                    help="one or more visibilities; omit to scan a default list")
    ap.add_argument("--asymmetric", action="store_true",
                    help="let A and B have independent detector displacements")
    ap.add_argument("--starts", type=int, default=40, help="random restarts")
    ap.add_argument("--fix-p0", action="store_true",
                    help="fix p0 = sqrt(1/2 - v/6) as in the paper instead of optimizing it")
    ap.add_argument("--chsh-ref-starts", type=int, default=10,
                    help="restarts for the reference CHSH search S_ref(r); 0 skips it")
    # ---- tasks ----
    ap.add_argument("--scan-S", action="store_true",
                    help="task 1: find the v in --scan-range where S of the l2 fit is largest")
    ap.add_argument("--scan-range", type=float, nargs=2, default=[0, 1],
                    metavar=("V_LO", "V_HI"))
    ap.add_argument("--scan-points", type=int, default=40)
    ap.add_argument("--exact-tol", type=float, default=1e-6,
                    help="task 1: a fit with l2 <= EXACT_TOL counts as exact")
    ap.add_argument("--tradeoff", action="store_true",
                    help="task 2: minimise l2 - w_S * S for each v")
    ap.add_argument("--weight-S", type=float, default=1.0,
                    help="w_S in task 2 (1 = l2 and S equally weighted)")
    ap.add_argument("--min-S", type=float, nargs="?", const=2.440464, default=None,
                    help="task 3: minimise l2 subject to S >= MIN_S (default 2.440464)")
    ap.add_argument("--p-empty-eps", type=float, default=P_EMPTY_EPS,
                    help="keep p_empty in [EPS, 1 - EPS], i.e. strictly inside (0, 1)")
    ap.add_argument("--max-S", action="store_true",
                    help="maximise S: first with all parameters free, then with p_empty "
                         "fixed at 0, STEP, ..., 1; prints the parameters, S and P(a,b,c) "
                         "for each --v (p0 chosen to best match W_v)")
    ap.add_argument("--p-empty-step", type=float, default=0.1,
                    help="step of the fixed-p_empty runs in --max-S "
                         "(default 0.1: 11 runs; 0 skips them)")
    ap.add_argument("--max-S-csv", default="max_S_results.csv",
                    help="CSV file for the --max-S results")
    ap.add_argument("--task-starts", type=int, default=8,
                    help="random starts per labelling (and CHSH form) in the tasks")
    args = ap.parse_args()
    if not 0 <= args.p_empty_eps < 0.5:
        ap.error("--p-empty-eps must be in [0, 0.5)")
    P_EMPTY_EPS = args.p_empty_eps          # module-level: read by p_empty_bounds()
    kw = dict(symmetric=not args.asymmetric, n_starts=args.starts,
              free_p0=not args.fix_p0)
    tkw = dict(symmetric=not args.asymmetric, free_p0=not args.fix_p0,
               n_starts=args.task_starts)

    vs = args.v if args.v is not None else \
        [622070/1000000, 623250/1000000, 623875/1000000, 624500/1000000]

    if args.max_S:
        import csv
        skw = dict(symmetric=not args.asymmetric, n_starts=args.task_starts)
        lo_pe, hi_pe = p_empty_bounds()
        print("\nMAXIMUM CHSH VALUE S   (p0 is chosen per v to best match W_v; "
              "it does not change S)\n")

        S, prm = max_S(**skw)
        runs = [("free", S, prm,
                 report_max_S(f"All parameters free (p_empty in [{lo_pe:g}, {hi_pe:g}])",
                              S, prm, vs))]
        if args.p_empty_step > 0:
            values = np.round(np.arange(0, 1 + 1e-9, args.p_empty_step), 10)
            for pe, S, prm in sweep_max_S(values, **skw):
                runs.append((f"{pe:g}", S, prm,
                             report_max_S(f"p_empty fixed at {pe:g}", S, prm, vs)))

        bits3 = list(itertools.product((0, 1), repeat=3))
        with open(args.max_S_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "v", "S", "p_empty", "p0", "r", "no_click_label",
                        "A_disp0", "A_disp1", "B_disp0", "B_disp1"]
                       + [f"P_{a}{b}{c}" for a, b, c in bits3])
            for name, S, prm, fits in runs:
                for v, p0, p in fits:
                    w.writerow([name, v, S, prm["p_empty"], p0, prm["r"],
                                str(prm["no_click_label"])]
                               + [str(complex(z)) for z in (*prm["A_disp"], *prm["B_disp"])]
                               + [p[a, b, c] for a, b, c in bits3])
        print(f" Saved to {args.max_S_csv}")
        raise SystemExit

    if args.scan_S or args.tradeoff or args.min_S is not None:
        if args.scan_S:
            v_lo, v_hi = args.scan_range
            print(f"\nTASK 1: maximum of S over v in [{v_lo}, {v_hi}] "
                  f"({args.scan_points} grid points)\n")
            rows, (v_best, prm) = scan_max_S(v_lo, v_hi, args.scan_points,
                                             exact_tol=args.exact_tol, **tkw)
            print("  S_fit: S of the minimum-l2 point (not unique where the fit is exact)")
            print(f"  S_max: exact fits (l2_min <= {args.exact_tol:g}): largest S over all "
                  f"systems with l2 <= {args.exact_tol:g};\n"
                  "         otherwise: S of the best fit\n")
            print("      v       l2_min    exact    S_fit      S_max    p_empty       r")
            for v, d, S_fit, S_max, ex, pe, r in rows:
                print(f"   {v:.6f}  {d:.4e}  {'yes' if ex else 'no ':>5}  {S_fit:.6f}  "
                      f"{S_max:.6f}  {pe:.6f}  {r:.6f}")
            d, S = gaussian_l2_and_S(v_best, prm)
            print(f"\n Maximum: S = {S:.6f} at v = {v_best:.6f} (l2 = {d:.4e})\n")
            report(v_best, d, prm, chsh_ref_starts=args.chsh_ref_starts)

        task_summary, tradeoff_res, constrained_res = [], [], []
        if args.tradeoff:
            print(f"\nTASK 2: minimise l2 - {args.weight_S:g} * S for each v\n")
            for v in vs:
                prm, _ = solve(v, "tradeoff", w_S=args.weight_S, **tkw)
                d, S = gaussian_l2_and_S(v, prm)
                print(f" objective l2 - w_S * S = {d - args.weight_S * S:.6f}")
                report(v, d, prm, chsh_ref_starts=args.chsh_ref_starts)
                task_summary.append(("tradeoff", v, d, S, prm["p_empty"], prm["r"]))
                tradeoff_res.append((v, prm))

        if args.min_S is not None:
            print(f"\nTASK 3: minimise l2 subject to S >= {args.min_S} for each v\n")
            for v in vs:
                prm, _ = solve(v, "constrained", S_min=args.min_S, **tkw)
                if prm is None:
                    print(f" v = {v}: no feasible point found (S >= {args.min_S})\n")
                    continue
                d, S = gaussian_l2_and_S(v, prm)
                print(f" constraint margin S - S_min = {S - args.min_S:+.2e}")
                report(v, d, prm, chsh_ref_starts=args.chsh_ref_starts)
                task_summary.append(("S>=%g" % args.min_S, v, d, S, prm["p_empty"],
                                     prm["r"]))
                constrained_res.append((v, prm))

        if task_summary:
            print(" Summary:  task          v        l2 distance   CHSH S     p_empty    r")
            for t, v, d, S, pe, r in task_summary:
                print(f"          {t:<12}  {v:.6f}  {d:.4e}   {S:.6f}   {pe:.6f}   {r:.6f}")
            print()
        print_probability_tables(tradeoff_res,
                                 f"task 2, minimise l2 - {args.weight_S:g} * S")
        print_probability_tables(constrained_res,
                                 f"task 3, minimise l2 subject to S >= {args.min_S}")
        raise SystemExit

    summary, fit_res = [], []
    for v in vs:
        d, prm = best_over_labels(v, **kw)
        S, S_ref = report(v, d, prm, chsh_ref_starts=args.chsh_ref_starts)
        summary.append((v, d, prm["p_empty"], S, S_ref))
        fit_res.append((v, prm))

    if len(vs) > 1:
        print(" Summary:   v        l2 distance   p_empty    CHSH S     S - 2      S_ref(r)")
        for v, d, pe, S, S_ref in summary:
            ref = f"{S_ref:.6f}" if S_ref is not None else "-"
            print(f"          {v:.6f}  {d:.4e}   {pe:.6f}   {S:.6f}   {S - 2:+.6f}   {ref}")
        print()
    print_probability_tables(fit_res, "minimum-l2 fit")