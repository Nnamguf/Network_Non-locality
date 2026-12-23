import numpy as np
import qutip as qu
from scipy.optimize import least_squares

# ---------------------------------------------------------------------------
# Building blocks (numeric versions of your sympy/qutip objects)
# ---------------------------------------------------------------------------
I2 = qu.qeye(2).full()
SZ = qu.sigmaz().full()
P0 = qu.fock_dm(2, 0).full()   # |0><0|
P1 = qu.fock_dm(2, 1).full()   # |1><1|


def M(theta):
    return np.array([[np.cos(theta), np.sin(theta)],
                     [np.sin(theta), -np.cos(theta)]])


def kron(*ops):
    out = np.array([[1.0]])
    for op in ops:
        out = np.kron(out, op)
    return out


def classical_pair(p):
    """p|00><00| + (1-p)|11><11|  (perfectly correlated classical bit)."""
    return p * qu.fock_dm(4, 0).full() + (1 - p) * qu.fock_dm(4, 3).full()


def rho_zeta(r):
    """Two-mode squeezed vacuum truncated to n = 0, 1 and renormalized:
    (|00> - tanh r |11>) / sqrt(1 + tanh^2 r)."""
    lam = np.tanh(r)
    psi = np.array([1.0, 0.0, 0.0, -lam]) / np.sqrt(1 + lam**2)
    return np.outer(psi, psi)


def party_projectors(theta0, theta1):
    """Projectors of A (or B), subsystem order (bit, coin, omega). Eq. (8)."""
    obs = (kron(SZ, P0, I2)
           + kron(P0, P1, M(theta0))
           + kron(P1, P1, M(theta1)))
    I8 = np.eye(8)
    return [(I8 + (-1) ** a * obs) / 2 for a in (0, 1)]


# Party C, subsystem order (alpha_C, beta_C)
C_obs = np.eye(4) - 2 * qu.fock_dm(4, 0).full()
C = [(np.eye(4) + (-1) ** c * C_obs) / 2 for c in (0, 1)]

# ---------------------------------------------------------------------------
# Subsystem bookkeeping
#   source order : 0 alpha_B, 1 alpha_C, 2 beta_A, 3 beta_C,
#                  4 coin_A,  5 coin_B,  6 omega_A, 7 omega_B
#   party order  : A = (beta_A, coin_A, omega_A)
#                  B = (alpha_B, coin_B, omega_B)
#                  C = (alpha_C, beta_C)
# ---------------------------------------------------------------------------
PARTY_ORDER = [2, 4, 6, 0, 5, 7, 1, 3]
AXES = PARTY_ORDER + [k + 8 for k in PARTY_ORDER]


def distribution(params):
    """p(a,b,c) from Eq. (3) for params = (p_0, p_empty, theta_0, theta_1, r)."""
    p_0, p_e, th0, th1, r = params

    rho_alpha = classical_pair(p_0)              # (alpha_B, alpha_C)
    rho_beta = classical_pair(p_0)               # (beta_A, beta_C)
    rho_gamma = np.kron(classical_pair(p_e), rho_zeta(r))  # (coin_A, coin_B, omega_A, omega_B)
    rho = kron(rho_alpha, rho_beta, rho_gamma)

    # Reorder the state so its subsystems line up with A (x) B (x) C
    rho = rho.reshape([2] * 16).transpose(AXES).reshape(256, 256)

    A = party_projectors(th0, th1)
    B = party_projectors(th0, th1)

    p = np.zeros((2, 2, 2))
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                op = kron(A[a], B[b], C[c])
                p[a, b, c] = np.real(np.sum(rho * op.T))   # = Tr[rho op]
    return p


def W(v):
    p = np.full((2, 2, 2), (1 - v) / 8)
    for idx in [(0, 0, 1), (0, 1, 0), (1, 0, 0)]:
        p[idx] += v / 3
    return p


# ---------------------------------------------------------------------------
# Optimization: minimize the l2 distance to W_v with random restarts
# ---------------------------------------------------------------------------
LOWER = [0, 0, -np.pi, -np.pi, 0]
UPPER = [1, 1, np.pi, np.pi, 6]


def fit(v, n_starts=30, seed=0):
    target = W(v).ravel()
    rng = np.random.default_rng(seed)

    def residuals(x):
        return distribution(x).ravel() - target

    best = None
    for _ in range(n_starts):
        x0 = rng.uniform(LOWER, UPPER)
        res = least_squares(residuals, x0, bounds=(LOWER, UPPER),
                            xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if best is None or res.cost < best.cost:
            best = res
    dist = np.linalg.norm(residuals(best.x))
    return best.x, dist


if __name__ == "__main__":
    names = ["p_0", "p_empty", "theta_0", "theta_1", "r"]
    for v in [622070/1000000, 623250/1000000, 623875/1000000, 624500/1000000]:
        x, dist = fit(v)
        print(f"\nv = {v}")
        for n, val in zip(names, x):
            print(f"  {n:8s} = {val: .6f}")
        print(f"  l2 distance          = {dist:.2e}")
        print(f"  check p_0 = sqrt(1/2 - v/6) = {np.sqrt(0.5 - v / 6):.6f}")
        print(f"  omega = arctan(tanh r)      = {np.arctan(np.tanh(x[4])):.6f}")

        p_model = distribution(x)
        p_target = W(v)
        print("\n  a b c   p_model(a,b,c)          W_v(a,b,c)              difference")
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    pm, pt = p_model[a, b, c], p_target[a, b, c]
                    print(f"  {a} {b} {c}   {pm:.17f}     {pt:.17f}     {pm - pt: .2e}")
        print(f"  sum     {p_model.sum():.17f}")
