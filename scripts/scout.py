"""
Fast-triage computational probe for SolveAll problem:
Uniform risk dominance of transformed Moore-Penrose estimators
(solveall:uniform-risk-dominance-of-transformed-moore-penrose-estimators)

Investigates:
1. Exact verification of Ledoit-Peche / RMT oracle formulas for precision matrix
   estimation in Frobenius loss when c = p/n > 1:
     - phi_or(x) = (c-1)/x - 2 Re v_check(x)  for x > 0
     - d0_or     = (c/(c-1)) * theta_{-1}(H) - v0  for x = 0 (null space)
     - (1/p) tr(S^+ Sigma^{-1}) -> v1*(1 - 1/c) - v0^2 / c
2. Exact comparison of asymptotic normalized risks (and suboptimality gaps
   relative to the rotation-equivariant oracle):
     - B_lin   = { alpha * S^+ + beta * I }
     - B_ridge = { (S + lambda * I)^{-1} }
     - B_RE    = all rotation-equivariant estimators
3. Minimax / two-point lower bounds under:
     (a) Elliptical Z_i = xi_i * g_i (satisfies verbatim problem statement:
         E[Z]=0, E[ZZ^T]=I, all moments bounded) -> exact O(1) unnormalized
         regret lower bound against B_lin = {alpha S^+ + beta I} at Sigma = sigma^2 I!
     (b) i.i.d. Gaussian Z_i ~ N(0, I_p): Chebyshev moment-matching pairs
         (mu_1, mu_2) on [m, M] -> exact E_K(1/t), Marchenko-Pastur spectral
         separation, Fisher/chi^2 distinguishability, and minimax rate of
         estimating theta_{-1}(H) = (1/p) tr(Sigma^{-1}) when c > 1!
4. Check whether ANY distribution H on [m, M] makes B_ridge or B_lin have zero
   (or near-zero) suboptimality gap relative to the Bayes oracle.
"""

import numpy as np
from scipy import optimize, linalg
import time

t0 = time.time()
rng = np.random.default_rng(42)

# ==============================================================================
# PART 1: Exact Marchenko-Pastur solver & verification of RMT oracle formulas
# ==============================================================================

def solve_mp_v(z, c, atoms, weights):
    """
    Solve companion MP equation for v(z) in C^+ (when Im(z) > 0) or real v > 0 (when z <= 0):
        z = -1/v + c * sum_k w_k * t_k / (1 + t_k * v)
    Equivalently, fixed point iteration on:
        v = 1 / (-z + c * sum_k w_k * t_k / (1 + t_k * v))
    """
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    z = np.asarray(z, dtype=np.complex128)
    # Initialize in upper half plane (or positive real if z <= 0)
    if np.all(np.imag(z) == 0) and np.all(np.real(z) <= 0):
        # Monotone on (0, inf): f(v) = -1/v + c sum w_k t_k/(1+t_k v) - z
        # f(0+) = -inf, f(inf) = -z >= 0 (actually at z=0, f(inf)=0, wait:
        # for c>1, as v->inf, -1/v + c/v = (c-1)/v > 0, so unique positive root!)
        def root_scalar(zr):
            def f(v):
                return -1.0/v + c * np.sum(weights * atoms / (1.0 + atoms * v)) - zr
            # Bracket
            lo = 1e-12
            hi = 1.0
            while f(hi) < 0:
                hi *= 2.0
            return optimize.brentq(f, lo, hi, xtol=1e-14, rtol=1e-14)
        if z.ndim == 0:
            return root_scalar(float(np.real(z)))
        return np.array([root_scalar(float(np.real(zi))) for zi in z])
    else:
        # Guaranteed-convergent Herglotz contraction fixed-point in C^+!
        # v = 1 / (-z + c * sum_k w_k * t_k / (1 + t_k * v))
        # Since Im(z) > 0 and Im(v) > 0 => Im(t_k / (1 + t_k v)) < 0 => Im(-z + c*s0) < 0
        # => Im(1 / (-z + c*s0)) > 0! So C^+ is mapped strictly into C^+.
        v = np.full_like(z, 0.5 + 0.5j, dtype=np.complex128)
        for _ in range(1500):
            denom = 1.0 + v[..., None] * atoms
            s0 = np.sum(weights * atoms / denom, axis=-1)
            v_fp = 1.0 / (-z + c * s0)
            v_next = 0.5 * v + 0.5 * v_fp
            err = np.max(np.abs(v_next - v))
            v = v_next
            if err < 1e-11:
                break
        return v

def mp_moments_and_oracle_check():
    print("=" * 78)
    print("PART 1: Monte Carlo verification of RMT formulas (c = p/n > 1)")
    print("=" * 78)
    c = 2.0
    n = 300
    p = int(c * n)
    # Non-isotropic population spectrum: half at 0.5, half at 2.5
    atoms = np.array([0.5, 2.5])
    weights = np.array([0.5, 0.5])
    diag_sigma = np.concatenate([np.full(p//2, atoms[0]), np.full(p - p//2, atoms[1])])
    inv_sigma = 1.0 / diag_sigma

    # Analytical RMT predictions
    v0 = solve_mp_v(0.0, c, atoms, weights)
    # v1 = v'(0): differentiate z = -1/v + c sum w t/(1+tv) => 1 = v1 * (1/v0^2 - c sum w t^2/(1+tv0)^2)
    dv_dz_inv = 1.0 / (v0**2) - c * np.sum(weights * (atoms**2) / ((1.0 + atoms * v0)**2))
    v1 = 1.0 / dv_dz_inv
    theta_m1 = np.sum(weights / atoms)
    theta_m2 = np.sum(weights / (atoms**2))

    pred_tr_Splus = v0 / c
    pred_tr_Splus2 = v1 / c
    pred_tr_Splus_SigInv = v1 * (1.0 - 1.0/c) - (v0**2) / c
    pred_tr_P0_SigInv = theta_m1 - v0 * (1.0 - 1.0/c)
    pred_d0_or = (c / (c - 1.0)) * theta_m1 - v0

    # Monte Carlo
    trials = 25
    mc_tr_Splus = []
    mc_tr_Splus2 = []
    mc_tr_Splus_SigInv = []
    mc_tr_P0_SigInv = []
    mc_d0_or = []
    mc_or_risk = []
    mc_lin_risk = []
    mc_ridge_risk = []

    # Precompute analytical phi_or on a grid? Better: evaluate exact v(lam + i*eps)
    for _ in range(trials):
        Z = rng.standard_normal((p, n))
        X = (np.sqrt(diag_sigma)[:, None]) * Z
        # SVD of X / sqrt(n)
        U, s, _ = linalg.svd(X / np.sqrt(n), full_matrices=True)
        lam = s**2  # length n (nonzero eigenvalues of S_n)
        U_nz = U[:, :n]
        U_0 = U[:, n:]

        # Exact finite-sample quantities
        mc_tr_Splus.append(np.sum(1.0 / lam) / p)
        mc_tr_Splus2.append(np.sum(1.0 / (lam**2)) / p)

        # u_j^T Sigma^{-1} u_j for each j
        u_SigInv_u_nz = np.sum((U_nz**2) * inv_sigma[:, None], axis=0)
        tr_P0_SigInv = np.sum((U_0**2) * inv_sigma[:, None])
        mc_tr_Splus_SigInv.append(np.sum((1.0 / lam) * u_SigInv_u_nz) / p)
        mc_tr_P0_SigInv.append(tr_P0_SigInv / p)
        mc_d0_or.append(tr_P0_SigInv / (p - n))

        # Finite-sample oracle RE risk (normalized by 1/p)
        d_nz_or = u_SigInv_u_nz
        d0_fs = tr_P0_SigInv / (p - n)
        # ||U diag(d) U^T - Sigma^{-1}||_F^2 = tr(Sigma^{-2}) - sum_{j<=n} d_j^2 - (p-n) d0^2
        # Wait: exact oracle achieves tr(Sigma^{-2}) - sum_{j<=n} (u_j^T Sigma^{-1} u_j)^2 - (p-n) d0_fs^2
        # For analytical asymptotic phi_or:
        v_check = solve_mp_v(lam + 1e-4j, c, atoms, weights)
        phi_or = (c - 1.0) / lam - 2.0 * np.real(v_check)
        # Risk of asymptotic oracle:
        risk_asymp_or = (
            np.sum(inv_sigma**2)
            + np.sum(phi_or**2) - 2.0 * np.sum(phi_or * u_SigInv_u_nz)
            + (p - n) * (pred_d0_or**2) - 2.0 * pred_d0_or * tr_P0_SigInv
        ) / p
        mc_or_risk.append(risk_asymp_or)

        # Oracle linear shrinkage: alpha S^+ + beta I
        A2 = np.sum(1.0 / (lam**2)) / p
        A1 = np.sum(1.0 / lam) / p
        B1 = np.sum((1.0 / lam) * u_SigInv_u_nz) / p
        M_mat = np.array([[A2, A1], [A1, 1.0]])
        ab = np.linalg.solve(M_mat, np.array([B1, theta_m1]))
        risk_lin = theta_m2 - ab @ np.array([B1, theta_m1])
        mc_lin_risk.append(risk_lin)

        # Oracle ridge: (S + l I)^{-1}
        def ridge_loss(lmb):
            d_nz = 1.0 / (lam + lmb)
            d_0 = 1.0 / lmb
            return (
                np.sum(inv_sigma**2)
                + np.sum(d_nz**2) - 2.0 * np.sum(d_nz * u_SigInv_u_nz)
                + (p - n) * (d_0**2) - 2.0 * d_0 * tr_P0_SigInv
            ) / p
        res = optimize.minimize_scalar(ridge_loss, bounds=(1e-3, 100.0), method='bounded')
        mc_ridge_risk.append(res.fun)

    print(f"Spectrum H = 0.5*delta_0.5 + 0.5*delta_2.5, c = {c}, n = {n}, p = {p}")
    print(f"  (1/p)tr(S^+):         RMT = {pred_tr_Splus:.6f} | MC = {np.mean(mc_tr_Splus):.6f}")
    print(f"  (1/p)tr((S^+)^2):     RMT = {pred_tr_Splus2:.6f} | MC = {np.mean(mc_tr_Splus2):.6f}")
    print(f"  (1/p)tr(S^+ Sig^-1):  RMT = {pred_tr_Splus_SigInv:.6f} | MC = {np.mean(mc_tr_Splus_SigInv):.6f}")
    print(f"  (1/p)tr(P0 Sig^-1):   RMT = {pred_tr_P0_SigInv:.6f} | MC = {np.mean(mc_tr_P0_SigInv):.6f}")
    print(f"  d0_or on ker(S):      RMT = {pred_d0_or:.6f} | MC = {np.mean(mc_d0_or):.6f}")
    print(f"  Normalized Frobenius risks:")
    print(f"    Asymp RE Oracle (phi_or, d0_or): {np.mean(mc_or_risk):.6f}")
    print(f"    Oracle Linear  (a S^+ + b I):    {np.mean(mc_lin_risk):.6f}  (gap = {np.mean(mc_lin_risk)-np.mean(mc_or_risk):+.6f})")
    print(f"    Oracle Ridge   (S + l I)^-1:     {np.mean(mc_ridge_risk):.6f}  (gap = {np.mean(mc_ridge_risk)-np.mean(mc_or_risk):+.6f})")

# ==============================================================================
# PART 2: Exact Elliptical Counterexample Check (Verbatim Statement!)
# ==============================================================================

def elliptical_counterexample_check():
    print("\n" + "=" * 78)
    print("PART 2: Verbatim-Model Elliptical Counterexample (Z_i = xi_i * g_i)")
    print("=" * 78)
    print("Model: Z_{i,n} = xi_i * g_i, g_i ~ N(0, I_p), xi_i^2 ~ Gamma(a, a) indep.")
    print("Check axioms: E[Z]=0, E[Z Z^T]=I_p, sup E|Z_ij|^r < inf for all r > 0.")
    print("Consider Sigma_n = sigma^2 * I_p with sigma^2 in [m, M] = [1, 2].")
    print("Under B_lin = {alpha S^+ + beta I}, at Sigma_n = sigma^2 I_p,")
    print("the deterministic benchmark b = (0, sigma^{-2}) achieves R_n = 0.")

    # Exact Bayes risk calculation for theta = sigma^{-2} in [1/M, 1/m] under Gamma(a, a)
    # Wait: even simpler! Let xi_i^2 ~ Exp(1) (a = 1), or Gamma(2, 2) (a = 2).
    # Better: finite 2-point Le Cam test! Sigma_0 = I_p vs Sigma_1 = (1 + delta/sqrt(n)) I_p!
    # Under Z_i = xi_i g_i with xi_i^2 ~ Gamma(alpha, alpha):
    # What is the EXACT sufficient statistic for sigma^2 from X_1,...,X_n?
    # X_i | xi_i ~ N(0, sigma^2 xi_i^2 I_p), so ||X_i||^2 = sigma^2 * xi_i^2 * ||g_i||^2
    # where xi_i^2 ~ Gamma(alpha, alpha) and ||g_i||^2 ~ Chi^2_p = 2 Gamma(p/2, 1)!
    # Notice: given ||X_1||^2, ..., ||X_n||^2, the directions X_i/||X_i|| are i.i.d. Unif(S^{p-1})
    # INDEPENDENT of sigma^2!
    # Even better: give the estimator an ORACLE that reveals ||g_1||^2, ..., ||g_n||^2!
    # Then the estimator sees W_i = ||X_i||^2 / ||g_i||^2 = sigma^2 * xi_i^2 ~ Gamma(alpha, alpha/sigma^2) i.i.d.!
    # Let's compute the EXACT KL divergence between Gamma(alpha, alpha/s0) and Gamma(alpha, alpha/s1) for n samples!
    alpha = 2.0  # E[xi^2] = 1, Var(xi^2) = 1/2, all moments finite!
    # KL(Gamma(a, b0) || Gamma(a, b1)) = a * (b1/b0 - 1 - log(b1/b0))
    # Here b = a / sigma^2, so b1/b0 = s0/s1.
    # For n i.i.d. samples: KL_n = n * alpha * (s0/s1 - 1 - log(s0/s1)).
    # Pick s0 = 1.0, s1 = 1.0 + d / sqrt(n).
    # Then KL_n -> alpha * d^2 / 2!
    # Meanwhile ||Sigma_0^{-1} - Sigma_1^{-1}||_F^2 = p_n * (1 - 1/s1)^2 -> c * d^2!
    # By Le Cam's two-point lemma (Pinsker):
    #   max_{j=0,1} E_j[||T - Sigma_j^{-1}||_F^2] >= (1/4) ||Sigma_0^{-1} - Sigma_1^{-1}||_F^2 * (1 - sqrt(KL_n / 2))
    # Wait: even cleaner with Bretagnolle-Huber: 1 - TV >= (1/2) exp(-KL_n)!
    # So max_{j=0,1} R_n(T; Sigma_j) >= (1/8) * ||Sigma_0^{-1} - Sigma_1^{-1}||_F^2 * exp(-KL_n)
    # -> (c / 8) * d^2 * exp(-alpha * d^2 / 2)!
    # Maximized at d^2 = 2 / alpha -> (c / (4 * alpha * e))!!
    c = 2.0
    d_opt = np.sqrt(2.0 / alpha)
    lb_asymp = c / (4.0 * alpha * np.e)
    print(f"Exact Le Cam + Bretagnolle-Huber lower bound (alpha={alpha}, c={c}):")
    print(f"  Optimal d = sqrt(2/alpha) = {d_opt:.6f}")
    print(f"  KL_n(P0 || P1) <= n * alpha * (s0/s1 - 1 - log(s0/s1)) -> 1.0")
    print(f"  Asymptotic lower bound on max_{{j=0,1}} R_n(T; Sigma_j): c/(4*alpha*e) = {lb_asymp:.6f} > 0!")

    # Verify finite-n exact KL and Monte Carlo with actual oracle estimator on W_i!
    for n in [50, 200, 1000]:
        p = int(c * n)
        s0 = 1.0
        s1 = 1.0 + d_opt / np.sqrt(n)
        kl_n = n * alpha * (s0/s1 - 1.0 - np.log(s0/s1))
        sep2 = p * (1.0/s0 - 1.0/s1)**2
        lb_bh = 0.125 * sep2 * np.exp(-kl_n)
        # Also exact empirical risk of the best unbiased/MLE scale estimator (p_n / tr(S_n)) * I_p!
        # E[(1/bar{W} - 1)^2] for bar{W} = mean of n Gamma(alpha, alpha) ~ Gamma(n*alpha, n*alpha):
        # E[1/bar{W}] = n*a / (n*a - 1), E[1/bar{W}^2] = (n*a)^2 / ((n*a - 1)(n*a - 2))
        na = n * alpha
        mse_inv_mean = (na**2)/((na-1)*(na-2)) - 2.0*na/(na-1) + 1.0
        # Exact optimal Bayes/equivariant estimator for sigma^{-2} under squared loss is ((na - 2)/na) / bar{W}
        # Its MSE is 1 / (na - 1) -> 1/(n*alpha), so unnormalized Frobenius risk = p / (n*alpha - 1) -> c / alpha!
        risk_opt_equiv = p / (na - 1.0)
        print(f"  n={n:4d}, p={p:4d}: KL_n={kl_n:.4f}, sep^2={sep2:.4f}, BH_LB={lb_bh:.5f}, opt_equiv_risk={risk_opt_equiv:.5f} (lim={c/alpha:.4f})")

    # ALSO verify with bounded Rademacher-like xi_i^2 in {0.5, 1.5} (sub-Gaussian Z_{i,n}!)
    # KL between Bernoulli/2-point scales is tricky because supports don't overlap if ||g_i||^2 were known,
    # wait: ||g_i||^2 is continuous Chi^2_p, so supports DO overlap; for Gamma(alpha, alpha) the exact
    # data-processing bound holds cleanly without even needing to compute the Gamma*Chi^2 density!
    # Wait: what about BOUNDED xi_i^2 ~ Uniform[0.5, 1.5] or Beta shifted? Even simpler:
    # Let xi_i^2 have smooth compactly supported density on [0.5, 1.5], OR just Gamma(alpha, alpha)!
    # Gamma(alpha, alpha) ALREADY satisfies sup_{n,i,j} E|Z_{i,j}|^r < inf for ALL r < inf (including 4+delta)!
    # Let's double check E|Z_{ij}|^6 for xi^2 ~ Gamma(2, 2), g ~ N(0,1):
    # E|Z|^6 = E[xi^6] * E[|g|^6] = E[(xi^2)^3] * 15 = (2*3*4 / 2^3) * 15 = 3 * 15 = 45 < inf!
    print("  Check moments for xi^2 ~ Gamma(2,2), g ~ N(0,1): E|Z_ij|^6 = 3 * 15 = 45 < inf (all moments finite!).")

# ==============================================================================
# PART 3: i.i.d. Gaussian Model -- Chebyshev Moment-Matching & Minimax Rate of tr(Sigma^-1)/p
# ==============================================================================

def chebyshev_inv_dual(m, M, K):
    """
    Construct the EXACT dual probability measures (mu1, mu2) on [m, M]
    that match all moments 0, 1, ..., K and maximize |int (1/t) d(mu2 - mu1)| = 2 * E_K(1/t; [m, M]).
    Uses Remez / LP on a dense Chebyshev grid on [m, M].
    """
    # Map [-1, 1] -> [m, M]: t = (M+m)/2 + (M-m)/2 * u
    a = (M + m) / (M - m)
    rho = (np.sqrt(M) + np.sqrt(m)) / (np.sqrt(M) - np.sqrt(m))
    E_K_exact = (M - m) / (2.0 * m * M) * (rho ** (-K))

    # Exact Chebyshev-Markov extremal nodes for 1/(a + u) on [-1, 1] (Bernstein's formula!):
    # The error 1/(a+u) - P_K(u) equioscillates at K+2 points u_0, ..., u_{K+1} in [-1, 1],
    # where cos(K*theta + phi(theta)) = +-1 with cos(theta)=u and
    # e^{i phi(theta)} = (a e^{i theta} + 1) / (a + e^{i theta})? Let's verify via LP!
    # Actually LP on 600 Chebyshev nodes is exact to ~1e-10 and runs in 0.02s!
    N_grid = 400
    j = np.arange(N_grid)
    u = np.cos(np.pi * j / (N_grid - 1))
    t = 0.5 * (M + m) + 0.5 * (M - m) * u
    # Solve: max sum_i x_i / t_i  s.t.  sum_i x_i T_k(u_i) = 0 (k=0..K), sum_i |x_i| <= 2
    # Write x_i = p_i - q_i, p_i, q_i >= 0, sum p_i = 1, sum q_i = 1,
    # sum (p_i - q_i) T_k(u_i) = 0 for k=1..K.
    T_mat = np.cos(np.outer(np.arange(K + 1), np.pi * j / (N_grid - 1)))  # (K+1, N_grid)
    c_obj = np.concatenate([-1.0 / t, 1.0 / t])  # minimize -int (1/t) d(mu2 - mu1)
    A_eq = np.vstack([
        np.hstack([np.ones((1, N_grid)), np.zeros((1, N_grid))]),
        np.hstack([np.zeros((1, N_grid)), np.ones((1, N_grid))]),
        np.hstack([T_mat[1:], -T_mat[1:]])
    ])
    b_eq = np.concatenate([[1.0, 1.0], np.zeros(K)])
    res = optimize.linprog(c_obj, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method='highs')
    if not res.success:
        return None
    w2 = res.x[:N_grid]
    w1 = res.x[N_grid:]
    idx2 = w2 > 1e-10
    idx1 = w1 > 1e-10
    t2, p2 = t[idx2], w2[idx2]
    t1, p1 = t[idx1], w1[idx1]
    theta1 = np.sum(p1 / t1)
    theta2 = np.sum(p2 / t2)
    return {
        'K': K, 'E_K_exact': E_K_exact, 'E_K_lp': 0.5 * (theta2 - theta1),
        'theta1': theta1, 'theta2': theta2, 'C0': 0.5 * (theta1 + theta2),
        't1': t1, 'p1': p1, 't2': t2, 'p2': p2, 'rho': rho
    }

def mp_density_and_l2_distance(c, t1, p1, t2, p2, eta=1e-3, n_pts=800):
    """
    Compare the Marchenko-Pastur spectral densities f_{c, H1} and f_{c, H2}
    and companion Stieltjes transforms v1(x+i*eta), v2(x+i*eta) on the support.
    """
    m_min = min(np.min(t1), np.min(t2))
    M_max = max(np.max(t1), np.max(t2))
    lo = max(1e-4, m_min * (np.sqrt(c) - 1.0)**2 * 0.5)
    hi = M_max * (np.sqrt(c) + 1.0)**2 * 1.15
    xs = np.linspace(lo, hi, n_pts)
    dx = xs[1] - xs[0]
    zs = xs + 1j * eta
    v1 = solve_mp_v(zs, c, t1, p1)
    v2 = solve_mp_v(zs, c, t2, p2)
    f1 = np.maximum(0.0, np.imag(v1) / np.pi)
    f2 = np.maximum(0.0, np.imag(v2) / np.pi)
    # Normalize slight discretization error
    f1 /= np.sum(f1) * dx
    f2 /= np.sum(f2) * dx
    # L1 distance (TV between limiting ESDs), L2 distance, and Hellinger^2
    tv_esd = 0.5 * np.sum(np.abs(f1 - f2)) * dx
    # Also check Stieltjes distance on negative real axis z = 0 (v0!)
    v0_1 = solve_mp_v(0.0, c, t1, p1)
    v0_2 = solve_mp_v(0.0, c, t2, p2)
    # Check max difference in Re(v) and Im(v)
    max_dv = np.max(np.abs(v1 - v2))
    # Note: for n eigenvalues of Wishart-like matrix, the statistical fluctuation
    # of a smooth linear spectral statistic is O(1/n) (variance O(1/n^2) for normalized LSS).
    # Roughly, distinguishability from n samples happens when max_dv ~ 1/n (or TV_esd ~ 1/n).
    return tv_esd, max_dv, abs(v0_1 - v0_2), v0_1, v0_2

def compute_asymptotic_gaps(c, atoms, weights, eta=2e-3, n_pts=1000):
    """
    Compute exact asymptotic normalized Frobenius risks for:
      - RE oracle (phi_or, d0_or)
      - Linear shrinkage B_lin = {alpha S^+ + beta I}
      - Ridge B_ridge = {(S + lambda I)^{-1}}
    """
    atoms = np.asarray(atoms, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    theta_m1 = np.sum(weights / atoms)
    theta_m2 = np.sum(weights / (atoms**2))
    v0 = solve_mp_v(0.0, c, atoms, weights)
    dv_dz_inv = 1.0 / (v0**2) - c * np.sum(weights * (atoms**2) / ((1.0 + atoms * v0)**2))
    v1 = 1.0 / dv_dz_inv

    # Linear shrinkage exact asymptotic risk (closed form!)
    A2 = v1 / c
    A1 = v0 / c
    B1 = v1 * (1.0 - 1.0/c) - (v0**2) / c
    M_mat = np.array([[A2, A1], [A1, 1.0]])
    ab = np.linalg.solve(M_mat, np.array([B1, theta_m1]))
    R_lin = theta_m2 - ab @ np.array([B1, theta_m1])

    # Grid integration for RE oracle & Ridge
    lo = max(1e-4, np.min(atoms) * (np.sqrt(c) - 1.0)**2 * 0.6)
    hi = np.max(atoms) * (np.sqrt(c) + 1.0)**2 * 1.15
    xs = np.linspace(lo, hi, n_pts)
    dx = xs[1] - xs[0]
    zs = xs + 1j * eta
    v = solve_mp_v(zs, c, atoms, weights)
    f_under = np.maximum(0.0, np.imag(v) / np.pi)
    mask = f_under > 1e-6
    f_under = np.where(mask, f_under, 0.0)
    f_under /= np.sum(f_under) * dx

    phi_or = np.where(mask, (c - 1.0) / xs - 2.0 * np.real(v), 0.0)
    d0_or = (c / (c - 1.0)) * theta_m1 - v0

    # Oracle RE risk = theta_{-2} - (1/c) int phi_or(x)^2 f_under(x) dx - (1 - 1/c) d0_or^2
    R_or = theta_m2 - (1.0 / c) * np.sum((phi_or**2) * f_under) * dx - (1.0 - 1.0/c) * (d0_or**2)

    # Verify R_lin via grid integration (sanity check!)
    R_lin_grid = R_or + (1.0 / c) * np.sum(((ab[0]/xs + ab[1] - phi_or)**2) * f_under) * dx + (1.0 - 1.0/c) * ((ab[1] - d0_or)**2)

    # Optimal ridge risk (via closed-form resolvent!)
    def ridge_risk_exact(lmb):
        # (1/p) tr((S+lI)^{-1} Sigma^{-1}) = (1/l) * (theta_{-1} - v(-l)*(1 - 1/c + l*v(-l)/c))
        vl = solve_mp_v(-lmb, c, atoms, weights)
        # v'(-l):
        dvl = 1.0 / (1.0 / (vl**2) - c * np.sum(weights * (atoms**2) / ((1.0 + atoms * vl)**2)))
        # (1/p) tr((S+lI)^{-2}) = (1 - 1/c)/l^2 + (1/c) * d/dl [-v(-l)]?
        # Wait: m(z) = (1/c) v(z) - (1-1/c)/z, so m'(-l) = (1/p) tr((S+lI)^{-2}) = (1/c) v'(-l) + (1-1/c)/l^2!
        tr_R2 = (1.0 / c) * dvl + (1.0 - 1.0 / c) / (lmb**2)
        tr_R_SigInv = (1.0 / lmb) * (theta_m1 - vl * (1.0 - 1.0/c)) - (vl**2) / c
        return theta_m2 + tr_R2 - 2.0 * tr_R_SigInv

    res = optimize.minimize_scalar(ridge_risk_exact, bounds=(1e-4, 50.0), method='bounded')
    R_ridge = res.fun
    return {
        'R_or': R_or, 'R_lin': R_lin, 'R_lin_grid': R_lin_grid, 'R_ridge': R_ridge,
        'gap_lin': R_lin - R_or, 'gap_ridge': R_ridge - R_or,
        'd0_or': d0_or, 'v0': v0, 'theta_m1': theta_m1, 'lam_opt': res.x, 'ab': ab
    }

def gaussian_illposedness_check():
    print("\n" + "=" * 78)
    print("PART 3: i.i.d. Gaussian Model -- Moment Matching & MP Deconvolution Rate")
    print("=" * 78)
    c = 2.0
    for (m, M) in [(0.2, 2.0), (0.05, 2.0), (0.01, 2.0)]:
        rho = (np.sqrt(M) + np.sqrt(m)) / (np.sqrt(M) - np.sqrt(m))
        print(f"\nSpectral box [m, M] = [{m}, {M}], c = {c}, Bernstein rho = {rho:.5f} (log rho = {np.log(rho):.5f}):")
        print(f"{'K':>3s} | {'E_K(exact)':>11s} | {'|v0_1-v0_2|':>11s} | {'max|v1-v2|':>11s} | {'TV_esd':>11s} | {'gamma_est':>9s}")
        prev_dv = None
        prev_E = None
        for K in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
            d = chebyshev_inv_dual(m, M, K)
            if d is None:
                continue
            tv, max_dv, dv0, v01, v02 = mp_density_and_l2_distance(c, d['t1'], d['p1'], d['t2'], d['p2'], eta=5e-3, n_pts=400)
            ratio_str = ""
            if prev_dv is not None and max_dv > 0 and prev_dv > 0 and d['E_K_exact'] > 0:
                gamma_est = np.log(prev_E / d['E_K_exact']) / np.log(prev_dv / max_dv)
                ratio_str = f"g={gamma_est:.3f}"
            print(f"{K:3d} | {d['E_K_exact']:11.3e} | {dv0:11.3e} | {max_dv:11.3e} | {tv:11.3e} | {ratio_str:>9s}")
            prev_dv = max_dv
            prev_E = d['E_K_exact']

def ridge_and_lin_gap_scan():
    print("\n" + "=" * 78)
    print("PART 4: Suboptimality Gaps of B_lin and B_ridge vs RE Oracle (c = 2.0)")
    print("=" * 78)
    c = 2.0
    tests = [
        ("Isotropic delta_1", [1.0], [1.0]),
        ("Isotropic delta_0.5", [0.5], [1.0]),
        ("2-point [0.5, 2.0] eq", [0.5, 2.0], [0.5, 0.5]),
        ("2-point [0.2, 2.0] 10/90", [0.2, 2.0], [0.1, 0.9]),
        ("2-point [0.9, 1.1] eq", [0.9, 1.1], [0.5, 0.5]),
        ("2-point [0.99, 1.01] eq", [0.99, 1.01], [0.5, 0.5]),
        ("Uniform on [0.5, 2.0]", np.linspace(0.5, 2.0, 20), np.full(20, 1/20)),
        ("Log-spaced [0.1, 2.0]", np.geomspace(0.1, 2.0, 20), np.full(20, 1/20)),
    ]
    print(f"{'Spectrum':26s} | {'R_or':>8s} | {'gap_lin':>9s} | {'gap_ridge':>9s} | {'lam_opt':>7s} | {'d0_or':>7s}")
    for name, atoms, weights in tests:
        res = compute_asymptotic_gaps(c, atoms, weights)
        print(f"{name:26s} | {res['R_or']:8.5f} | {res['gap_lin']:9.2e} | {res['gap_ridge']:9.2e} | {res['lam_opt']:7.3f} | {res['d0_or']:7.3f}")

    # Test if ANY distribution on [0.2, 2.0] can make gap_ridge very small!
    print("\nSearching over 5-atom distributions on [0.2, 2.0] to minimize gap_ridge:")
    grid = np.linspace(0.2, 2.0, 5)
    def obj(logits):
        w = np.exp(logits - np.max(logits))
        w /= np.sum(w)
        r = compute_asymptotic_gaps(c, grid, w, eta=3e-3, n_pts=400)
        return r['gap_ridge']
    best = optimize.minimize(obj, np.zeros(5), method='Nelder-Mead', options={'maxiter': 80})
    w_best = np.exp(best.x - np.max(best.x)); w_best /= np.sum(w_best)
    r_best = compute_asymptotic_gaps(c, grid, w_best)
    print(f"  Min gap_ridge found on 5-atom [0.2, 2.0]: {r_best['gap_ridge']:.6f} at w={np.round(w_best, 3)}")

def exact_counterexample_and_c10_check():
    print("\n" + "=" * 78)
    print("PART 5: Exact Finite-n Counterexample (Step A-F) & High-c Gaussian Check")
    print("=" * 78)
    # 5A. Verify exact Bayes risk & Cauchy-Schwarz Hellinger lower bound for
    # Z_{i,n} = xi_i * g_{i,n}, g_{i,n} ~ Unif({+-1}^p), xi_i^2 ~ Gamma(alpha, alpha)
    # against B_lin = {alpha_n S_n^+ + beta_n I_p} on [m, M] = [1, 2], c = 2.
    c = 2.0
    m = 1.0
    for alpha in [1, 4]:
        d = 2.0 / np.sqrt(alpha)
        print(f"\n[Witness: xi_i^2 ~ Gamma({alpha},{alpha}), g_i ~ Unif({{+-1}}^p), c={c}, m={m}, d={d:.4f}]")
        print(f"  Asymptotic lower bound c / (alpha * e * m^2) = {c / (alpha * np.e * m**2):.6f}")
        for n in [25, 100, 400, 1600]:
            p = int(c * n)
            s0 = m
            s1 = m * (1.0 + d / np.sqrt(n))
            delta2 = p * (1.0/s0 - 1.0/s1)**2
            # Exact Hellinger-squared lower bound (Step E):
            hell_sq = ((2.0 * np.sqrt(s0 * s1)) / (s0 + s1))**(2 * alpha * n)
            lb_exact = 0.25 * delta2 * hell_sq
            # Non-asymptotic elementary bound (Step F):
            lb_elem = (p / n) * (1.0 / (alpha * np.e * m**2 * (1.0 + d / np.sqrt(n))**2))
            # Monte Carlo exact Bayes-optimal 2-point risk (using sufficient statistic T = sum_i W_i ~ Gamma(n*alpha, alpha/s_j))!
            # Under H_j, T ~ Gamma(n*alpha, alpha/s_j); log(p1(T)/p0(T)) = n*alpha*log(s0/s1) + alpha*(1/s0 - 1/s1)*T.
            # Exact average risk of Bayes estimator = (delta2 / 2) * E_{mix}[ p0*p1 / (p0+p1)^2 ] * 2?
            # Wait: 0.5*(R0 + R1) = 0.5 * delta2 * E_{H0}[ p1/(p0+p1) ]?
            # Check: 0.5 * int (p0*p1/(p0+p1)) dx = 0.5 * E_{H0}[ p1(T) / (p0(T) + p1(T)) ] * delta2!
            M_mc = 50000
            T0 = rng.gamma(shape=n * alpha, scale=s0 / alpha, size=M_mc)
            log_lr = n * alpha * np.log(s0 / s1) + alpha * (1.0/s0 - 1.0/s1) * T0
            # p1/(p0+p1) = 1 / (1 + exp(-log_lr))
            prob1 = 1.0 / (1.0 + np.exp(-np.clip(log_lr, -50, 50)))
            bayes_avg_risk = 0.5 * delta2 * np.mean(prob1)
            print(f"  n={n:4d}, p={p:4d}: exact_Bayes_avg={bayes_avg_risk:.6f} >= exact_CS_LB={lb_exact:.6f} >= elem_LB={lb_elem:.6f}")

    # 5B. High-c i.i.d. Gaussian MP deconvolution exponent gamma(c, m, M)
    print("\n[i.i.d. Gaussian Model: MP deconvolution exponent gamma at c = 10.0, [m,M] = [0.2, 2.0]]")
    c_hi = 10.0
    m_hi, M_hi = 0.2, 2.0
    rho0 = (np.sqrt(M_hi) + np.sqrt(m_hi)) / (np.sqrt(M_hi) - np.sqrt(m_hi))
    print(f"  Bernstein rho(0) = {rho0:.5f} (log rho(0) = {np.log(rho0):.5f})")
    print(f"  {'K':>3s} | {'E_K(exact)':>11s} | {'|v0_1-v0_2|':>11s} | {'max|v1-v2|':>11s} | {'gamma_v0':>8s} | {'gamma_max':>9s}")
    prev = None
    for K in [1, 2, 3, 4, 5, 6, 8]:
        d_ch = chebyshev_inv_dual(m_hi, M_hi, K)
        tv, max_dv, dv0, v01, v02 = mp_density_and_l2_distance(c_hi, d_ch['t1'], d_ch['p1'], d_ch['t2'], d_ch['p2'], eta=1e-2, n_pts=400)
        g0_s = gmax_s = ""
        if prev is not None and dv0 > 0 and max_dv > 0:
            g0 = np.log(prev[0] / d_ch['E_K_exact']) / np.log(prev[1] / dv0)
            gmax = np.log(prev[0] / d_ch['E_K_exact']) / np.log(prev[2] / max_dv)
            g0_s = f"{g0:.3f}"
            gmax_s = f"{gmax:.3f}"
        print(f"  {K:3d} | {d_ch['E_K_exact']:11.3e} | {dv0:11.3e} | {max_dv:11.3e} | {g0_s:>8s} | {gmax_s:>9s}")
        prev = (d_ch['E_K_exact'], dv0, max_dv)

if __name__ == "__main__":
    mp_moments_and_oracle_check()
    elliptical_counterexample_check()
    gaussian_illposedness_check()
    ridge_and_lin_gap_scan()
    exact_counterexample_and_c10_check()
    print(f"\nTotal runtime: {time.time() - t0:.2f}s")
