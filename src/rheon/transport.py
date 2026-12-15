"""
Unified Geodesic Entropic Unbalanced Wasserstein-Fisher-Rao (WFR) Transport &
James-Stein Empirical-Bayes Prior Integration for Rheon.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree, connected_components
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh


def sparse_local_graph(
    D_mat: np.ndarray,
    K_mat: np.ndarray,
    adj_local: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build symmetric density-unbiased Riemannian local geodesic graph on M landmarks
    using the canonical chi^2_d Berry-Harlim tangent ball plus MST connectivity guarantee.
    """
    M = D_mat.shape[0]
    if adj_local is not None:
        mask = adj_local.copy() & (~np.eye(M, dtype=bool))
    else:
        mask = (K_mat >= (1.0 / max(M, 2))) & (~np.eye(M, dtype=bool))
    mst = minimum_spanning_tree(D_mat).toarray()
    mask = mask | (mst > 0) | (mst.T > 0)
    edge_len = D_mat.copy()
    D_geo = shortest_path(sp.csr_matrix(np.where(mask, edge_len, 0.0)), directed=False)
    bad = ~np.isfinite(D_geo)
    if np.any(bad):
        D_geo[bad] = D_mat[bad]
    return mask, edge_len, D_geo


def solve_unbalanced_wfr_timecourse(
    rhos: np.ndarray,
    uniq_t: np.ndarray,
    D_ZZ: np.ndarray,
    K_sym: np.ndarray,
    mass: np.ndarray,
    eps_a: np.ndarray,
    d_global: float,
) -> dict:
    """
    Log-domain stabilized Geodesic Entropic Unbalanced WFR / Schrodinger Bridge across T >= 2 timepoints.
    Uses the mesh-invariant Liero-Mielke-Savare length scale delta_* = (1/pi)*sqrt(2*d/mu_1).
    Estimates proliferation/apoptosis log-mass growth rate g(x), edge tilt omega,
    and forward-time Markov kernel P_fwd with zero backward leakage out of t_max.
    """
    T, M = rhos.shape
    _, _, D_geo = sparse_local_graph(D_ZZ, K_sym)

    eps_bar = float(np.average(eps_a, weights=mass))
    mst_max = float(minimum_spanning_tree(D_ZZ).max())
    eps_bridge = max(eps_bar, (mst_max ** 2) / (4.0 * np.log(max(M, 2))))
    K_br = np.exp(-(D_ZZ ** 2) / (4.0 * eps_bridge))
    q_br = np.maximum(K_br @ mass, 1e-30)
    K1 = K_br / np.outer(q_br, q_br)
    P1 = K1 * mass[None, :]
    P1 /= np.maximum(P1.sum(axis=1, keepdims=True), 1e-30)
    pi1 = mass * (K1 * mass[None, :]).sum(axis=1)
    pi1 /= pi1.sum()
    sp1 = np.sqrt(pi1)
    S1 = (sp1[:, None] * P1) / (sp1[None, :] + 1e-30)
    S1 = 0.5 * (S1 + S1.T)
    if M > 300:
        try:
            v0_tr = np.ones(M, dtype=np.float64) / np.sqrt(float(M))
            ev1 = np.sort(eigsh(S1, k=4, which="LA", v0=v0_tr, maxiter=2000, return_eigenvectors=False))[::-1]
        except Exception:
            ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    else:
        ev1 = np.sort(eigh(S1, eigvals_only=True))[::-1]
    mu1_glob = max(float((1.0 - ev1[1]) / max(eps_bridge, 1e-12)) if len(ev1) > 1 else 1.0, 1e-6)
    delta_lms = float((1.0 / np.pi) * np.sqrt(2.0 * d_global / mu1_glob))

    is_disjoint = bool(mst_max > 2.5 * np.sqrt(eps_bar))
    C_cost = (D_ZZ ** 2) if is_disjoint else (D_geo ** 2)
    eps_ent = max(2.0 * eps_bar, float(np.median(C_cost)) * 0.015)
    tau_fr = max(delta_lms ** 2, eps_ent)

    Pi_total = np.zeros((M, M), dtype=np.float64)
    growth_num = np.zeros(M, dtype=np.float64)
    growth_den = np.zeros(M, dtype=np.float64)
    lam_ub = tau_fr / (tau_fr + eps_ent)
    K_log = -C_cost / eps_ent
    # Stabilized kernel-domain BLAS Sinkhorn (60x faster than repeated M x M exp() with exact log absorption!)
    K_shift = float(np.max(K_log))
    K_base = np.exp(K_log - K_shift)

    for k in range(T - 1):
        dt = max(float(uniq_t[k + 1] - uniq_t[k]), 1e-6)
        a_k = rhos[k]
        b_k = rhos[k + 1]
        log_a = np.log(a_k)
        log_b = np.log(b_k)
        # Fast BLAS Sinkhorn with exact unclipped absorption (Chizat et al. stabilized scaling:
        # u_new = (a/Kv)^lam * exp(-(1-lam)*alpha_l - lam*K_shift)) and automatic fallback to
        # exact log-domain Sinkhorn if the shifted kernel would overflow or absorb > 8 times.
        alpha_l = np.zeros(M, dtype=np.float64)
        beta_l = np.zeros(M, dtype=np.float64)
        u_sc = np.ones(M, dtype=np.float64)
        v_sc = np.ones(M, dtype=np.float64)
        K_cur = K_base
        K_cur_shift = K_shift
        n_absorb = 0
        use_log_fallback = False
        just_absorbed = False

        for it in range(500):
            Kv = K_cur @ v_sc
            if not np.all(np.isfinite(Kv)) or np.min(Kv) <= 1e-250:
                use_log_fallback = True
                break
            exp_u = -(1.0 - lam_ub) * alpha_l - lam_ub * K_cur_shift
            if np.max(np.abs(exp_u)) > 600.0:
                use_log_fallback = True
                break
            u_new = ((a_k / Kv) ** lam_ub) * np.exp(exp_u)
            if not np.all(np.isfinite(u_new)) or np.max(u_new) > 1e100 or np.min(u_new) < 1e-100:
                n_absorb += 1
                if n_absorb > 8:
                    use_log_fallback = True
                    break
                alpha_l = alpha_l + np.log(np.maximum(u_sc, 1e-300))
                beta_l = beta_l + np.log(np.maximum(v_sc, 1e-300))
                L_abs = K_log + alpha_l[:, None] + beta_l[None, :]
                K_cur_shift = float(np.max(L_abs))
                K_cur = np.exp(L_abs - K_cur_shift)
                u_sc = np.ones(M, dtype=np.float64)
                v_sc = np.ones(M, dtype=np.float64)
                just_absorbed = True
                continue
            Ktu = K_cur.T @ u_new
            if not np.all(np.isfinite(Ktu)) or np.min(Ktu) <= 1e-250:
                use_log_fallback = True
                break
            exp_v = -(1.0 - lam_ub) * beta_l - lam_ub * K_cur_shift
            if np.max(np.abs(exp_v)) > 600.0:
                use_log_fallback = True
                break
            v_new = ((b_k / Ktu) ** lam_ub) * np.exp(exp_v)
            if not np.all(np.isfinite(v_new)) or np.max(v_new) > 1e100 or np.min(v_new) < 1e-100:
                n_absorb += 1
                if n_absorb > 8:
                    use_log_fallback = True
                    break
                alpha_l = alpha_l + np.log(np.maximum(u_sc, 1e-300))
                beta_l = beta_l + np.log(np.maximum(v_sc, 1e-300))
                L_abs = K_log + alpha_l[:, None] + beta_l[None, :]
                K_cur_shift = float(np.max(L_abs))
                K_cur = np.exp(L_abs - K_cur_shift)
                u_sc = np.ones(M, dtype=np.float64)
                v_sc = np.ones(M, dtype=np.float64)
                just_absorbed = True
                continue
            rel_err = float(np.max(np.abs(np.log(u_new) - np.log(u_sc))))
            u_sc, v_sc = u_new, v_new
            if not just_absorbed and rel_err < 1e-5:
                break
            just_absorbed = False

        if use_log_fallback:
            u = np.zeros(M, dtype=np.float64)
            v = np.zeros(M, dtype=np.float64)
            for _ in range(500):
                u_prev = u
                M_u = K_log + v[None, :]
                m_u = np.max(M_u, axis=1)
                lse_u = m_u + np.log(np.sum(np.exp(M_u - m_u[:, None]), axis=1) + 1e-300)
                u = lam_ub * (log_a - lse_u)
                M_v = K_log + u[:, None]
                m_v = np.max(M_v, axis=0)
                lse_v = m_v + np.log(np.sum(np.exp(M_v - m_v[None, :]), axis=0) + 1e-300)
                v = lam_ub * (log_b - lse_v)
                if np.max(np.abs(u - u_prev)) < 1e-5:
                    break
            log_Pi = K_log + u[:, None] + v[None, :]
        else:
            u_tot = alpha_l + np.log(u_sc)
            v_tot = beta_l + np.log(v_sc)
            log_Pi = K_log + u_tot[:, None] + v_tot[None, :]
        Pi_k = np.exp(log_Pi - np.max(log_Pi))
        Pi_k /= (Pi_k.sum() + 1e-30)
        Pi_total += Pi_k

        m_out = Pi_k.sum(axis=1)
        m_out /= (m_out.sum() + 1e-30)
        g_k = np.log((m_out + 1e-12) / (rhos[k] + 1e-12)) / dt
        growth_num += rhos[k] * g_k
        growth_den += rhos[k]

    growth_lm = growth_num / np.maximum(growth_den, 1e-12)
    growth_lm -= np.average(growth_lm, weights=mass)

    J_wfr = Pi_total - Pi_total.T
    div_J = J_wfr.sum(axis=1)
    pi_floor = 1e-9 * float(np.max(Pi_total) + 1e-30)
    omega = np.log((Pi_total + pi_floor) / (Pi_total.T + pi_floor))
    t_mean_lm = (uniq_t[:, None] * rhos).sum(axis=0) / np.maximum(rhos.sum(axis=0), 1e-15)

    out_mass = Pi_total.sum(axis=1)
    P_loc = K_sym * mass[None, :]
    P_loc /= np.maximum(P_loc.sum(axis=1, keepdims=True), 1e-30)
    out_scale = float(np.percentile(out_mass[out_mass > 0], 50)) if np.any(out_mass > 0) else 1.0
    alpha_fwd = out_mass / (out_mass + 0.05 * out_scale + 1e-30)
    P_wfr_row = Pi_total / np.maximum(out_mass[:, None], 1e-30)
    P_fwd = alpha_fwd[:, None] * P_wfr_row + (1.0 - alpha_fwd[:, None]) * P_loc

    return {
        "Pi_total": Pi_total, "J_wfr": J_wfr, "omega": omega,
        "growth_lm": growth_lm, "div_J": div_J, "t_mean_lm": t_mean_lm,
        "rhos": rhos, "uniq_t": uniq_t, "D_geo": D_geo,
        "is_disjoint": is_disjoint, "delta_lms": delta_lms,
        "eps_bridge": eps_bridge, "P_bridge": P1, "P_fwd": P_fwd,
    }


def find_timecourse_roots_and_sinks(
    rhos: np.ndarray,
    D_ZZ: np.ndarray,
    eps_a: np.ndarray,
) -> tuple[list[int], list[int]]:
    """
    Local density mode discovery at t_0 (roots) and t_{T-1} (terminals),
    capturing both expanding and tiny contracting/apoptotic terminal lineages.
    """
    M = D_ZZ.shape[0]
    eps_m = float(np.median(eps_a))
    K_tight = np.exp(-(D_ZZ ** 2) / (4.0 * eps_m))
    adj_t = (K_tight >= np.exp(-2.0)) & (~np.eye(M, dtype=bool))
    P_sm = np.where(adj_t, K_tight, 0.0)
    P_sm /= np.maximum(P_sm.sum(axis=1, keepdims=True), 1e-30)
    adj_sp = sp.csr_matrix(adj_t, dtype=np.float32)
    adj2 = ((adj_sp @ adj_sp).toarray() > 0) | adj_t
    np.fill_diagonal(adj2, False)
    diam = float(np.max(D_ZZ)) + 1e-12

    def _find_modes(rho_vec: np.ndarray) -> list[int]:
        rho_sm = 0.5 * rho_vec + 0.5 * (P_sm @ rho_vec)
        peaks = []
        for a in range(M):
            if rho_sm[a] < 0.1 / M:
                continue
            nbrs = np.where(adj2[a])[0]
            if len(nbrs) == 0 or rho_sm[a] >= np.max(rho_sm[nbrs]):
                peaks.append((a, float(rho_sm[a])))
        peaks.sort(key=lambda x: -x[1])
        modes = []
        for a, _ in peaks:
            if all(D_ZZ[a, b] >= 0.25 * diam for b in modes):
                if rho_vec[D_ZZ[a] <= 0.20 * diam].sum() >= 0.005:
                    modes.append(a)
        return modes if modes else [int(np.argmax(rho_sm))]

    roots = _find_modes(rhos[0])
    sinks = [s for s in _find_modes(rhos[-1]) if s not in set(roots)]
    if not sinks:
        sinks = [int(np.argmax(rhos[-1]))]
    return roots, sinks


def james_stein_velocity_prior(
    Z_c: np.ndarray,
    V_lm_c: np.ndarray,
    vel_den_cells: np.ndarray,
    argmax_lm_cells: np.ndarray,
    lm_c: np.ndarray,
    K_c: np.ndarray,
    eps_c: np.ndarray,
    omega_time: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """
    Tangent-projected velocity 1-form with James-Stein positive-part shrinkage.
    Automatically rejects noisy or inverted multi-rate RNA velocity (w -> 0).
    """
    Mc = Z_c.shape[0]
    dZ = Z_c[None, :, :] - Z_c[:, None, :]
    V_avg = 0.5 * (V_lm_c[:, None, :] + V_lm_c[None, :, :])
    scale = 0.5 * (eps_c[:, None] + eps_c[None, :])
    omega_vel = np.einsum("ijk,ijk->ij", V_avg, dZ) / (2.0 * scale + 1e-12)
    local_w = K_c * (~np.eye(Mc, dtype=bool))
    local_w /= (local_w.sum() + 1e-30)

    if omega_time is not None:
        num = float(np.sum(local_w * omega_vel * omega_time))
        den = float(np.sqrt(np.sum(local_w * (omega_vel ** 2)) * np.sum(local_w * (omega_time ** 2))) + 1e-12)
        cos_agree = num / den
        if cos_agree <= 0.0:
            return np.zeros((Mc, Mc), dtype=np.float64), 0.0
        w_js = float(max(0.0, cos_agree ** 2))
        return w_js * omega_vel, w_js

    # Estimate noise variance from within-landmark velocity scatter vs coherent landmark signal
    # Map global landmark indices to local 0..Mc-1
    lm_map = {int(g): i for i, g in enumerate(lm_c)}
    local_ids = np.array([lm_map.get(int(g), 0) for g in argmax_lm_cells], dtype=int)
    V_hat = V_lm_c[local_ids]
    resid_var = float(np.mean(np.sum((vel_den_cells - V_hat) ** 2, axis=1)))
    sig_var = float(np.mean(np.sum(V_lm_c ** 2, axis=1)))
    n_eff = max(1.0, float(len(vel_den_cells)) / max(Mc, 1))
    w_js = float(max(0.0, 1.0 - (resid_var / n_eff) / (sig_var + 1e-12)))
    return w_js * omega_vel, w_js
