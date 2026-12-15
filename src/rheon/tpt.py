"""
VAMP-2 Coherent Spectral Analysis, Saddle-Immune Tip & Hub Discovery,
Arm-Length-Invariant Gromov-Product Committed Cores, Exact M-Matrix TPT Committors,
Hodge-Integrated Reactive Arc-Length Pseudotime, and Manifold Velocity Field for Rheon.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.linalg import svd

from .geometry import gavish_donoho_omega


def vamp_polar_and_tips(
    P: np.ndarray,
    pi: np.ndarray,
    op_one: dict,
    D_geo: np.ndarray,
    K_c: np.ndarray,
    has_cycle: bool,
    cycle_core_mask: np.ndarray,
    adj_local: Optional[np.ndarray] = None,
) -> dict:
    """
    1. Bi-stochastic VAMP-2 / Froyland SVD to determine coherent slow rank r_star.
    2. Coherent-rank multi-scale Green's function tip isolation (L^+_{aa} over Gavish-Donoho coherent modes)
       with spherical-shell saddle rejection (beta_0 <= 2) + exact Green's commute-time center hub argmin(L^+_{aa}).
    """
    Mc = P.shape[0]
    mu_dist = np.maximum(pi, 1e-15)
    nu_dist = np.maximum(P.T @ mu_dist, 1e-15)
    T_op = (np.sqrt(mu_dist)[:, None] * P) / (np.sqrt(nu_dist)[None, :] + 1e-30)
    U_v, s_v, Vt_v = svd(T_op, full_matrices=False)
    V_v = Vt_v.T
    s_med = float(np.median(s_v))
    r_gd_vamp = int(np.sum(s_v > max(gavish_donoho_omega(1.0) * s_med, 0.5)))
    r_star = int(np.clip(r_gd_vamp, 2, min(14, Mc - 1)))



    mu = op_one["mu"]
    psi = op_one["psi"]
    P1 = op_one["P"]
    mu1 = max(float(mu[1]) if len(mu) > 1 else 1.0, 1e-12)

    # Coherent-rank balanced multi-scale Green's function diagonal L^+_{aa}:
    # Restricting to coherent slow modes k = 1..r_eff eliminates high-frequency mid-trunk ripples
    # while capturing every real lineage tip across 2-branch trees and 10-lineage atlases alike!
    # Coherent Gavish-Donoho rank r_star for clean noise-free boundary tip maxima
    r_eff = int(np.clip(r_star, 2, min(14, len(mu) - 1)))
    mu_pos = np.maximum(mu[1 : r_eff + 1], 1e-12)
    g_weights = 1.0 / (mu_pos + mu1)
    h_refl = P1 @ (P1 @ ((psi[:, 1 : r_eff + 1] ** 2) @ g_weights))

    # Full-spectrum Green's function commute-time diagonal L^+_{aa} for exact multipotent hub center
    k_full = min(len(mu), 32)
    mu_full = np.maximum(mu[1:k_full], 1e-12)
    g_full = P1 @ (P1 @ ((psi[:, 1:k_full] ** 2) @ (1.0 / (mu_full + mu1))))
    green_center = int(np.argmin(g_full))

    if adj_local is not None:
        adj = adj_local.copy() & (~np.eye(Mc, dtype=bool))
    else:
        adj = (K_c >= (1.0 / max(Mc, 2))) & (~np.eye(Mc, dtype=bool))
    for a in range(Mc):
        if adj[a].sum() < 2:
            nn = np.argsort(D_geo[a])[1 : min(4, Mc)]
            adj[a, nn] = True
            adj[nn, a] = True

    adj2 = ((adj.astype(int) @ adj.astype(int)) > 0) | adj
    np.fill_diagonal(adj2, False)

    cand_tips = []
    med_h = float(np.median(h_refl))
    for a in range(Mc):
        if has_cycle and cycle_core_mask[a]:
            continue
        nbrs = np.where(adj2[a])[0]
        if len(nbrs) == 0:
            continue
        if h_refl[a] >= np.max(h_refl[nbrs]) and h_refl[a] > med_h:
            # Spherical shell connectivity beta_0 <= 2 (rejects Y-saddles with beta_0 >= 3!)
            d_a = D_geo[a]
            d_pos = np.sort(d_a[d_a > 1e-12])
            if len(d_pos) >= 8:
                r_in = float(d_pos[min(4, len(d_pos) - 1)])
                r_out = float(min(d_pos[min(max(12, Mc // 10), len(d_pos) - 1)], r_in * 3.0))
                shell = np.where((d_a >= r_in) & (d_a <= r_out))[0]
                if len(shell) >= 3:
                    D_sh = D_geo[np.ix_(shell, shell)]
                    n_sh_comp, _ = connected_components(sp.csr_matrix((D_sh <= r_out * 0.9).astype(int)), directed=False)
                else:
                    n_sh_comp = 1
            else:
                n_sh_comp = 1
            if n_sh_comp <= 2:
                cand_tips.append((a, float(h_refl[a])))

    cand_tips.sort(key=lambda x: -x[1])
    diam = float(np.max(D_geo)) + 1e-12
    tips = []
    for a, _ in cand_tips:
        if all(D_geo[a, prev_a] >= 0.25 * diam for prev_a in tips):
            tips.append(a)

    if len(tips) == 0 and not (has_cycle and np.all(cycle_core_mask)):
        valid_lm = np.where(~cycle_core_mask)[0] if has_cycle else np.arange(Mc)
        if len(valid_lm) > 0:
            t0 = int(valid_lm[np.argmax(h_refl[valid_lm])])
            t1 = int(valid_lm[np.argmax(D_geo[t0, valid_lm])])
            tips = [t0] if D_geo[t0, t1] < 1e-9 else [t0, t1]

    return {
        "r_star": r_star, "h_refl": h_refl,
        "tips": tips, "green_center": green_center, "diam": diam,
    }


def partition_roots_and_sinks(
    tips: list[int],
    D_geo: np.ndarray,
    P1: np.ndarray,
    has_cycle: bool,
    cycle_core_mask: np.ndarray,
    t_mean_lm: Optional[np.ndarray] = None,
    potency_lm: Optional[np.ndarray] = None,
    omega_ext: Optional[np.ndarray] = None,
) -> tuple[list[int], list[int], bool]:
    """
    Unrestricted |A| >= 1, |B| >= 1 tip partition via 1-hop local Markov smoothing and exact 1D 2-means.
    Preserves both Convergent Y ({R1, R2} -> T) and Divergent Y (R -> {T1, T2}).
    """
    if has_cycle and np.any(cycle_core_mask) and len(tips) >= 1:
        return np.where(cycle_core_mask)[0].tolist(), tips, True

    if len(tips) == 0:
        return [], [], False
    if len(tips) == 1:
        t0 = tips[0]
        tips = [t0, int(np.argmax(D_geo[t0]))]

    def _split_1d_2means(scores: np.ndarray, descending: bool = False):
        order = np.argsort(scores)[::-1] if descending else np.argsort(scores)
        vals = scores[order]
        sse1 = float(np.sum((vals - vals.mean()) ** 2))
        if sse1 < 1e-12:
            return [tips[order[0]]], [tips[i] for i in order[1:]], False
        best_sse2, best_split = np.inf, 1
        for s in range(1, len(vals)):
            g1, g2 = vals[:s], vals[s:]
            sse = float(np.sum((g1 - g1.mean()) ** 2) + np.sum((g2 - g2.mean()) ** 2))
            if sse < best_sse2:
                best_sse2, best_split = sse, s
        return [tips[i] for i in order[:best_split]], [tips[i] for i in order[best_split:]], bool(best_sse2 < 0.5 * sse1)

    if t_mean_lm is not None:
        return _split_1d_2means((P1 @ t_mean_lm)[tips], descending=False)

    if omega_ext is not None and np.max(np.abs(omega_ext)) > 1e-6:
        div_v = P1 @ omega_ext.sum(axis=1)
        roots = [tips[i] for i in range(len(tips)) if div_v[tips[i]] > 0]
        sinks = [tips[i] for i in range(len(tips)) if div_v[tips[i]] <= 0]
        if roots and sinks:
            return roots, sinks, True

    if potency_lm is not None:
        return _split_1d_2means((P1 @ potency_lm)[tips], descending=True)

    return [tips[0]], tips[1:], False


def solve_tpt_and_pseudotime(
    Q: np.ndarray,
    P: np.ndarray,
    pi: np.ndarray,
    D_geo: np.ndarray,
    edge_mask: np.ndarray,
    edge_len: np.ndarray,
    Z_c: np.ndarray,
    roots: list[int],
    sinks: list[int],
    t_mean_lm: Optional[np.ndarray] = None,
) -> dict:
    """
    Exact Zero-Beta Non-Equilibrium Transition Path Theory (TPT):
    - Arm-length-invariant Gromov-Product committed terminal cores (eliminates 5:1 asymmetric resistance bias!)
    - Strictly diagonally dominant M-matrix forward committors q_k^+ in [0, 1] & fate entropy H(x)
    - NESS reactive current J_eff & O(L) linear Hodge-integrated reactive arc-length pseudotime Phi
    - Intrinsic manifold tangent drift velocity field v_den (Mc, r_gd) & bifurcation saddle scores!
    """
    Mc = Q.shape[0]
    K = len(sinks)
    if K == 0 or len(roots) == 0:
        return {
            "fate_probs": np.zeros((Mc, 0)),
            "fate_entropy": np.zeros(Mc),
            "pseudotime": np.full(Mc, np.nan),
            "J_eff": np.zeros((Mc, Mc)),
            "J_net": np.zeros((Mc, Mc)),
            "velocity_den": np.zeros_like(Z_c),
            "P_dir": P.copy(),
            "branch_lm": np.zeros(Mc, dtype=int),
            "branchpoints": [],
            "cores": [],
        }

    root_set = set(roots)
    if K >= 2 and t_mean_lm is None:
        # Exact arm-length-invariant Gromov-Product committed terminal cores:
        # delta_branch(a, k) = (a | s_k)_A - max_{j != k} (a | s_j)_A
        d_A = np.min(D_geo[:, roots], axis=1)
        gromov = np.zeros((Mc, K), dtype=np.float64)
        for k, s_k in enumerate(sinks):
            gromov[:, k] = 0.5 * (d_A + d_A[s_k] - D_geo[:, s_k])
        delta_br = np.zeros((Mc, K), dtype=np.float64)
        for k in range(K):
            other_max = np.max(np.delete(gromov, k, axis=1), axis=1)
            delta_br[:, k] = gromov[:, k] - other_max
        reaches = [max(float(delta_br[sinks[k], k]), 1e-6) for k in range(K)]
        r_commit = 0.5 * min(reaches)
        cores = []
        for k in range(K):
            core_k = np.where((delta_br[:, k] >= r_commit) & (np.argmax(delta_br, axis=1) == k))[0].tolist()
            core_k = [a for a in core_k if a not in root_set]
            if sinks[k] not in core_k:
                core_k.append(sinks[k])
            cores.append(core_k)
    else:
        cores = [[s] for s in sinks]

    # Exact M-matrix forward fate committors q_k^+
    fate_probs = np.zeros((Mc, K), dtype=np.float64)
    if K == 1:
        fate_probs[:, 0] = 1.0
    else:
        core_union = set(a for ck in cores for a in ck)
        free = np.array([a for a in range(Mc) if a not in core_union], dtype=int)
        if len(free) == 0:
            for k, ck in enumerate(cores):
                fate_probs[ck, k] = 1.0
        else:
            Q_ff = sp.csr_matrix(Q[np.ix_(free, free)]) - sp.eye(len(free), format="csr") * 1e-12
            for k in range(K):
                fate_probs[cores[k], k] = 1.0
                rhs = -Q[np.ix_(free, cores[k])].sum(axis=1)
                fate_probs[free, k] = np.clip(spsolve(Q_ff, rhs), 0.0, 1.0)
            rs = fate_probs.sum(axis=1, keepdims=True)
            fate_probs = np.where(rs > 1e-12, fate_probs / rs, 1.0 / K)

    fate_entropy = -np.sum(fate_probs * np.log(np.clip(fate_probs, 1e-15, 1.0)), axis=1)

    J_net = np.zeros((Mc, Mc), dtype=np.float64)
    J_eff = np.zeros((Mc, Mc), dtype=np.float64)
    if t_mean_lm is not None:
        sink_set = set(a for ck in cores for a in ck) - root_set
        if not sink_set:
            sink_set = set(sinks)
        free_ab = np.array([a for a in range(Mc) if a not in root_set and a not in sink_set], dtype=int)

        q_plus_tot = np.zeros(Mc, dtype=np.float64)
        q_plus_tot[list(sink_set)] = 1.0
        q_minus = np.zeros(Mc, dtype=np.float64)
        q_minus[list(root_set)] = 1.0

        Q_rev = (pi[None, :] * Q.T) / (pi[:, None] + 1e-30)
        np.fill_diagonal(Q_rev, 0.0)
        np.fill_diagonal(Q_rev, -Q_rev.sum(axis=1))

        if len(free_ab) > 0:
            Q_ff_ab = sp.csr_matrix(Q[np.ix_(free_ab, free_ab)]) - sp.eye(len(free_ab), format="csr") * 1e-12
            q_plus_tot[free_ab] = np.clip(spsolve(Q_ff_ab, -Q[np.ix_(free_ab, list(sink_set))].sum(axis=1)), 0.0, 1.0)
            Qr_ff_ab = sp.csr_matrix(Q_rev[np.ix_(free_ab, free_ab)]) - sp.eye(len(free_ab), format="csr") * 1e-12
            q_minus[free_ab] = np.clip(spsolve(Qr_ff_ab, -Q_rev[np.ix_(free_ab, list(root_set))].sum(axis=1)), 0.0, 1.0)

        J_raw = (pi[:, None] * q_minus[:, None]) * Q * q_plus_tot[None, :]
        J_net = J_raw - J_raw.T
        J_eff = np.maximum(0.0, J_net)

    # Hodge-integrated reactive arc-length pseudotime Phi (O(L) linear across unequal branches!)
    d_from_root = np.min(D_geo[:, roots], axis=1)
    u_idx, v_idx = np.where(np.triu(edge_mask, k=1))
    if t_mean_lm is not None:
        j_max = float(np.max(np.abs(J_net))) + 1e-30
        j_uv = J_net[u_idx, v_idx]
        active_j = np.abs(j_uv) > 1e-2 * j_max
        dt_uv = t_mean_lm[v_idx] - t_mean_lm[u_idx]
        fb_sgn = np.where(np.abs(dt_uv) > 1e-4, np.sign(dt_uv), np.sign(d_from_root[v_idx] - d_from_root[u_idx]))
        sgn = np.where(active_j, np.sign(j_uv), fb_sgn)
    else:
        sgn = np.sign(d_from_root[v_idx] - d_from_root[u_idx])

    ell_e = np.maximum(edge_len[u_idx, v_idx], 1e-8)
    w_e = 1.0 / (ell_e ** 2)
    alpha_e = sgn * ell_e

    rows_L = np.concatenate([u_idx, v_idx, u_idx, v_idx])
    cols_L = np.concatenate([u_idx, v_idx, v_idx, u_idx])
    vals_L = np.concatenate([w_e, w_e, -w_e, -w_e])
    L_hodge = sp.coo_matrix((vals_L, (rows_L, cols_L)), shape=(Mc, Mc)).tocsr()
    rhs_h = np.zeros(Mc, dtype=np.float64)
    np.add.at(rhs_h, v_idx, w_e * alpha_e)
    np.add.at(rhs_h, u_idx, -w_e * alpha_e)

    free_r = np.array([a for a in range(Mc) if a not in root_set], dtype=int)
    pt = np.zeros(Mc, dtype=np.float64)
    if len(free_r) > 0:
        L_ff = L_hodge[np.ix_(free_r, free_r)] + sp.eye(len(free_r), format="csr") * 1e-10
        pt[free_r] = spsolve(L_ff, rhs_h[free_r])
    pt = pt - np.min(pt)

    # Splicing-free intrinsic manifold drift velocity field v_den (Mc, r_gd) & directed transition matrix P_dir:
    # For each landmark a, weight local outgoing neighbors b with Phi_b > Phi_a by P[a, b] * (Phi_b - Phi_a) / ell_ab
    d_phi = pt[None, :] - pt[:, None]  # (Mc, Mc)
    fwd_w = np.where(edge_mask & (d_phi > 0), P * np.maximum(d_phi, 0.0) / np.maximum(edge_len, 1e-8), 0.0)
    if t_mean_lm is not None:
        fwd_w = fwd_w + np.maximum(J_eff, 0.0) / (float(np.max(J_eff)) + 1e-30) * np.where(edge_mask, 1.0, 0.0)
    row_s = fwd_w.sum(axis=1, keepdims=True)
    P_dir = np.where(row_s > 1e-15, fwd_w / np.maximum(row_s, 1e-15), 0.0)
    # Tangent displacement v_a = sum_b P_dir[a, b] * (z_b - z_a)
    velocity_den = (P_dir @ Z_c) - (P_dir.sum(axis=1, keepdims=True) * Z_c)

    # Branch assignments (0 = uncommitted progenitor/trunk; 1..K = committed lineage k) & bifurcation saddles!
    branch_lm = np.zeros(Mc, dtype=int)
    branchpoints = []
    if K == 1:
        branch_lm[:] = 1
    else:
        max_q = np.max(fate_probs, axis=1)
        arg_q = np.argmax(fate_probs, axis=1)
        # Committed when majority fate exceeds 1/2 + 1/(2*K) (pure symmetry midpoint between 1/K uniform and 1.0)
        commit_thr = 0.5 * (1.0 + 1.0 / K)
        committed = max_q >= commit_thr
        branch_lm[committed] = arg_q[committed] + 1
        # Bifurcation saddle = landmark maximizing Fisher commitment speed ||nabla q_k^+||^2 * q_k^+(1-q_k^+)
        # inside uncommitted zone!
        uncomm = np.where(~committed)[0]
        if len(uncomm) > 0:
            # Local gradient energy of fate_probs on local edges
            grad_q2 = np.zeros(Mc, dtype=np.float64)
            for a in uncomm:
                nbrs = np.where(edge_mask[a])[0]
                if len(nbrs) > 0:
                    dq = fate_probs[nbrs] - fate_probs[a : a + 1]
                    ell = np.maximum(edge_len[a, nbrs], 1e-8)
                    grad_q2[a] = float(np.mean(np.sum(dq ** 2, axis=1) / (ell ** 2)))
            saddle_score = fate_entropy * grad_q2
            bp = int(uncomm[np.argmax(saddle_score[uncomm])])
            branchpoints.append(bp)

    return {
        "fate_probs": fate_probs,
        "fate_entropy": fate_entropy,
        "pseudotime": pt,
        "J_eff": J_eff,
        "J_net": J_net,
        "velocity_den": velocity_den,
        "P_dir": P_dir,
        "branch_lm": branch_lm,
        "branchpoints": branchpoints,
        "cores": cores,
    }


def compute_cyclic_velocity(
    Z_c: np.ndarray,
    theta_c: np.ndarray,
    edge_mask: np.ndarray,
    edge_len: np.ndarray,
    K_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tangent velocity vector field & directed transition kernel around a periodic cycle S^1."""
    Mc = Z_c.shape[0]
    # Forward angular difference dtheta in (-pi, pi]
    dth = (theta_c[None, :] - theta_c[:, None] + np.pi) % (2.0 * np.pi) - np.pi
    fwd = np.where(edge_mask & (dth > 0), K_c * dth / np.maximum(edge_len, 1e-8), 0.0)
    rs = fwd.sum(axis=1, keepdims=True)
    P_cyc = np.where(rs > 1e-15, fwd / np.maximum(rs, 1e-15), 0.0)
    v_den = (P_cyc @ Z_c) - (P_cyc.sum(axis=1, keepdims=True) * Z_c)
    return v_den, P_cyc
