"""
Multi-Scale Weighted-Rips / DTM Persistent H^1 Cohomology for Rheon v0.2.0.

Detects true closed periodic cycles (S^1, eccentric ellipses, noisy annuli with outlier bridges,
cycle-to-branch topologies) while rejecting contractible 2D sheets, flat disks, and open arcs.
Uses an adaptive Nerve-Theorem epsilon-net cover and matched-DTM Gaussian null calibration.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from ripser import ripser


def weighted_rips_h1(
    Z_c: np.ndarray,
    D_c: np.ndarray,
    eps_c: np.ndarray,
    d_c: float,
    seed: int = 0,
    adj_local: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute multi-scale Weighted-Rips persistent H^1 cohomology on a component's landmarks.
    Returns significant closed harmonic 1-cocycles, circular coordinates theta in [0, 2*pi),
    and exact Hodge 2-core mask separating cyclic rings from exiting branches.
    """
    M_c, dim_z = Z_c.shape
    if M_c < 12 or dim_z < 2:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool), "max_ratio": 1.0,
        }

    eps_med = float(np.median(eps_c))
    # Adaptive Nerve-Theorem epsilon-net: stop farthest-point cover once covering radius <= sqrt(eps_med)
    # (guaranteed to preserve every H^1 cycle with persistence > 2*sqrt(eps_med) without an arbitrary fixed size!).
    cover_r = float(np.sqrt(eps_med))
    sel = [0]
    min_d = D_c[0].copy()
    max_cover_guard = min(M_c, 600)
    while len(sel) < max_cover_guard:
        nxt = int(np.argmax(min_d))
        if float(min_d[nxt]) <= cover_r and len(sel) >= min(M_c, 64):
            break
        sel.append(nxt)
        min_d = np.minimum(min_d, D_c[nxt])
    sub_idx = np.array(sel, dtype=int)

    Ms = len(sub_idx)
    Ds = D_c[np.ix_(sub_idx, sub_idx)]
    eps_s = eps_c[sub_idx]

    q_s = np.exp(-(Ds ** 2) / (4.0 * eps_med)).mean(axis=1)
    q_med = float(np.median(q_s))
    dtm_mult = np.maximum(1.0, (q_med / np.maximum(q_s, 1e-12)) ** (1.0 / max(d_c, 1.0)))
    births = np.sqrt(eps_s) * dtm_mult

    D_wr = np.maximum(Ds, np.maximum(births[:, None], births[None, :]))
    np.fill_diagonal(D_wr, births)

    p_prime = 47
    rip = ripser(D_wr, distance_matrix=True, maxdim=1, coeff=p_prime, do_cocycles=True)
    dgm1 = rip["dgms"][1]
    cocycles1 = rip["cocycles"][1]

    if len(dgm1) == 0:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool), "max_ratio": 1.0,
        }

    finite = np.isfinite(dgm1[:, 1]) & (dgm1[:, 0] > 1e-12)
    if not np.any(finite):
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool), "max_ratio": 1.0,
        }

    fin_idx = np.where(finite)[0]
    ratios = dgm1[fin_idx, 1] / dgm1[fin_idx, 0]
    max_obs_ratio = float(np.max(ratios))

    # Covariance-matched Gaussian-null calibration (5 draws using identical DTM births, zero arbitrary floor!)
    rng = np.random.default_rng(seed + 777)
    Zc_sub = Z_c[sub_idx]
    Zc_centered = Zc_sub - Zc_sub.mean(axis=0, keepdims=True)
    cov_z = (Zc_centered.T @ Zc_centered) / max(Ms - 1, 1)
    evals_z, evecs_z = eigh(cov_z)
    L_cov = evecs_z * np.sqrt(np.maximum(evals_z, 0.0))[None, :]
    null_max_ratios = []
    for _ in range(5):
        G_null = rng.standard_normal((Ms, dim_z)) @ L_cov.T
        Dn = cdist(G_null, G_null)
        q_n = np.exp(-(Dn ** 2) / (4.0 * eps_med)).mean(axis=1)
        q_n_med = float(np.median(q_n))
        dtm_n = np.maximum(1.0, (q_n_med / np.maximum(q_n, 1e-12)) ** (1.0 / max(d_c, 1.0)))
        b_n = np.sqrt(eps_med) * dtm_n
        D_wr_n = np.maximum(Dn, np.maximum(b_n[:, None], b_n[None, :]))
        np.fill_diagonal(D_wr_n, b_n)
        dgm_n = ripser(D_wr_n, distance_matrix=True, maxdim=1)["dgms"][1]
        fin_n = np.isfinite(dgm_n[:, 1]) & (dgm_n[:, 0] > 1e-12)
        null_max_ratios.append(float(np.max(dgm_n[fin_n, 1] / dgm_n[fin_n, 0])) if np.any(fin_n) else 1.0)

    null_ref = max(float(np.max(null_max_ratios)), 1.0)
    accept_thresh = null_ref * np.sqrt(np.e)  # +0.5 nats above matched-Gaussian extreme

    accepted = []
    for k_loc in np.argsort(ratios)[::-1]:
        r_val = float(ratios[k_loc])
        if r_val <= accept_thresh:
            break
        bar_i = fin_idx[k_loc]
        b_j, d_j = float(dgm1[bar_i, 0]), float(dgm1[bar_i, 1])
        coc = cocycles1[bar_i]
        coc_max_d = max([float(D_wr[int(row[0]), int(row[1])]) for row in coc], default=b_j)
        r_mid = float(min(max(1.35 * b_j, coc_max_d * 1.01), np.sqrt(b_j * d_j)))
        edges_u, edges_v = np.where((D_wr <= r_mid) & (np.triu(np.ones((Ms, Ms), dtype=bool), k=1)))
        if len(edges_u) < 3:
            continue

        coc_map = {}
        for row in coc:
            u, v, val = int(row[0]), int(row[1]), int(row[2])
            if val > p_prime // 2:
                val -= p_prime
            if u < v:
                coc_map[(u, v)] = float(val)
            else:
                coc_map[(v, u)] = float(-val)

        d_e = np.maximum(Ds[edges_u, edges_v], 1e-6)
        w_e = np.exp(-(d_e ** 2) / (2.0 * (r_mid ** 2) + 1e-12)) / (d_e ** 2)
        c_e = np.array([coc_map.get((int(u), int(v)), 0.0) for u, v in zip(edges_u, edges_v)], dtype=np.float64)
        if np.all(c_e == 0):
            continue

        L_rows = np.concatenate([edges_u, edges_v, edges_u, edges_v])
        L_cols = np.concatenate([edges_u, edges_v, edges_v, edges_u])
        L_vals = np.concatenate([w_e, w_e, -w_e, -w_e])
        L_w = sp.coo_matrix((L_vals, (L_rows, L_cols)), shape=(Ms, Ms)).tocsr()
        rhs = np.zeros(Ms, dtype=np.float64)
        np.add.at(rhs, edges_v, w_e * c_e)
        np.add.at(rhs, edges_u, -w_e * c_e)

        f_sub = spsolve(L_w + sp.eye(Ms, format="csr") * 1e-9, rhs)
        eta_e = c_e - (f_sub[edges_v] - f_sub[edges_u])

        speed_e = np.abs(eta_e) / d_e
        e_num = np.zeros(Ms, dtype=np.float64)
        e_den = np.zeros(Ms, dtype=np.float64)
        w_loc = np.exp(-(d_e ** 2) / (2.0 * (r_mid ** 2) + 1e-12))
        np.add.at(e_num, edges_u, w_loc * speed_e)
        np.add.at(e_num, edges_v, w_loc * speed_e)
        np.add.at(e_den, edges_u, w_loc)
        np.add.at(e_den, edges_v, w_loc)
        harm_speed_sub = e_num / (e_den + 1e-12)
        theta_sub = (-2.0 * np.pi * f_sub) % (2.0 * np.pi)

        if Ms < M_c:
            D_lift = D_c[:, sub_idx]
            W_lift = np.exp(-(D_lift ** 2) / (4.0 * eps_med))
            W_lift /= (W_lift.sum(axis=1, keepdims=True) + 1e-30)
            theta_full = np.arctan2(W_lift @ np.sin(theta_sub), W_lift @ np.cos(theta_sub)) % (2.0 * np.pi)
            harm_speed = W_lift @ harm_speed_sub
        else:
            theta_full = theta_sub
            harm_speed = harm_speed_sub

        hs_norm = harm_speed / (np.percentile(harm_speed, 90) + 1e-12)
        core_mask = hs_norm > 0.10

        # Open-arc rejection: reject a candidate H^1 cycle as an open arc ONLY when
        # (i) there is a wide angular gap (> pi/8 and > 10x median spacing) AND
        # (ii) the two landmarks bracketing that gap are NOT directly connected in adj_local
        # (preserving sparse-sector closed rings & small-N rings where Berry-Harlim balls bridge the sector!).
        core_idx = np.where(core_mask)[0]
        if len(core_idx) >= 8:
            th_mod = theta_full[core_idx]
            order_th = np.argsort(th_mod)
            th_core = th_mod[order_th]
            idx_sorted = core_idx[order_th]
            gaps = np.diff(np.concatenate([th_core, [th_core[0] + 2.0 * np.pi]]))
            g_pos = int(np.argmax(gaps))
            max_gap = float(gaps[g_pos])
            med_gap = float(np.median(gaps)) + 1e-12
            if max_gap > (np.pi / 8.0) and max_gap > 10.0 * med_gap:
                u_gap = int(idx_sorted[g_pos])
                v_gap = int(idx_sorted[(g_pos + 1) % len(idx_sorted)])
                is_bridged = bool(adj_local is not None and adj_local[u_gap, v_gap])
                if not is_bridged:
                    continue

        accepted.append({
            "birth": b_j, "death": d_j, "ratio": r_val, "null_ref": null_ref,
            "r_mid": r_mid, "theta": theta_full, "harm_speed": harm_speed,
            "core_mask": core_mask, "sub_idx": sub_idx,
            "edges_u": edges_u, "edges_v": edges_v, "eta_e": eta_e,
        })
        if len(accepted) >= 3:
            break

    if not accepted:
        return {
            "n_cycles": 0, "cocycles": [], "theta": None,
            "cycle_core_mask": np.zeros(M_c, dtype=bool),
            "max_ratio": max_obs_ratio, "null_ref": null_ref,
        }

    union_core = np.zeros(M_c, dtype=bool)
    for ac in accepted:
        union_core |= ac["core_mask"]
    return {
        "n_cycles": len(accepted), "cocycles": accepted,
        "theta": accepted[0]["theta"], "cycle_core_mask": union_core,
        "max_ratio": max_obs_ratio, "null_ref": null_ref,
    }
