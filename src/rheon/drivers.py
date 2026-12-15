"""
Decision-Zone Pseudotime-Orthogonal Bifurcation-Switch Driver Gene Inference.

Separates true early fate-biasing switch genes at bifurcation saddles from both:
  1. Generic pan-lineage pseudotime maturation genes (eliminated via exact Silverman-bandwidth
     Nadaraya-Watson conditional expectation subtraction E[g | Phi]), and
  2. Late post-commitment terminal markers (eliminated via the quadratic decision-zone envelope
     (4 * q_k^+ * (1 - q_k^+))^2, which vanishes on committed terminal arms).
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np
import scipy.sparse as sp


def _aggregate_expr_to_landmarks(
    expr,
    argmax_lm: np.ndarray,
    M: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-safe O(nnz) aggregation of sparse or dense gene expression matrix (N, G) onto M landmarks."""
    N, G = expr.shape
    counts = np.bincount(argmax_lm, minlength=M).astype(np.float64)
    # Build sparse indicator matrix S (M, N) with S[argmax_lm[i], i] = 1
    S = sp.csr_matrix(
        (np.ones(N, dtype=np.float64), (argmax_lm, np.arange(N))),
        shape=(M, N),
    )
    if sp.issparse(expr):
        G_sum = (S @ expr.astype(np.float64)).toarray()
    else:
        G_sum = np.asarray(S @ np.asarray(expr, dtype=np.float64), dtype=np.float64)
    G_lm = G_sum / np.maximum(counts[:, None], 1.0)
    mass_lm = counts / max(counts.sum(), 1.0)
    return G_lm, mass_lm


def score_switch_genes(
    expr,
    argmax_lm: np.ndarray,
    pseudotime_lm: np.ndarray,
    fate_probs_lm: np.ndarray,
) -> np.ndarray:
    """
    Score every gene g for bifurcation-switch driver activity toward each terminal fate k.
    Returns scores of shape (G, K).
    """
    M = len(pseudotime_lm)
    G = expr.shape[1]
    K = fate_probs_lm.shape[1]
    if K < 2:
        return np.zeros((G, K), dtype=np.float64)

    G_lm, mass_lm = _aggregate_expr_to_landmarks(expr, argmax_lm, M)
    valid = np.isfinite(pseudotime_lm) & (mass_lm > 0)
    if valid.sum() < 10:
        return np.zeros((G, K), dtype=np.float64)

    Gv = G_lm[valid]
    Gv = (Gv - Gv.mean(axis=0, keepdims=True)) / (np.std(Gv, axis=0, keepdims=True) + 1e-8)
    phi = pseudotime_lm[valid]
    qv = fate_probs_lm[valid]
    mv = mass_lm[valid]
    mv = mv / mv.sum()
    Mv = len(phi)

    # Exact Silverman bandwidth for 1D Nadaraya-Watson regression E[. | Phi] (zero magic knob!)
    h_phi = max(1.06 * float(np.std(phi)) * (Mv ** (-0.2)), 1e-6)
    K_phi = np.exp(-0.5 * ((phi[:, None] - phi[None, :]) / h_phi) ** 2) * mv[None, :]
    K_phi /= np.maximum(K_phi.sum(axis=1, keepdims=True), 1e-30)

    G_perp = Gv - (K_phi @ Gv)
    Q_perp = qv - (K_phi @ qv)

    dz = (4.0 * qv * (1.0 - qv)) ** 2
    w_dz = mv[:, None] * dz
    w_dz /= np.maximum(w_dz.sum(axis=0, keepdims=True), 1e-12)

    scores = np.zeros((G, K), dtype=np.float64)
    for k in range(K):
        wk = w_dz[:, k]
        gp_k = G_perp - np.sum(wk[:, None] * G_perp, axis=0, keepdims=True)
        qp_k = Q_perp[:, k] - float(np.sum(wk * Q_perp[:, k]))
        cov_k = (wk * qp_k) @ gp_k
        q_std = np.sqrt(float(np.sum(wk * (qp_k ** 2))) + 1e-12)
        scores[:, k] = cov_k / q_std
    return scores


def rank_driver_genes(
    scores: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    top_n: int = 20,
) -> dict[int, list[tuple[str, float]]]:
    """Return top_n positively associated switch driver genes per terminal fate k."""
    G, K = scores.shape
    names = [str(g) for g in gene_names] if gene_names is not None else [f"gene_{i}" for i in range(G)]
    ranked = {}
    for k in range(K):
        order = np.argsort(scores[:, k])[::-1][:top_n]
        ranked[k] = [(names[int(i)], float(scores[i, k])) for i in order]
    return ranked


def shannon_transcriptional_entropy(counts) -> np.ndarray:
    """Depth-invariant Shannon transcriptional entropy H(i) = -sum_g p_ig ln p_ig."""
    if sp.issparse(counts):
        X = counts.tocsr().astype(np.float64)
        n_rows = X.shape[0]
        if X.nnz == 0:
            return np.zeros(n_rows, dtype=np.float64)
        rs = np.asarray(X.sum(axis=1)).ravel()
        inv_rs = np.zeros_like(rs, dtype=np.float64)
        np.divide(1.0, rs, out=inv_rs, where=rs > 0)
        nnz_per_row = np.diff(X.indptr)
        row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), nnz_per_row)
        p_data = np.maximum(X.data * inv_rs[row_idx], 0.0)
        ent = np.zeros_like(p_data)
        pos = p_data > 0
        ent[pos] = -p_data[pos] * np.log(p_data[pos])
        return np.bincount(row_idx, weights=ent, minlength=n_rows).astype(np.float64)
    X = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    P = X / np.maximum(X.sum(axis=1, keepdims=True), 1e-30)
    return -np.sum(np.where(P > 0, P * np.log(np.maximum(P, 1e-30)), 0.0), axis=1)
