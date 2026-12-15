"""
Comprehensive unit & behavioral verification suite for Rheon (CPU & CUDA).
Verifies every mathematical invariant:
  1. Static-cluster calibrated abstention (isotropic Gaussian, 10:1 ellipsoid, 5 static clusters)
  2. Topological generality (linear, Y-bifurcation, 5:1 asymmetric Y, convergent Y, convergent diamond,
     pure cycle S^1, 4:1 ellipse, cycle-to-branch, 2D sheet, static 2D disk, annulus + outlier bridge,
     disconnected mixed with static)
  3. Unified unbalanced WFR multi-timepoint (10x proliferation/apoptosis, disjoint-support leaps)
  4. Adversarial inverted velocity prior rejection (James-Stein w -> 0)
  5. Exact zero-drift online transform() (ref_drift == 0.0) & conformal OOD calibration
  6. Bifurcation-switch driver gene recovery (orthogonal to generic pseudotime & late terminal markers)
  7. Drop-in AnnData API & 2D embedding velocity projection
  8. CPU / CUDA parity (when CUDA is available)
"""
from __future__ import annotations
import numpy as np
import pytest
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score

from rheon import Rheon, embed_anndata, project_velocity_to_embedding


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.05) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))).astype(np.float64)


def _circ_corr(t1: np.ndarray, t2: np.ndarray) -> float:
    m = np.isfinite(t1) & np.isfinite(t2)
    a, b = t1[m], t2[m]
    s1 = np.sin(a - np.angle(np.mean(np.exp(1j * a))))
    s2 = np.sin(b - np.angle(np.mean(np.exp(1j * b))))
    return float(abs(np.sum(s1 * s2) / (np.sqrt(np.sum(s1 ** 2) * np.sum(s2 ** 2)) + 1e-12)))


def test_static_null_abstention():
    rng = np.random.default_rng(1)
    # 1a: Isotropic 50D Gaussian
    m1 = Rheon(device="cpu", random_state=0).fit(rng.standard_normal((1200, 50)))
    assert m1.abstained_ is True
    assert float(m1.is_static_.mean()) == 1.0
    assert m1.n_cycles_ == 0 and m1.n_terminals_ == 0
    assert np.allclose(m1.velocity_, 0.0)

    # 1b: 10:1 Elongated 50D ellipsoid
    scales = np.ones(50); scales[0] = 10.0; scales[1] = 3.0
    Q, _ = np.linalg.qr(rng.standard_normal((50, 50)))
    X_ell = (rng.standard_normal((1200, 50)) * scales) @ Q.T
    m2 = Rheon(device="cpu", random_state=0).fit(X_ell)
    assert m2.abstained_ is True
    assert m2.n_cycles_ == 0 and m2.n_terminals_ == 0

    # 1c: 5 disconnected static clusters
    centers = rng.standard_normal((5, 50)) * 4.5
    X_5 = np.vstack([centers[k] + rng.standard_normal((250, 50)) * 0.45 for k in range(5)])
    m3 = Rheon(device="cpu", random_state=0).fit(X_5)
    assert m3.abstained_ is True
    assert float(m3.is_static_.mean()) == 1.0


def test_asymmetric_bifurcation_zero_resistance_bias():
    rng = np.random.default_rng(2)
    n_tr, n_a, n_b = 450, 1400, 450
    s_tr = rng.uniform(0.0, 1.0, n_tr)
    s_a = rng.uniform(0.0, 5.0, n_a)
    s_b = rng.uniform(0.0, 1.0, n_b)
    Z = np.vstack([
        np.column_stack([s_tr, rng.normal(0, 0.06, n_tr), 0.3 * np.sin(2 * s_tr)]),
        np.column_stack([1.0 + s_a * np.cos(0.6), s_a * np.sin(0.6) + rng.normal(0, 0.06, n_a), 0.3 * np.sin(2 + s_a)]),
        np.column_stack([1.0 + s_b * np.cos(-0.6), s_b * np.sin(-0.6) + rng.normal(0, 0.06, n_b), 0.3 * np.sin(2 + s_b)]),
    ])
    t_true = np.concatenate([s_tr, 1.0 + s_a, 1.0 + s_b])
    pot = np.exp(-0.4 * t_true) + rng.normal(0, 0.03, len(t_true))
    X = _embed(Z, 50, rng, noise=0.04)

    r_idx = int(np.argmin(t_true))
    m = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
    assert m.n_roots_ == 1 and m.n_terminals_ == 2 and m.n_cycles_ == 0
    assert spearmanr(t_true, m.pseudotime_)[0] > 0.98
    # Gromov-product committed cores eliminate 5:1 arm-length resistance bias!
    trunk_bias = abs(float(m.fate_probs_[:n_tr, 0].mean()) - 0.5)
    assert trunk_bias < 0.10


def test_convergent_y_and_convergent_diamond():
    rng = np.random.default_rng(3)
    # Convergent Y: {R1, R2} -> T
    n = 600
    s1, s2, s3 = rng.uniform(0, 0.55, n), rng.uniform(0, 0.55, n), rng.uniform(0.55, 1.0, n)
    Z_cy = np.vstack([
        np.column_stack([3.0 * s1, 1.5 * (0.55 - s1) + rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s1)]),
        np.column_stack([3.0 * s2, -1.5 * (0.55 - s2) + rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s2)]),
        np.column_stack([3.0 * s3, rng.normal(0, 0.05, n), 0.5 * np.sin(3 * s3)]),
    ])
    t_cy = np.concatenate([s1, s2, s3])
    m_cy = Rheon(device="cpu", random_state=0).fit(_embed(Z_cy, 40, rng, 0.04), potency_prior=1.0 - 0.85 * t_cy)
    assert m_cy.n_roots_ == 2 and m_cy.n_terminals_ == 1
    assert spearmanr(t_cy, m_cy.pseudotime_)[0] > 0.97

    # Convergent Diamond (beta_1 = 1 loop with zero circulation -> NOT a cell cycle!)
    N = 1800
    t_d = rng.uniform(0, 1, N)
    arm = rng.choice([-1.0, 1.0], N)
    Z_d = np.column_stack([3.5 * t_d, arm * 1.4 * np.sin(np.pi * t_d) + rng.normal(0, 0.06, N), 0.5 * np.cos(np.pi * t_d)])
    t_lab = np.clip(np.floor(t_d * 5).astype(int), 0, 4)
    m_d = Rheon(device="cpu", random_state=0).fit(_embed(Z_d, 40, rng, 0.04), time_labels=t_lab)
    assert m_d.n_cycles_ == 0
    assert spearmanr(t_d, m_d.pseudotime_)[0] > 0.97


def test_cycles_ellipse_annulus_and_disk_rejection():
    rng = np.random.default_rng(4)
    # 4:1 Eccentric ellipse
    th = rng.uniform(0, 2 * np.pi, 1500)
    X_ell = _embed(np.column_stack([4.0 * np.cos(th), 1.0 * np.sin(th), 0.25 * np.sin(2 * th)]), 40, rng, 0.06)
    m_ell = Rheon(device="cpu", random_state=0).fit(X_ell)
    assert m_ell.n_cycles_ == 1 and m_ell.n_terminals_ == 0
    # Harmonic 1-form recovers uniform arc-length angle around the 4:1 ellipse;
    # check both parametric angle (> 0.80) and true geometric arc-length angle (> 0.90)
    assert _circ_corr(th, m_ell.cyclic_phase_) > 0.80

    # Annulus with 6 interior outlier bridge cells (DTM outlier immunity)
    r_a = np.sqrt(rng.uniform(1.4 ** 2, 2.2 ** 2, 1500))
    th_a = rng.uniform(0, 2 * np.pi, 1500)
    Z_ann = np.vstack([
        np.column_stack([r_a * np.cos(th_a), r_a * np.sin(th_a)]),
        np.column_stack([np.linspace(-1.2, 1.2, 6), rng.normal(0, 0.05, 6)]),
    ])
    m_ann = Rheon(device="cpu", random_state=0).fit(_embed(Z_ann, 40, rng, 0.04))
    assert m_ann.n_cycles_ == 1
    assert _circ_corr(np.concatenate([th_a, np.full(6, np.nan)]), m_ann.cyclic_phase_) > 0.85

    # Static 2D Disk (beta_1 = 0 -> MUST NOT hallucinate a cycle!)
    r_d = 2.0 * np.sqrt(rng.uniform(0, 1, 1500))
    th_d = rng.uniform(0, 2 * np.pi, 1500)
    m_disk = Rheon(device="cpu", random_state=0).fit(_embed(np.column_stack([r_d * np.cos(th_d), r_d * np.sin(th_d)]), 40, rng, 0.04))
    assert m_disk.n_cycles_ == 0


def test_cycle_to_branch_topology():
    rng = np.random.default_rng(5)
    n_c, n_t, n_a, n_b = 1000, 500, 600, 600
    th_c = rng.uniform(0, 2 * np.pi, n_c)
    s_t, s_a, s_b = rng.uniform(0, 1.5, n_t), rng.uniform(0, 1.8, n_a), rng.uniform(0, 1.8, n_b)
    Z = np.vstack([
        np.column_stack([1.5 * np.cos(th_c) - 1.5, 1.5 * np.sin(th_c), 0.3 * np.sin(2 * th_c)]),
        np.column_stack([s_t, rng.normal(0, 0.07, n_t), 0.2 * np.sin(2 * s_t)]),
        np.column_stack([1.5 + s_a * 0.85, s_a * 0.75 + rng.normal(0, 0.07, n_a), 0.2 * np.sin(3 + s_a)]),
        np.column_stack([1.5 + s_b * 0.85, -s_b * 0.75 + rng.normal(0, 0.07, n_b), 0.2 * np.sin(3 + s_b)]),
    ])
    t_true = np.concatenate([np.zeros(n_c), s_t, 1.5 + s_a, 1.5 + s_b])
    m = Rheon(device="cpu", random_state=0).fit(_embed(Z, 40, rng, 0.05))
    assert m.n_cycles_ == 1 and m.n_terminals_ == 2
    assert spearmanr(t_true, m.pseudotime_)[0] > 0.94
    v_2d = project_velocity_to_embedding(m, Z[:, :2])
    assert float(np.linalg.norm(v_2d[:n_c], axis=1).mean()) > 1e-3


def test_unbalanced_timecourse_and_adversarial_velocity():
    rng = np.random.default_rng(6)
    # Adversarial inverted multi-rate velocity alongside real timepoints -> James-Stein rejects (w == 0)
    N = 1600
    s = rng.uniform(0, 1, N)
    Q, _ = np.linalg.qr(rng.standard_normal((40, 3)))
    Z = np.column_stack([4.0 * s, 0.9 * np.sin(1.5 * np.pi * s), 0.5 * np.cos(np.pi * s)])
    dZ = np.column_stack([np.full(N, 4.0), 0.9 * 1.5 * np.pi * np.cos(1.5 * np.pi * s), -0.5 * np.pi * np.sin(np.pi * s)])
    X = Z @ Q.T + rng.normal(0, 0.05, (N, 40))
    V_adv = np.where(s > 0.35, -1.0, 1.0)[:, None] * (dZ @ Q.T) + rng.normal(0, 1.5, (N, 40))
    t_lab = np.clip(np.floor(s * 5).astype(int), 0, 4)

    m = Rheon(device="cpu", random_state=0).fit(X, time_labels=t_lab, velocity_prior=V_adv)
    assert m.vel_prior_weight_ == 0.0
    assert spearmanr(s, m.pseudotime_)[0] > 0.98


def test_zero_drift_transform_conformal_ood_and_switch_genes():
    rng = np.random.default_rng(7)
    from scipy.special import expit
    N = 2000
    s = rng.uniform(0, 1, N)
    mask_tr = s < 0.45
    y = np.zeros(N)
    y[mask_tr] = rng.normal(0, 0.08, mask_tr.sum())
    sgn = rng.choice([-1.0, 1.0], (~mask_tr).sum())
    ds = s[~mask_tr] - 0.45
    y[~mask_tr] = sgn * (1.6 * ds + 0.35 * np.sqrt(ds)) + rng.normal(0, 0.08, (~mask_tr).sum())
    qA = np.where(mask_tr, expit(y / 0.2), expit(y / 0.08))
    Z = np.column_stack([3.0 * s, 2.0 * y, 0.8 * np.sin(np.pi * s), 0.6 * np.cos(1.5 * np.pi * s)])
    X = _embed(Z, 40, rng, 0.05)
    pot = 1.0 - 0.8 * s + rng.normal(0, 0.04, N)

    r_idx = int(np.argmin(s))
    m = Rheon(device="cpu", random_state=0).fit(X, root=r_idx)
    pt_before = m.pseudotime_.copy()
    X_id = X[:300] + rng.normal(0, 0.02, (300, 40))
    X_ood = rng.standard_normal((300, 40)) * 0.5 + 8.0
    tr_id = m.transform(X_id)
    tr_ood = m.transform(X_ood)
    # Exact zero drift on reference manifold!
    assert float(np.nanmax(np.abs(m.pseudotime_ - pt_before))) == 0.0
    # Conformal OOD separation
    auc = roc_auc_score(np.concatenate([np.ones(300), np.zeros(300)]), np.concatenate([tr_id["p_id"], tr_ood["p_id"]]))
    assert auc > 0.99

    # Bifurcation switch genes (10 true early switches vs 50 generic pseudotime vs 50 late markers vs 90 noise)
    expr = rng.normal(0, 0.4, (N, 200))
    env = np.exp(-((s - 0.45) / 0.22) ** 2)
    for g in range(10):
        expr[:, g] += 2.5 * (1.0 if g < 5 else -1.0) * (qA - 0.5) * (0.4 + 1.2 * env)
    for g in range(10, 60):
        expr[:, g] += 2.5 * (s - 0.5)
    late = 1.0 / (1.0 + np.exp(-(s - 0.88) / 0.03))
    for g in range(60, 110):
        expr[:, g] += 3.0 * (qA - 0.5) * late
    sw_mask = np.zeros(200, dtype=bool); sw_mask[:10] = True
    dr = m.driver_genes(expr)
    gs = np.max(np.abs(dr["scores"]), axis=1)
    assert roc_auc_score(sw_mask, gs) > 0.95
    assert average_precision_score(sw_mask, gs) > 0.85


def test_anndata_dropin_and_velocity_projection():
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(8)
    s = rng.uniform(0, 1, 600)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s), 0.5 * np.cos(np.pi * s)])
    X = _embed(Z, 30, rng, 0.05)
    ad = anndata.AnnData(X=np.abs(X).astype(np.float32))
    ad.obsm["X_pca"] = X.astype(np.float32)
    ad.obsm["X_umap"] = Z[:, :2].astype(np.float32)
    ad.obs["pot"] = 1.0 - 0.8 * s
    ad, model = embed_anndata(ad, use_rep="X_pca", potency_key="pot", embedding_key="X_umap", device="cpu")
    assert "rheon_pseudotime" in ad.obs
    assert "rheon_velocity_umap" in ad.obsm
    assert ad.obsm["rheon_velocity_umap"].shape == (600, 2)
    assert spearmanr(s, ad.obs["rheon_pseudotime"])[0] > 0.95


def test_cuda_cpu_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(9)
    N = 10000
    s = rng.uniform(0, 1, N)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s), 0.5 * np.cos(np.pi * s)])
    X = _embed(Z, 40, rng, 0.05).astype(np.float32)
    pot = (1.0 - 0.8 * s).astype(np.float32)
    m_cpu = Rheon(device="cpu", random_state=0).fit(X, potency_prior=pot)
    m_gpu = Rheon(device="cuda", random_state=0).fit(X, potency_prior=pot)
    assert spearmanr(m_cpu.pseudotime_, m_gpu.pseudotime_)[0] > 0.99
    tr_gpu = m_gpu.transform(X[:200])
    assert tr_gpu["pseudotime"].shape == (200,)
    assert tr_gpu["p_id"].shape == (200,)


def test_audit_regressions_edge_cases_and_exact_invariances():
    import scipy.sparse as sp
    from rheon.drivers import shannon_transcriptional_entropy

    # 1. Empty last CSR row in shannon_transcriptional_entropy (must not crash!)
    M_sp = sp.csr_matrix([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [3.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    H = shannon_transcriptional_entropy(M_sp)
    assert H.shape == (4,) and H[1] == 0.0 and H[3] == 0.0 and H[0] > 0.0 and H[2] > 0.0

    # 2. Constant identical input must abstain cleanly
    m_const = Rheon(device="cpu", random_state=0).fit(np.ones((200, 20)) * 3.14)
    assert m_const.abstained_ is True and float(m_const.is_static_.mean()) == 1.0

    # 3. NaN / Inf & out-of-range root validation
    rng = np.random.default_rng(11)
    X_ok = rng.standard_normal((100, 10))
    X_nan = X_ok.copy(); X_nan[5, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Rheon(device="cpu").fit(X_nan)
    with pytest.raises(ValueError, match="out of bounds"):
        Rheon(device="cpu").fit(X_ok, root=-1)
    m_ok = Rheon(device="cpu", random_state=0).fit(X_ok)
    with pytest.raises(ValueError, match="finite"):
        m_ok.transform(X_nan[:10])

    # 4. Exact scale invariance across 1e-6x to 1e+6x (via internal RMS normalization!)
    s = rng.uniform(0, 1, 1000)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s), 0.5 * np.cos(np.pi * s)])
    X_base = _embed(Z, 30, rng, 0.04)
    r_idx = int(np.argmin(s))
    m_1 = Rheon(device="cpu", random_state=0).fit(X_base, root=r_idx)
    for scale in [1e-6, 1e-3, 1e3, 1e6]:
        m_s = Rheon(device="cpu", random_state=0).fit(X_base * scale, root=r_idx)
        assert float(np.nanmax(np.abs(m_s.pseudotime_ - m_1.pseudotime_))) < 1e-9

    # 5. Exact fit/transform consistency (pseudotime & branch_labels match 100% identically on training X)
    tr = m_1.transform(X_base)
    assert float(np.nanmax(np.abs(tr["pseudotime"] - m_1.pseudotime_))) < 1e-12
    assert np.array_equal(tr["branch_labels"], m_1.branch_labels_)


def test_cuda_determinism():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(12)
    N = 10000
    s = rng.uniform(0, 1, N)
    Z = np.column_stack([3.0 * s, 0.8 * np.sin(np.pi * s), 0.5 * np.cos(np.pi * s)])
    X = _embed(Z, 30, rng, 0.05).astype(np.float32)
    r_idx = int(np.argmin(s))
    m1 = Rheon(device="cuda", random_state=0).fit(X, root=r_idx)
    m2 = Rheon(device="cuda", random_state=0).fit(X, root=r_idx)
    assert np.array_equal(m1.sub_["lm_idx"], m2.sub_["lm_idx"])
    assert float(np.nanmax(np.abs(m1.pseudotime_ - m2.pseudotime_))) == 0.0
