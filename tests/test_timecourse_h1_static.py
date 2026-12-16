"""Regression tests for timecourse root/sink slicing, H^1 flow alignment, and static/branch hygiene."""
from __future__ import annotations

import numpy as np
from rheon import Rheon
from rheon.transport import find_timecourse_roots_and_sinks


def _embed(Z: np.ndarray, D: int, rng: np.random.Generator, noise: float = 0.03) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T + rng.normal(0.0, noise, (Z.shape[0], D))


def test_degree0_isolated_t0_root_preserved():
    """Degree-0 isolated landmarks in adj_t must retain density instead of zeroing to landmark 0."""
    D_ZZ = np.array([
        [0.0, 0.2, 10.0],
        [0.2, 0.0, 10.1],
        [10.0, 10.1, 0.0],
    ])
    eps_a = np.array([0.1, 0.1, 0.1])
    rhos = np.array([
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
    ])
    roots, sinks = find_timecourse_roots_and_sinks(rhos, D_ZZ, eps_a)
    assert roots == [2]
    assert 2 not in sinks


def test_staggered_component_active_timeslice_roots():
    """A component starting at t=1 in a t=[0, 1, 2] dataset must pick its t=1 origin, not landmark 0 at t=2."""
    rng = np.random.default_rng(11)
    X_a = np.column_stack([np.linspace(0.0, 1.0, 90), rng.normal(0.0, 0.02, 90)])
    t_a = np.repeat([0.0, 1.0, 2.0], 30)

    # Reverse spatial order so index 0 of Component B sits at t=2 (x=21.0) and index 59 sits at t=1 (x=20.0)
    X_b = np.column_stack([20.0 + np.linspace(1.0, 0.0, 60), rng.normal(0.0, 0.02, 60)])
    t_b = np.concatenate([np.full(30, 2.0), np.full(30, 1.0)])

    X_ab = np.hstack([np.vstack([X_a, X_b]), rng.normal(0.0, 0.01, (150, 8))])
    t_ab = np.concatenate([t_a, t_b])

    m = Rheon(device="cpu", random_state=0).fit(X_ab, time_labels=t_ab)
    comp_b_roots = [int(r) for r in m.roots_ if r >= 90]
    assert len(comp_b_roots) == 1
    assert X_b[comp_b_roots[0] - 90, 0] < 20.3


def test_directed_cycle_velocity_prior_sign_alignment():
    """Both clockwise and counter-clockwise velocity_prior on a cycle must orient model.velocity_ consistently."""
    rng = np.random.default_rng(12)
    N = 600
    th = rng.uniform(0.0, 2.0 * np.pi, N)
    Z = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th)])
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.03, (N, 20))
    V_ccw = np.column_stack([-np.sin(th), np.cos(th)]) @ Q.T

    for sign in (+1.0, -1.0):
        V_in = sign * V_ccw
        m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V_in)
        assert m.n_cycles_ == 1
        dots = np.sum(m.velocity_ * V_in, axis=1)
        assert float(np.mean(dots)) > 0.0


def test_convergent_diamond_velocity_prior_hodge_disambiguation():
    """Velocity-supervised convergent diamond (no time_labels) must reject the spurious H^1 loop."""
    rng = np.random.default_rng(13)
    th_top = rng.uniform(0.08, np.pi - 0.08, 450)
    th_bot = rng.uniform(0.08, np.pi - 0.08, 450)
    Z = np.vstack([
        np.column_stack([-np.cos(th_top), np.sin(th_top) + rng.normal(0.0, 0.04, 450)]),
        np.column_stack([-np.cos(th_bot), -np.sin(th_bot) + rng.normal(0.0, 0.04, 450)]),
    ])
    V_z = np.vstack([
        np.column_stack([np.sin(th_top), np.cos(th_top)]),
        np.column_stack([np.sin(th_bot), -np.cos(th_bot)]),
    ])
    Q, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    X = Z @ Q.T + rng.normal(0.0, 0.03, (len(Z), 20))
    V = V_z @ Q.T
    m = Rheon(device="cpu", random_state=0).fit(X, velocity_prior=V)
    assert m.n_cycles_ == 0


def test_static_velocity_zero_and_multicomp_branch_labels_disjoint():
    """Static cells must have exact zero velocity in fit/transform, and multi-component branch_labels_ must not collide."""
    rng = np.random.default_rng(14)
    s = rng.uniform(0.0, 1.0, 400)
    br = np.where(s < 0.4, 0, rng.choice([1, 2], size=400))
    y = np.where(
        br == 0,
        rng.normal(0.0, 0.05, 400),
        np.where(br == 1, 1.5 * (s - 0.4), -1.5 * (s - 0.4)) + rng.normal(0.0, 0.05, 400),
    )
    X_y = _embed(np.column_stack([3.0 * s, y]), 20, rng, 0.03)
    pot = 1.0 - s

    X_two_y = np.vstack([X_y, X_y + 15.0])
    pot_two = np.concatenate([pot, pot])
    m_two = Rheon(device="cpu", random_state=0).fit(X_two_y, potency_prior=pot_two)
    assert m_two.n_fates_ == 4
    b0 = set(np.unique(m_two.branch_labels_[:400]).tolist()) - {0}
    b1 = set(np.unique(m_two.branch_labels_[400:]).tolist()) - {0}
    assert b0 == {1, 2}
    assert b1 == {3, 4}
    tr_two = m_two.transform(X_two_y)
    assert np.array_equal(tr_two["branch_labels"], m_two.branch_labels_)

    # Mixed trajectory + static cluster moderately close to test Nystrom tail velocity masking
    X_stat = rng.standard_normal((120, 20)) * 0.25
    X_stat[:, 0] += 3.5
    X_mix = np.vstack([X_y, X_stat])
    tl_mix = np.concatenate([np.floor(s * 3.0).clip(0, 2), rng.choice([0.0, 1.0, 2.0], 120)])
    m_mix = Rheon(device="cpu", random_state=0).fit(X_mix, time_labels=tl_mix)
    assert np.any(m_mix.is_static_)
    assert np.all(m_mix.velocity_[m_mix.is_static_] == 0.0)
    tr_mix = m_mix.transform(X_mix)
    assert np.all(tr_mix["velocity"][tr_mix["is_static"]] == 0.0)
