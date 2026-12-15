"""
Rheon: Self-Calibrating, Splicing-Free Manifold Flow, Persistent-Cohomology Cycle,
and Non-Equilibrium Cell-Fate Inference.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np

from .geometry import (
    resolve_device,
    build_mesoscopic_substrate,
    test_component_static_null,
    nystrom_stream_lift,
    _project_linear_streaming,
)
from .topology import weighted_rips_h1
from .transport import (
    sparse_local_graph,
    solve_unbalanced_wfr_timecourse,
    find_timecourse_roots_and_sinks,
    james_stein_velocity_prior,
)
from .tpt import (
    vamp_polar_and_tips,
    partition_roots_and_sinks,
    solve_tpt_and_pseudotime,
    compute_cyclic_velocity,
)
from .drivers import score_switch_genes, rank_driver_genes, shannon_transcriptional_entropy


class Rheon:
    """
    Self-calibrating first-principles trajectory, cyclic phase, velocity, and cell-fate inference.

    Unifies splicing-free snapshot manifolds, multi-timepoint longitudinal scRNA-seq (unbalanced
    Wasserstein-Fisher-Rao transport with birth/death), and optional velocity/potency priors under
    a single scale-invariant mesoscopic operator framework. Scales in O(N * M) time and O(N + M^2)
    memory on CPU and CUDA GPUs, with exact zero-drift out-of-sample transform() and conformal OOD
    calibration.

    Parameters
    ----------
    device : {'auto', 'cpu', 'cuda'}, default='auto'
        Compute device for O(N * M) landmarking and streaming Nystrom operations.
    random_state : int, default=0
        Random seed for deterministic RPCholesky sampling and Gaussian-null calibration.
    """

    def __init__(self, device: str = "auto", random_state: int = 0):
        self.device = device
        self.random_state = int(random_state)

    def fit(
        self,
        X: np.ndarray,
        time_labels: Optional[np.ndarray] = None,
        velocity_prior: Optional[np.ndarray] = None,
        potency_prior: Optional[np.ndarray] = None,
        counts=None,
        root: Optional[int | np.ndarray] = None,
    ) -> "Rheon":
        """
        Fit Rheon to a cell-by-feature or latent embedding matrix X of shape (N, D).

        Parameters
        ----------
        X : ndarray of shape (N, D)
            Cell coordinates (PCA, latent space, or continuous features).
        time_labels : ndarray of shape (N,), optional
            Discrete or continuous experimental collection timepoints.
        velocity_prior : ndarray of shape (N, D), optional
            Optional external velocity vectors (gated via James-Stein positive-part shrinkage).
        potency_prior : ndarray of shape (N,), optional
            Optional scalar potency / stemness prior (higher = earlier progenitor).
        counts : sparse or dense matrix of shape (N, G), optional
            Optional non-negative expression counts used only as a depth-invariant Shannon
            entropy orientation tie-breaker on symmetric 2-pole snapshots.
        root : int or bool ndarray of shape (N,), optional
            Optional explicit root cell index or boolean mask of root cells.
        """
        dev = resolve_device(self.device)
        self.device_ = dev
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 1:
            raise ValueError(f"Expected 2D array X with at least 4 cells and 1 feature, got shape {X.shape}.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input X must contain only finite values (no NaN or Inf).")
        N, D = X.shape
        if root is not None:
            if isinstance(root, (bool, np.bool_)):
                raise ValueError("root must be an integer cell index or boolean mask of length N, not a scalar bool.")
            if isinstance(root, (int, np.integer)):
                if int(root) < 0 or int(root) >= N:
                    raise ValueError(f"root index {int(root)} out of bounds for N={N} cells.")
            else:
                rm_raw = np.asarray(root)
                if rm_raw.dtype != np.bool_:
                    raise ValueError("Array root must be a boolean mask (dtype=bool) of shape (N,), or pass a scalar integer cell index.")
                if rm_raw.shape != (N,) or not np.any(rm_raw):
                    raise ValueError(f"root boolean mask must have shape ({N},) with at least one True entry.")
        if time_labels is not None:
            tl = np.asarray(time_labels, dtype=np.float64)
            if tl.shape != (N,) or np.any(np.isinf(tl)) or not np.any(np.isfinite(tl)):
                raise ValueError(f"time_labels must have shape ({N},) with finite values (no Inf).")
        if counts is not None and counts.shape[0] != N:
            raise ValueError(f"counts row count ({counts.shape[0]}) does not match N={N}.")
        if potency_prior is not None:
            pp = np.asarray(potency_prior, dtype=np.float64)
            if pp.shape != (N,) or not np.all(np.isfinite(pp)):
                raise ValueError(f"potency_prior must have shape ({N},) with finite values.")
        if velocity_prior is not None:
            vp_arr = np.asarray(velocity_prior, dtype=np.float64)
            if vp_arr.shape != (N, D) or not np.all(np.isfinite(vp_arr)):
                raise ValueError(f"velocity_prior must have shape ({N}, {D}) with finite values.")

        # Compute optional Shannon transcriptional entropy ONLY if raw counts passed and no explicit potency_prior
        shannon_pot = None
        if potency_prior is None and counts is not None and time_labels is None and root is None:
            shannon_pot = shannon_transcriptional_entropy(counts)

        sub = build_mesoscopic_substrate(
            X,
            seed=self.random_state,
            device=dev,
            time_labels=time_labels,
            potency_prior=potency_prior if potency_prior is not None else shannon_pot,
            velocity_prior=velocity_prior,
        )
        self.sub_ = sub
        M = sub["M"]
        Z = sub["Z"]
        D_ZZ = np.sqrt(np.maximum(sub["D2_ZZ"], 0.0))

        self.pt_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.theta_lm_ = np.full(M, np.nan, dtype=np.float64)
        self.static_lm_ = np.zeros(M, dtype=bool)
        self.growth_lm_ = np.zeros(M, dtype=np.float64)
        self.entropy_lm_ = np.zeros(M, dtype=np.float64)
        self.branch_lm_ = np.full(M, -1, dtype=int)
        self.vel_den_lm_ = np.zeros_like(Z, dtype=np.float64)
        self.P_dir_lm_ = np.zeros((M, M), dtype=np.float64)

        self.components_ = []
        self.roots_ = []
        self.terminals_ = []
        self.branchpoints_ = []
        self.branch_graph_ = []
        self.n_cycles_ = 0
        self.n_roots_ = 0
        self.n_terminals_ = 0
        self.vel_prior_weight_ = 0.0

        has_time = sub["rhos"] is not None and sub["uniq_t"] is not None
        explicit_pot_lm = sub["potency_lm"] if potency_prior is not None else None
        shannon_pot_lm = sub["potency_lm"] if (potency_prior is None and shannon_pot is not None) else None

        wfr = None
        if has_time:
            wfr = solve_unbalanced_wfr_timecourse(
                rhos=sub["rhos"],
                uniq_t=sub["uniq_t"],
                D_ZZ=D_ZZ,
                K_sym=sub["K_sym"],
                mass=sub["mass"],
                eps_a=sub["eps_a"],
                d_global=sub["d_twonn"],
            )
            self.growth_lm_ = wfr["growth_lm"]

        # Unified multi-timepoint path when T >= 2 bridges disjoint spatial slices
        if has_time and (len(sub["components"]) > 1 or wfr["is_disjoint"]):
            omega = wfr["omega"]
            if velocity_prior is not None and sub["velocity_lm"] is not None:
                w_vel, w_js = james_stein_velocity_prior(
                    Z, sub["velocity_lm"], sub["vel_den"], sub["argmax_lm"],
                    np.arange(M), sub["K_sym"], sub["eps_a"], omega_time=omega,
                )
                self.vel_prior_weight_ = w_js
                omega = omega + w_vel

            P_fwd = wfr["P_fwd"]
            eps_bar = wfr["eps_bridge"]
            Q_fwd = (P_fwd - np.eye(M)) / max(eps_bar, 1e-12)
            pi_c = sub["mass"].copy()
            K_comb = np.maximum(sub["K_sym"], wfr["Pi_total"] / (np.max(wfr["Pi_total"]) + 1e-30))
            edge_mask, edge_len, D_geo = sparse_local_graph(D_ZZ, K_comb)

            roots, sinks = find_timecourse_roots_and_sinks(wfr["rhos"], D_ZZ, sub["eps_a"])
            tpt = solve_tpt_and_pseudotime(
                Q_fwd, P_fwd, pi_c, D_geo, edge_mask, edge_len, Z, roots, sinks,
                t_mean_lm=wfr["t_mean_lm"],
            )
            self.pt_lm_ = tpt["pseudotime"]
            self.fate_lm_ = tpt["fate_probs"]
            self.entropy_lm_ = tpt["fate_entropy"]
            self.branch_lm_ = tpt["branch_lm"]
            self.vel_den_lm_ = tpt["velocity_den"]
            self.P_dir_lm_ = tpt["P_dir"]
            self.roots_ = [int(sub["lm_idx"][r]) for r in roots]
            self.terminals_ = [int(sub["lm_idx"][s]) for s in sinks]
            self.branchpoints_ = [int(sub["lm_idx"][b]) for b in tpt["branchpoints"]]
            self.n_roots_ = len(roots)
            self.n_terminals_ = len(sinks)
            for k in range(len(sinks)):
                self.branch_graph_.append({"component": 0, "source": "root", "target": f"terminal_{k}", "kind": "directed"})
            self.components_.append({
                "cid": 0, "regime": "timecourse", "is_static": False,
                "n_cycles": 0, "n_roots": len(roots), "n_terminals": len(sinks),
                "orientation_identifiable": True,
            })
            self._finalize_cell_outputs()
            return self

        # Per-component canonical pipeline
        fate_cols_list = []
        branch_offset = 0

        for comp in sub["components"]:
            lm_c = comp["lm_idx"]
            cell_c = comp["cell_idx"]
            Mc = comp["M_c"]
            Zc = comp["Z_c"]
            Dc = np.sqrt(np.maximum(comp["D2_c"], 0.0))

            h1 = weighted_rips_h1(Zc, Dc, comp["eps_c"], comp["d_c"], seed=self.random_state + comp["cid"], adj_local=comp.get("adj_local_c"))

            comp_has_flux = False
            omega_c = None
            t_mean_c = None
            J_wfr_c = None
            if has_time:
                t_mean_c = wfr["t_mean_lm"][lm_c]
                if np.ptp(t_mean_c) > 1e-6:
                    comp_has_flux = True
                    omega_c = wfr["omega"][np.ix_(lm_c, lm_c)]
                    J_wfr_c = wfr["J_wfr"][np.ix_(lm_c, lm_c)]

            if velocity_prior is not None and sub["velocity_lm"] is not None:
                w_vel, w_js = james_stein_velocity_prior(
                    Zc, sub["velocity_lm"][lm_c], sub["vel_den"][cell_c],
                    sub["argmax_lm"][cell_c], lm_c, comp["K_c"], comp["eps_c"], omega_time=omega_c,
                )
                self.vel_prior_weight_ = max(self.vel_prior_weight_, w_js)
                if w_js > 0.05:
                    comp_has_flux = True
                    omega_c = w_vel if omega_c is None else (omega_c + w_vel)

            if len(cell_c) > 16384:
                _rng_st = np.random.default_rng(self.random_state + comp["cid"])
                _X_st = X[_rng_st.choice(cell_c, size=16384, replace=False)]
            else:
                _X_st = X[cell_c]
            has_explicit_root_c = False
            if root is not None:
                if isinstance(root, (int, np.integer)):
                    has_explicit_root_c = bool(np.any(cell_c == int(root)))
                else:
                    rm_bool = np.asarray(root, dtype=bool)
                    has_explicit_root_c = bool(np.any(rm_bool[cell_c]))

            # If the component has no signal subspace (op_one is None / rank-0 pure noise), it MUST abstain cleanly
            # even when an explicit root= is supplied (preventing NoneType crashes on pure-noise/constant inputs).
            if comp["op_one"] is None:
                st = {"is_static": True, "reason": "mp_isotropic_noise", "delta_bic": -10.0}
            else:
                st = test_component_static_null(
                    _X_st, comp,
                    has_significant_h1=(h1["n_cycles"] > 0),
                    has_significant_flux=(comp_has_flux or has_explicit_root_c),
                    seed=self.random_state + comp["cid"],
                )
            if st["is_static"]:
                self.static_lm_[lm_c] = True
                self.components_.append({
                    "cid": comp["cid"], "regime": "static", "is_static": True,
                    "n_cycles": 0, "n_roots": 0, "n_terminals": 0,
                    "delta_bic": st["delta_bic"],
                })
                continue

            edge_mask_c, edge_len_c, D_geo_c = sparse_local_graph(
                Dc, comp["K_c"], adj_local=comp.get("adj_local_c"),
            )
            op_one = comp["op_one"]
            P_c, pi_c, Q_c = op_one["P"], op_one["pi"], op_one["Q"]

            if has_time and comp_has_flux:
                P_fwd_c = wfr["P_fwd"][np.ix_(lm_c, lm_c)]
                P_fwd_c /= np.maximum(P_fwd_c.sum(axis=1, keepdims=True), 1e-30)
                P_c = 0.5 * P_fwd_c + 0.5 * (P_c * np.exp(np.clip(0.5 * omega_c, -6.0, 6.0)))
                P_c /= np.maximum(P_c.sum(axis=1, keepdims=True), 1e-30)
                pi_c = comp["mass_c"].copy()
                Q_c = (P_c - np.eye(Mc)) / max(comp["eps_bar"], 1e-12)
            elif omega_c is not None:
                P_tilt = P_c * np.exp(np.clip(0.5 * omega_c, -6.0, 6.0))
                P_tilt /= np.maximum(P_tilt.sum(axis=1, keepdims=True), 1e-30)
                pi_t = pi_c.copy()
                for _ in range(50):
                    pi_t = pi_t @ P_tilt
                    pi_t /= (pi_t.sum() + 1e-30)
                P_c, pi_c = P_tilt, pi_t
                Q_c = (P_c - np.eye(Mc)) / max(comp["eps_bar"], 1e-12)

            has_h1 = h1["n_cycles"] > 0
            core_mask = h1["cycle_core_mask"]
            is_convergent_diamond = False
            if has_h1 and J_wfr_c is not None:
                ac0 = h1["cocycles"][0]
                eu, ev = ac0["sub_idx"][ac0["edges_u"]], ac0["sub_idx"][ac0["edges_v"]]
                circ = abs(float(np.sum(J_wfr_c[eu, ev] * ac0["eta_e"])))
                norm_j = float(np.sum(np.abs(J_wfr_c[eu, ev]) * np.abs(ac0["eta_e"]))) + 1e-12
                if circ / norm_j < 0.25:
                    is_convergent_diamond = True
                    has_h1 = False
                    core_mask = np.zeros(Mc, dtype=bool)

            vp = vamp_polar_and_tips(
                P_c, pi_c, op_one, D_geo_c, comp["K_c"], Zc, comp["eps_c"], has_h1, core_mask,
                adj_local=comp.get("adj_local_c"), edge_mask=edge_mask_c, edge_len=edge_len_c,
            )

            # Pure periodic cycle
            core_frac = float(core_mask.mean()) if has_h1 else 0.0
            if has_h1 and (core_frac >= 0.90 or len(vp["tips"]) == 0):
                self.theta_lm_[lm_c] = h1["theta"]
                self.branch_lm_[lm_c] = branch_offset
                v_cyc, P_cyc = compute_cyclic_velocity(Zc, h1["theta"], edge_mask_c, edge_len_c, comp["K_c"])
                self.vel_den_lm_[lm_c] = v_cyc
                self.P_dir_lm_[np.ix_(lm_c, lm_c)] = P_cyc
                self.n_cycles_ += h1["n_cycles"]
                branch_offset += 1
                self.branch_graph_.append({"component": comp["cid"], "source": "cycle", "target": "cycle", "kind": "cyclic"})
                self.components_.append({
                    "cid": comp["cid"], "regime": "cyclic", "is_static": False,
                    "n_cycles": h1["n_cycles"], "n_roots": 0, "n_terminals": 0,
                    "h1_ratio": round(h1["max_ratio"], 2),
                })
                continue

            # Resolve explicit root inside this component if provided
            explicit_root_lm = None
            if root is not None:
                if isinstance(root, (int, np.integer)):
                    r_idx = int(root)
                    if comp["cid"] == int(sub["comp_cell"][r_idx]):
                        # Map cell's argmax landmark to local index
                        g_lm = int(sub["argmax_lm"][r_idx])
                        pos = np.where(lm_c == g_lm)[0]
                        if len(pos) > 0:
                            explicit_root_lm = int(pos[0])
                else:
                    rmask_all = np.asarray(root, dtype=bool)
                    rm_c = rmask_all[cell_c]
                    if rm_c.sum() >= 1:
                        # Majority landmark of root cells inside this component
                        r_lms = sub["argmax_lm"][cell_c[rm_c]]
                        vals, cnts = np.unique(r_lms, return_counts=True)
                        for g_lm in vals[np.argsort(cnts)[::-1]]:
                            pos = np.where(lm_c == g_lm)[0]
                            if len(pos) > 0:
                                explicit_root_lm = int(pos[0])
                                break

            def _exclude_root_tips(r_lm: int) -> list[int]:
                # Exclude only tips within the root's own local neighborhood (3x Berry-Harlim diffusion scale)
                kept = [
                    t for t in vp["tips"]
                    if D_geo_c[t, r_lm] >= 3.5 * np.sqrt(comp["eps_c"][t] + comp["eps_c"][r_lm])
                ]
                return kept if kept else [int(np.argmax(D_geo_c[r_lm]))]

            if explicit_root_lm is not None and not has_h1:
                roots = [explicit_root_lm]
                sinks = _exclude_root_tips(explicit_root_lm)
                orient_ok = True
            elif has_time and comp_has_flux and not has_h1:
                rhos_c = wfr["rhos"][:, lm_c]
                rhos_c = rhos_c / np.maximum(rhos_c.sum(axis=1, keepdims=True), 1e-15)
                roots, sinks = find_timecourse_roots_and_sinks(rhos_c, Dc, comp["eps_c"])
                orient_ok = True
            else:
                pot_c = None if explicit_pot_lm is None else explicit_pot_lm[lm_c]
                if pot_c is None and omega_c is None and not has_h1 and (len(vp["tips"]) >= 3 or comp["d_c"] > 2.5):
                    # Unlabeled multi-dimensional developmental manifold: exact 1-step Coifman-Lafon
                    # diffusion-tensor rank origin argmax_a exp(H_vN(Gamma(z, z)_a))!
                    hub = vp["tensor_origin"]
                    roots = [hub]
                    sinks = _exclude_root_tips(hub)
                    orient_ok = False
                else:
                    # Use optional Shannon transcriptional entropy tie-breaker on symmetric 2-pole snapshots
                    tie_pot = pot_c if pot_c is not None else (None if shannon_pot_lm is None else shannon_pot_lm[lm_c])
                    roots, sinks, orient_ok = partition_roots_and_sinks(
                        vp["tips"], D_geo_c, op_one["P"], has_h1, core_mask,
                        t_mean_lm=t_mean_c, potency_lm=tie_pot, omega_ext=omega_c,
                    )

            tpt = solve_tpt_and_pseudotime(
                Q_c, P_c, pi_c, D_geo_c, edge_mask_c, edge_len_c, Zc, roots, sinks,
                t_mean_lm=t_mean_c,
            )
            self.pt_lm_[lm_c] = tpt["pseudotime"]
            self.entropy_lm_[lm_c] = tpt["fate_entropy"]
            self.branch_lm_[lm_c] = tpt["branch_lm"] + branch_offset
            self.vel_den_lm_[lm_c] = tpt["velocity_den"]
            self.P_dir_lm_[np.ix_(lm_c, lm_c)] = tpt["P_dir"]

            if has_h1:
                self.theta_lm_[lm_c[core_mask]] = h1["theta"][core_mask]
                v_cyc, P_cyc = compute_cyclic_velocity(Zc, h1["theta"], edge_mask_c, edge_len_c, comp["K_c"])
                self.vel_den_lm_[lm_c[core_mask]] = v_cyc[core_mask]
                self.P_dir_lm_[np.ix_(lm_c[core_mask], lm_c)] = P_cyc[core_mask]
                self.n_cycles_ += h1["n_cycles"]

            self.roots_.extend([int(sub["lm_idx"][lm_c[r]]) for r in (roots[:1] if has_h1 else roots)])
            self.terminals_.extend([int(sub["lm_idx"][lm_c[s]]) for s in sinks])
            self.branchpoints_.extend([int(sub["lm_idx"][lm_c[b]]) for b in tpt["branchpoints"]])
            self.n_roots_ += (1 if has_h1 else len(roots))
            self.n_terminals_ += len(sinks)

            for k in range(tpt["fate_probs"].shape[1]):
                col = np.zeros(M, dtype=np.float64)
                col[lm_c] = tpt["fate_probs"][:, k]
                fate_cols_list.append(col)
                self.branch_graph_.append({
                    "component": comp["cid"],
                    "source": "cycle_core" if has_h1 else "root",
                    "target": f"terminal_{len(fate_cols_list) - 1}",
                    "kind": "cycle_to_branch" if has_h1 else "directed",
                })
            branch_offset += len(sinks) + 1

            regime_name = (
                "cycle_to_branch" if has_h1
                else ("acyclic_diamond" if is_convergent_diamond
                      else ("timecourse" if comp_has_flux else "acyclic"))
            )
            self.components_.append({
                "cid": comp["cid"], "regime": regime_name, "is_static": False,
                "n_cycles": h1["n_cycles"] if has_h1 else 0,
                "n_roots": (1 if has_h1 else len(roots)),
                "n_terminals": len(sinks),
                "orientation_identifiable": orient_ok,
                "h1_ratio": round(h1["max_ratio"], 2),
            })

        self.fate_lm_ = np.column_stack(fate_cols_list) if fate_cols_list else np.zeros((M, 0), dtype=np.float64)
        self._finalize_cell_outputs()
        return self

    def _finalize_cell_outputs(self) -> None:
        sub = self.sub_
        # Map landmark velocity from denoised space back to ambient D-dim space: V_amb = V_den @ V_r^T
        gd = sub["gd"]
        self.vel_amb_lm_ = (self.vel_den_lm_ * gd["rms_scale"]) @ gd["V_r"].T  # (M, D)

        lifted, _ = nystrom_stream_lift(
            sub["X_den"], sub["Z"], sub["eps_a"],
            scalars={
                "pseudotime": self.pt_lm_,
                "fate_entropy": self.entropy_lm_,
                "growth_rate": self.growth_lm_,
                "is_static_prob": self.static_lm_.astype(np.float64),
            },
            angles={"cyclic_phase": self.theta_lm_},
            matrices={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_amb_lm_,
            },
            device=self.device_,
        )
        self.pseudotime_ = lifted["pseudotime"]
        self.cyclic_phase_ = lifted["cyclic_phase"]
        self.fate_probs_ = lifted["fate_probs"]
        self.fate_entropy_ = lifted["fate_entropy"]
        self.growth_rate_ = lifted["growth_rate"]
        self.velocity_ = lifted["velocity"]
        self.is_static_ = lifted["is_static_prob"] > 0.5
        self.branch_labels_ = self.branch_lm_[sub["argmax_lm"]]
        self.branch_labels_[self.is_static_] = -1
        self.abstained_ = bool(np.all(self.is_static_))
        self.z_norm_sorted_ = np.sort(sub["Z_norm"])

    def transform(self, X_new: np.ndarray) -> dict:
        """
        Zero-drift O(N_new * M) out-of-sample inference without refitting or altering reference state.

        Returns a dictionary with keys:
        'pseudotime', 'cyclic_phase', 'fate_probs', 'fate_entropy', 'growth_rate',
        'velocity', 'branch_labels', 'is_static', and finite-sample conformal 'p_id'.
        """
        if not hasattr(self, "sub_"):
            raise RuntimeError("Rheon model must be fitted before calling transform().")
        import scipy.sparse as sp
        if sp.issparse(X_new):
            X_new = X_new.toarray()
        X_new = np.asarray(X_new)
        if X_new.ndim != 2 or X_new.shape[1] != self.sub_["D"]:
            raise ValueError(f"Expected X_new of shape (N_new, {self.sub_['D']}), got {X_new.shape}.")
        if not np.all(np.isfinite(X_new)):
            raise ValueError("Input X_new must contain only finite values (no NaN or Inf).")
        gd = self.sub_["gd"]
        proj = gd["V_r"] * (gd["shrink"] / gd["rms_scale"])[None, :]
        X_den_new = _project_linear_streaming(X_new, gd["mean"], proj, device=self.device_)

        lifted, Z_norm_new = nystrom_stream_lift(
            X_den_new, self.sub_["Z"], self.sub_["eps_a"],
            scalars={
                "pseudotime": self.pt_lm_,
                "fate_entropy": self.entropy_lm_,
                "growth_rate": self.growth_lm_,
                "is_static_prob": self.static_lm_.astype(np.float64),
            },
            angles={"cyclic_phase": self.theta_lm_},
            matrices={
                "fate_probs": self.fate_lm_,
                "velocity": self.vel_amb_lm_,
            },
            device=self.device_,
        )
        # Assign branch labels via exact same bandwidth-weighted Nystrom argmax as fit()
        Z = self.sub_["Z"]
        z_n2 = np.sum(Z * Z, axis=1)
        inv_4e = 1.0 / (4.0 * self.sub_["eps_a"])
        br_new = np.empty(len(X_new), dtype=int)
        chunk = 32768
        for s0 in range(0, len(X_new), chunk):
            s1 = min(len(X_new), s0 + chunk)
            xb = X_den_new[s0:s1].astype(np.float64, copy=False)
            d2 = np.maximum(np.sum(xb * xb, axis=1, keepdims=True) + z_n2[None, :] - 2.0 * (xb @ Z.T), 0.0)
            br_new[s0:s1] = self.branch_lm_[np.argmax(-d2 * inv_4e[None, :], axis=1)]

        is_st = lifted["is_static_prob"] > 0.5
        br_new[is_st] = -1
        ranks = np.searchsorted(self.z_norm_sorted_, Z_norm_new, side="right")
        p_id = (1.0 + ranks) / (self.sub_["N"] + 1.0)
        return {
            "pseudotime": lifted["pseudotime"],
            "cyclic_phase": lifted["cyclic_phase"],
            "fate_probs": lifted["fate_probs"],
            "fate_entropy": lifted["fate_entropy"],
            "growth_rate": lifted["growth_rate"],
            "velocity": lifted["velocity"],
            "branch_labels": br_new,
            "is_static": is_st,
            "p_id": p_id,
        }

    def driver_genes(
        self,
        expr,
        gene_names: Optional[Sequence[str]] = None,
        top_n: int = 20,
    ) -> dict:
        """
        Identify bifurcation-switch driver genes orthogonal to generic pseudotime progression.
        Returns {'scores': (G, K) ndarray, 'top_genes': {fate_k: [(gene, score), ...]}}.
        """
        if not hasattr(self, "sub_"):
            raise RuntimeError("Rheon model must be fitted before calling driver_genes().")
        scores = score_switch_genes(expr, self.sub_["argmax_lm"], self.pt_lm_, self.fate_lm_)
        return {
            "scores": scores,
            "top_genes": rank_driver_genes(scores, gene_names=gene_names, top_n=top_n),
        }

    def summary(self) -> dict:
        """Return a concise JSON-serializable summary of discovered topology and regimes."""
        return {
            "n_cells": int(self.sub_["N"]),
            "n_landmarks": int(self.sub_["M"]),
            "signal_rank_gd": int(self.sub_["gd"]["r_gd"]),
            "intrinsic_dim": round(float(self.sub_["d_twonn"]), 3),
            "abstained": bool(self.abstained_),
            "n_components": len(self.components_),
            "n_cycles": int(self.n_cycles_),
            "n_roots": int(self.n_roots_),
            "n_terminals": int(self.n_terminals_),
            "components": self.components_,
        }
