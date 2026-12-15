# Rheon

**Scale-invariant, splicing-free manifold flow, persistent-cohomology cycle, and non-equilibrium cell-fate inference at million-cell scale.**

Rheon (*Greek: rheo, "to flow"*) unifies snapshot manifolds, longitudinal multi-timepoint experiments with differential proliferation and apoptosis, and optional directional priors under a single mesoscopic operator framework.

---

## Why Existing Trajectory Methods Break

1. **Splicing-kinetics fragility (`scVelo`):** Constant-rate splicing ODEs point backwards or collapse when transcriptional kinetics vary across lineages (e.g., dentate gyrus neurogenesis and human bone marrow hematopoiesis) and cannot run on chromatin, spatial, protein, or latent embeddings without intron counts.
2. **Tree bias & asymmetric-arm distortion (`Palantir`, `DPT`, `Monocle3`, `Slingshot`):** Reversible diffusion and tree-skeleton methods shatter on periodic cell cycles ($H^1 \neq 0$), cycle-to-branch exits, and multi-root convergent lineages, suffer severe arm-length resistance bias on asymmetric bifurcations, and fabricate trajectories on static Gaussian clouds.
3. **Regime fragmentation & dense scaling (`Waddington-OT`, `CellRank`):** Snapshot manifolds, unbalanced longitudinal time courses, and external priors live in separate tools with dense spectral solves that stall past $\sim 10^5$ cells and lack zero-drift out-of-sample `transform()`.

---

## Mathematical Architecture

Rheon operates directly on any `(N, D)` continuous representation (PCA, latent embeddings, multimodal coordinates) in $O(NM)$ time and $O(N + M^2)$ memory:

1. **Scale-Invariant Canonical Mesoscopic Geometry:**
   - **Internal RMS Normalization & Constant Guard:** Centers and rescales `X` by its root-mean-square radius internally so every geometric stage is strictly invariant to coordinate scaling ($10^{-6}\times$ to $10^{6}\times$, with `velocity_` rescaled equivariantly) while immediately abstaining on constant/degenerate inputs.
   - **Gavish–Donoho (2014/2017) Singular-Value Shrinkage:** Separates signal subspace from isotropic Marchenko–Pastur bulk noise using the published cubic approximation $\omega(\beta)$ and Frobenius-optimal shrinker.
   - **Self-Stopping Block RPCholesky:** Covers the manifold with $M \ll N$ landmarks (seeded on both CPU and CUDA for exact determinism), stopping when the Nyström trace residual and marginal effective degrees of freedom saturate above the noise floor (with a documented computational ceiling of `1,200` landmarks).
   - **First-Mesoscopic-Peak Berry–Harlim (2016) Bandwidths:** Estimates per-landmark local scale $\varepsilon_a^*$ with 1-hop log-harmonic smoothing and defines local tangent balls via the exact $\chi^2_d$ concentration radius $r^2_a = 2(\hat d_a + \sqrt{2\hat d_a})\varepsilon_a^*$.
   - **Lazy Coifman–Lafon ($\alpha = 1$) Operator:** Cancels sampling density variation to construct the unbiased mesoscopic Laplace–Beltrami generator $Q^{(0)}$.
2. **Calibrated Static-Cloud Abstention:** Each connected component is tested against a multivariate Gaussian null on its whitened signal coordinates (combining Jarque–Bera marginal moments, radial $\chi^2_r$ variance, and TWO-NN intrinsic-dimension deficit); when null evidence wins, Rheon explicitly abstains (`is_static=True`, zero velocity, `NaN` pseudotime).
3. **Multi-Scale Weighted-Rips / DTM Persistent $H^1$ Cohomology:** Vertex births $b(a) = \sqrt{\varepsilon_a^*}\max(1, (q_{\text{med}}/q_a)^{1/\hat d})$ make cycle detection immune to interior outlier bridges while rejecting flat 2-D sheets and disks against a matched Gaussian complex built with the identical DTM birth rule. Metric-weighted Hodge smoothing recovers arc-length circular coordinates $\theta \in [0, 2\pi)$, separating cycling 2-cores from exiting differentiation branches and exporting tangential flow on cyclic rings.
4. **Unified Entropic Unbalanced Transport & Prior Gating:** When experimental `time_labels` ($T \ge 2$) are present, log-domain stabilized KL-relaxed quadratic Sinkhorn with mesh-invariant **Liero–Mielke–Savaré** relaxation scale $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$ bridges both continuous manifolds and disjoint temporal leaps, recovers differential proliferation/apoptosis growth rates $g(x)$, and separates convergent diamonds ($\langle J, \eta\rangle \approx 0$) from true periodic cycles. Optional `velocity_prior` inputs are gated by $\cos^2$ alignment against temporal transport when `time_labels` are present (automatically rejecting inverted multi-rate velocity, $w = 0$) or by within-landmark James–Stein SNR shrinkage on unlabeled snapshots.
5. **Coherent-Rank Tips, Gromov-Product Committed Cores & Hodge Arc-Length:**
   - **VAMP-2 / Froyland SVD** sets coherent slow rank $r^*$; the balanced multi-scale Green's function diagonal $L^+_{aa}$ isolates reflecting boundary tips (with spherical-shell saddle rejection $\beta_0 \le 2$) and the central multipotent hub ($\arg\min_a L^+_{aa}$).
   - **Arm-length-invariant Gromov-Product committed cores** ($\delta_{\text{branch}}(a, k) = (a \mid s_k)_A - \max_{j \neq k}(a \mid s_j)_A \ge \frac{1}{2}\min_j \text{reach}_j$) place absorbing boundaries at equal post-saddle depth across unequal branches, eliminating asymmetric-arm resistance bias in exact $M$-matrix forward committors $q_k^+ \in [0, 1]$ and fate entropy $H(x) = -\sum_k q_k^+\ln q_k^+$.
   - **Hodge-integrated arc-length** ($d_0^* d_0 \Phi = d_0^*(\operatorname{sign}(\Delta)\odot \ell)$) integrates reactive current on time courses and outward geodesic flow on snapshots into $O(L)$-linear metric pseudotime and a splicing-free drift field $\mathbf{v}(x)$.
6. **Pseudotime-Orthogonal Bifurcation-Switch Driver Genes:** Silverman-bandwidth Nadaraya–Watson regression subtracts nonlinear pseudotime trends ($g - \mathbb{E}[g\mid\Phi]$), weighted by $(4 q_k^+(1-q_k^+))^2$ to isolate early saddle switch genes while suppressing generic maturation genes and late terminal markers.
7. **Zero-Drift Online `transform(X_new)`:** Streaming Nyström pushforward predicts pseudotime, cyclic phase, fate probabilities, velocity, consistent bandwidth-weighted `branch_labels`, and conformal in-distribution $p$-values $p_{\text{ID}}(x_{\text{new}})$ without refitting or altering the reference manifold.

---

## Visual Highlights

### 1. Universal Topological Generality, Unbiased Fates & Switch Drivers
![Universal Topologies and Fates](https://raw.githubusercontent.com/openevidence/rheon/main/docs/figures/fig1_topology_and_fates.png)

### 2. Splicing-Free Real Biological Atlases & Blind Holdout Generalization
![Real Biological Atlases](https://raw.githubusercontent.com/openevidence/rheon/main/docs/figures/fig2_biological_atlases.png)

### 3. Million-Cell GPU/CPU Scaling, Zero-Drift `transform()`, and Calibration
![Scaling and Calibration](https://raw.githubusercontent.com/openevidence/rheon/main/docs/figures/fig3_scaling_and_abstention.png)

---

## Quick Start

```python
import numpy as np
from rheon import Rheon, embed_anndata

# 1. Pure NumPy / latent-space API (PCA, ATAC, spatial, protein, or multimodal embeddings)
model = Rheon(device="auto")  # auto-uses CUDA GPU when available, else vectorized CPU
model.fit(X_pca, root=root_idx)  # or time_labels=t, potency_prior=pot, velocity_prior=V, or fully unrooted

pseudotime = model.pseudotime_         # (N,) O(L) linear metric pseudotime (NaN on static/pure cycles)
phase = model.cyclic_phase_            # (N,) circular phase in [0, 2*pi) on cyclic cores
fates = model.fate_probs_              # (N, K) exact M-matrix TPT fate probabilities
entropy = model.fate_entropy_          # (N,) fate uncertainty peaking at bifurcation saddles
velocity = model.velocity_             # (N, D) splicing-free manifold drift vector field
is_static = model.is_static_           # (N,) calibrated static-cloud abstention mask

# Exact zero-drift out-of-sample inference + conformal in-distribution p-value
pred = model.transform(X_unseen)
p_in_dist = pred["p_id"]

# Bifurcation-switch driver genes (orthogonal to generic pseudotime & late markers)
drivers = model.driver_genes(expr_matrix, gene_names=var_names, top_n=20)

# 2. Drop-in AnnData API
adata, model = embed_anndata(
    adata,
    use_rep="X_pca",
    time_key=None,          # set to obs column for longitudinal multi-timepoint scRNA-seq
    embedding_key="X_umap", # writes distortion-free adata.obsm["rheon_velocity_umap"]
)
```

---

## Benchmark Summary

All numbers below are freshly verified against the shipped `rheon` v0.1.0 codebase, with every input mode (`unsupervised`, `given root`, `time_labels`, `potency_prior`) explicitly disclosed and **zero circular scoring** (time-labelled runs are never evaluated against their own input labels).

### Synthetic 19-Scenario Stress Suite
| Scenario | Rheon Input Mode | Scanpy DPT (given root) | Palantir (given root) | **Rheon** |
|---|---|---:|---:|---:|
| Static: Isotropic 50D Gaussian | unsupervised | 0% abstained | 0% abstained | **100% abstained** (`v = 0`) |
| Static: 10:1 Stretched 50D Ellipsoid | unsupervised | 0% abstained | 0% abstained | **100% abstained** (`v = 0`) |
| Static: 5 Disconnected Clusters | unsupervised | 0% abstained | crash (inf) | **100% abstained** (`v = 0`) |
| Static: Flat 2-D Disk (`Cycles / Abstain`) | unsupervised | `0 cyc / no` | `0 cyc / no` | **`0 cyc / no`** (`6` end pts; see Limitations) |
| Y-Bifurcation (`Spearman / Fate Corr`) | given root | `0.992 / —` | `0.998 / 0.000` | **`0.997 / 0.901`** (`2` terms) |
| 5:1 Asymmetric Y (`Spearman / Trunk Bias`) | given root | `0.445 / —` | `0.999 / 0.338` | **`0.999 / 0.002`** (141× lower bias!) |
| Convergent Y `{R1, R2} -> T` (`Spearman`) | potency prior* | `0.184` | `0.272` | **`0.998`** (`2 roots, 1 term`) |
| Convergent Diamond (`Spearman / Cycles`) | time labels | `0.972 / 0` | `0.996 / 0` | **`0.999 / 0`** (loop vs cycle solved) |
| Pure Cycle $S^1$ (`Circular Corr`) | unsupervised | `0.094` | `0.357` | **`0.883`** (`1 cyc, 0 terms`) |
| 4:1 Elliptical Cycle (`Circular Corr`) | unsupervised | `0.136` | `0.459` | **`0.968`** (`1 cyc, 0 terms`) |
| Cycle-to-Y-Branch (`Spearman / Fate`) | unsupervised | `-0.332 / —` | `0.972 / 0.000` | **`0.973 / 0.896`** (`1 cyc, 2 terms`) |
| 2-D Sheet w/ Sparse Dip (`Spearman / Cyc`) | given root | `0.973 / 0` | `0.963 / 0` | **`0.968 / 0`** *(unrooted: `0.24`)* |
| Annulus + 6 Outlier Bridge Cells (`Circ / Cyc`) | unsupervised | `0.621 / 0` | `0.091 / 0` | **`0.945 / 1`** (outlier-immune!) |
| Unbalanced 10× Prolif/Apoptosis (`ρ / Fate / g`) | time labels | `0.904 / — / —` | `0.978 / NaN / —` | **`0.981 / 0.898 / +0.667`** |
| Disjoint-Support Leap (`Spearman / Fate`) | time labels | `0.225 / —` | `0.345 / 0.224` | **`0.915 / 0.992`** |
| Disconnected Mixed + Static (`TPR / FPR / ρ`) | potency prior* | `0% / 0% / 0.992` | `0% / 0% / 0.460` | **`100% / 0% / 0.830`** (`2 roots, 3 terms`) |
| Inverted Velocity Prior (`Spearman / w`) | time + vel | `0.993` *(ignores vel)* | `0.999` *(ignores vel)* | **`0.992 / w = 0.000`** (rejected) |
| Rare Stem 20k (`0.1%` stem, `ρ / OOD AUROC`) | given root | `—` | `—` | **`0.997 / 1.000`** (`self diff = 0.0`) |
| Switch Driver Genes (`AUROC / AP`) | given root | N/A | N/A | **`1.000 / 1.000`** (10/10 top-10!) |

*\*A single root cell cannot specify multiple disconnected or convergent origins, so Convergent Y and Disconnected Mixed use `potency_prior`.*

### Real Public Biological Atlases & Strictly Blind Holdouts (Non-Circular Evaluation)
| Dataset (Public) | Split | DPT (given root) | Palantir (given root) | scVelo (with introns) | Rheon (no root) | **Rheon (given root)** | **Rheon (`time_labels`, indep. stage)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pancreas** (3.7k) | Dev | `0.930` | `0.951` (1 term) | `0.945` | `-0.904`* | **`0.947`** (2 terms) | — |
| **Gastrulation Erythroid** (9.8k) | Dev | `0.949` (`d=0.848`) | `0.954` (`d=0.843`) | `0.928` (`d=0.795`) | `-0.963`* | **`0.962`** (`d=0.822`) | **`0.956`** *(indep. celltype)* |
| **Dentate Gyrus** (2.9k, P12/P35) | Dev | `0.767` (`d=0.463`) | `0.649` (`d=0.508`) | `-0.383` *(inverted)* | `-0.164` | **`0.680`** (`d=0.504`) | **`0.738`** *(indep. 5-stage)* |
| **Human Bone Marrow** (5.8k) | Dev | `0.851` | `0.865` | `0.233` *(collapses)* | **`0.736`** (`0.774` ref) | **`0.847`** (`0.872` ref) | — |
| **Paul15 Hematopoiesis** (2.7k) | Dev | `0.577` | `0.512` | N/A (no introns) | `0.191` | **`0.518`** | — |
| **Hydra Whole-Animal** (22.7k) | Dev | `0.283` | `0.209` (1 term) | N/A (PCA-50 only) | **`0.598`** | **`0.705`** (9 terms) | — |
| **Moignard15** (3.9k, 42 genes) | **Blind** | `0.010` | `0.065` | N/A | `0.085` | **`0.130`** *(0.12–0.45 by PS root)* | LOTO HF: overlaps 4SG |
| **Mouse Gastrulation E7.5** (7.2k) | **Blind** | `0.504` | `0.529` (2 terms) | — | `0.224` | **`0.523`** (3 terms) | — |
| **Mouse Gastrulation Full** (89.3k) | **Blind** | `0.528` (`d`, 7.1 s) | not run | — | — | **`0.543`** (`d`, 27.9 s, `546ms` tr-5k) | **LOTO E7.5:** `0.39 < 1.01 < 1.51` ✓ |

*\*On unoriented 2-pole linear/curved manifolds (`Pancreas`, `Erythroid`) without root or timepoints, geometry is time-reversal symmetric (`|ρ| = 0.90–0.96`, sign unidentifiable). On `Gastrulation Full (89.3k)` Leave-One-Timepoint-Out (LOTO), fitting with E7.5 completely held out and calling `transform(X_E7.5)` places held-out E7.5 cleanly between E6.5–7.0 (`median 0.390`) and E8.0–8.5 (`median 1.513`) at `median 1.013`.*

### Mega-Scale Speed & Memory ($D = 50$, Single `root=` Only — Zero Continuous Prior)

*GPU timings measured on an idle NVIDIA H100 80GB (`2.97 s` fit / `75 ms` transform at 1M cells; under shared-GPU contention, independent reruns measured `4.4–6.8 s` fit and `122–216 ms` transform).*
| Cells $N$ | Landmarks $M$ | H100 GPU `fit()` | H100 `transform(10k)` | Peak VRAM | CPU `fit()` | `Spearman` | `transform(X)` max diff | `OOD AUROC` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | `734–736` | `2.81 s` | `113.6 ms` | `0.30 GB` | `3.10 s` | `0.9984` | `0.0` (CPU) / `1.8e-6` (GPU) | `1.0000` |
| `50,000` | `736` | `2.49 s` | `89.1 ms` | `0.85 GB` | `7.73 s` | `0.9985` | `0.0` (CPU) / `2.5e-6` (GPU) | `1.0000` |
| `200,000` | `736` | `2.49 s` | `95.6 ms` | `1.05 GB` | `23.18 s` | `0.9984` | `4.0e-7` (CPU) / `2.6e-6` (GPU) | `1.0000` |
| **`1,000,000`** | **`736`** | **`2.97 s`** | **`75.0 ms`** | **`5.15 GB`** | **`111.6 s`** | **`0.9984`** | **`4.6e-7` (CPU) / `2.1e-6` (GPU)** | **`1.0000`** |

---

## Constant & Guardrail Audit

Rheon separates its **canonical data-driven invariants** cleanly from its **explicit engineering caps and numerical stabilizers**:

### 1. Canonical Data-Driven Invariants
| Mechanism | Rule | Mathematical Basis |
|---|---|---|
| Scale invariance | Internal RMS normalization `(X - mean) / rms` | Exact $X \mapsto cX$ invariance |
| Signal subspace | Gavish–Donoho (2014/2017) $\omega(\beta)$ + Frobenius shrinker | Marchenko–Pastur bulk edge |
| Intrinsic dimension $\hat d$ | TWO-NN Pareto MLE $[\operatorname{mean}\ln(r_2/r_1)]^{-1}$ | Exact nearest-neighbor ratio law |
| Local bandwidth $\varepsilon_a^*$ | First-mesoscopic-peak Berry–Harlim + 1-hop log-harmonic smooth | Exact Gaussian scaling $\mathbb{E}[d^2] = 2\hat d\varepsilon$ |
| Local tangent ball | $r^2_a = 2(\hat d_a + \sqrt{2\hat d_a})\varepsilon_a^*$ | $\chi^2_d$ mean + 1 std concentration |
| Unbalanced transport $\delta_*$ | Liero–Mielke–Savaré $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$ | Spectral transport-vs-growth length |
| Absorbing terminal cores | Gromov-Product post-saddle depth $\ge \frac{1}{2}\min_j \text{reach}_j$ | Arm-length-invariant midpoint |
| Driver-gene smoothing | Silverman bandwidth $h = 1.06\,\hat\sigma_\Phi M^{-1/5}$ + $(4q(1-q))^2$ | Exact 1D Gaussian-kernel rule |
| OOD scoring | Finite-sample conformal $p_{\text{ID}}$ on Nyström kernel mass $Z$ | Exchangeability rank statistic |

### 2. Explicit Engineering Caps & Numerical Stabilizers (Audited)
- **Landmark checkpoint schedule & cap (`geometry.py`):** Dyadic RPCholesky checks every `×1.5` landmarks starting at `64` (producing quantized sizes such as `486, 729, 1093`) up to a hard computational ceiling of `max_landmarks_cap = 1200` (reached on complex high-rank biological atlases such as Pancreas, Erythroid, Hydra, and 89k Gastrulation). Stopping thresholds: trace residual `<= 1e-3`, or `m >= 128` with noise-floor residual (`clip([1e-3, 0.15])`) and marginal DoF efficiency `< 0.08`.
- **Persistent $H^1$ cohomology (`topology.py`):** Farthest-point cap at `450` landmarks for sub-second `ripser`, `3` covariance-matched Gaussian null draws with identical DTM births, persistence acceptance `> max(null_max, 1.35) * sqrt(e)`, cycle core speed `> 0.10` of 90th percentile, up to `3` cycles per component.
- **Unbalanced Sinkhorn & timecourse modes (`transport.py`):** Disjoint-leap switch at `mst_max > 2.5 * sqrt(eps_bar)`, entropic floor `0.015 * median(C)`, self-stopping at `1e-6` up to `250` iterations, density mode NMS at `0.25 * diam` (`>= 0.5%` timepoint mass).
- **Spectral tips, bandwidths, static test & gating (`geometry.py`, `tpt.py`, `transport.py`, `model.py`):** SVD/TWO-NN/static-test subsample cap `16,384` rows and all-landmark cutoff `N <= 256`; Berry–Harlim `48`-point log-grid (`s0 >= 2`, first peak `>= 0.5 * gmax`); static-null composite GOF guards (`N < 20`, `M < 6`, `r_sig <= 10`, finite-sample TWO-NN bias factors `0.02, 0.08`); coherent VAMP rank clamped to `[2, 14]` (`0.5` singular-value floor), full Green's center sum over up to `32` slow modes, spherical-shell connectivity parameters (`4, 12, 3x, 0.9x`), tip NMS at `0.25 * diam`, sink distance filter `0.20 * diam`; forward-kernel blend `0.05`, velocity gate `0.05`, tilt clip `±6`, `50` power iterations, diamond zero-circulation gate `circ / norm_j < 0.25`, pure-cycle core fraction `>= 0.90`.

---

## Honest Limitations & Tradeoffs

1. **Time-reversal symmetry on unlabeled snapshots:** On $T = 1$ snapshots without a given root, timepoints, or a cycle-to-branch exit, geometry alone cannot orient a 2-pole manifold (producing `|ρ| = 0.90–0.96` with arbitrary sign on Pancreas and Erythroid) and Green's-center hub heuristic (`orientation_identifiable=False`) works well on radiating multipotent hubs (Bone Marrow `0.736`, Hydra `0.598`) but can mis-center asymmetric curved manifolds (`Paul15 0.191`, `Gastrulation E7.5 0.224`). Passing a single known root cell or experimental timepoints resolves orientation cleanly.
2. **Non-Gaussian flat manifolds & connected adult tissues:** The Gaussian-null goodness-of-fit test abstains with 100% accuracy on isotropic/ellipsoidal Gaussians, heavy-tailed unimodal clouds, and separated static clusters, but rejects normality on a uniform flat 2-D disk (emitting 0 false cycles and a 6-tip trajectory) and on adult multi-cluster PBMC whose distinct immune lineages connect into one multi-modal cloud.
3. **External velocity gating without time labels:** When experimental `time_labels` are provided alongside an adversarial inverted velocity field, $\cos^2$ alignment cleanly rejects the inverted velocity ($w = 0$). Without time labels, the within-landmark SNR gate down-weights incoherent noise but cannot detect a globally coherent, sign-inverted velocity field on its own.
4. **Conformal $p_{\text{ID}}$ calibration at small $N$:** Because training points include their own landmark affinity, finite-sample conformal $p_{\text{ID}}$ is mildly anti-conservative at small $N$ (`~8%` below `0.05` at $N \le 2,000$), converging to exact calibration by $N = 20,000$.

---

## Installation & Testing

```bash
pip install -e ".[anndata,dev]"
# Optional CUDA acceleration for 100k–1M+ cells:
pip install -e ".[gpu,anndata,dev]"

pytest -v
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
