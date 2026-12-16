# Rheon (`v0.3.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/RHEON.pdf)

**Zero-tuning-knob, splicing-free manifold flow, persistent-cohomology cycle, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.3.0/RHEON_explainer_1080p60.mp4)).*


Rheon (*Greek: rheo, "to flow"*) unifies snapshot manifolds, longitudinal multi-timepoint experiments with differential proliferation and apoptosis, and optional directional priors under a single mesoscopic operator framework. Install via `pip install rheon-sc`.

---

## What's New in `v0.3.0`

`v0.3.0` strips out every multi-exit heuristic wrapper and discontinuous metric/estimator switch from `v0.1.0–v0.2.0` in favor of **one clean, continuous mathematical pipeline** with zero dataset-specific tuning:

1. **Unified Exact Gaussian-Null Abstention (Single $\chi^2_{2r+1}$-Style Schwarz BIC):** Replaced the `v0.2.0` five-exit static-null shape ladder (which traded convex-solid/PBMC abstention for false abstentions on unrooted branching trees) with a single multivariate Jarque–Bera + radial $\chi^2_r$ Schwarz BIC test. Abstains `100%` on isotropic Gaussians, 10:1 ellipsoids, separated Gaussian clusters, and mixed static components (`TPR = 1.000, FPR = 0.000`) while eliminating false abstentions on branching manifolds (honest scope: non-Gaussian bounded solids and connected multi-cluster adult PBMC do not abstain without temporal or lineage priors).
2. **Unified Continuous Operators Across Every Regime:**
   - **Single WFR ground metric:** Replaced the hard `mst_max > 2.5 * sqrt(eps)` Euclidean-vs-geodesic flip with a single squared-Euclidean WFR cost in denoised manifold space and eliminated all `0.25·diam / 0.20·diam` time-course NMS cutoffs via smoothed 0-D Morse superlevel persistence + Liero–Mielke–Savaré spectral separation $\frac{1}{2}\delta_*$.
   - **Exact Hodge & Persistent Cohomology:** Replaced the `0.25` convergent-diamond circulation cutoff with exact zero-constant Hodge orthogonal energy comparison ($E_{\text{grad}} > E_{\text{harm}}$); replaced the 5-draw $\sqrt{e}$ cycle threshold and open-arc veto patch with an intrinsic-dimensional Bonferroni-corrected Monte Carlo Gaussian null test (`B = 20K - 1`, FWER $\le 0.05$) and exact Riemannian 1-form `spsolve` (`Pure Cycle 0.987`, `4:1 Ellipse 0.949`, `Cycle-to-Branch 0.982`, `Annulus + Outlier Bridge 0.997`).
   - **Unified Tips, Origin & Gromov Cores:** Removed the spherical-shell tip veto (`n_sh_comp <= 2`), the `len(tips) >= 3 or d > 2.5` root-algorithm swap (now unconditionally using 2-step smoothed Coifman–Lafon diffusion-tensor rank when unrooted), and the snapshot-only Gromov-core branch (now applying root-referenced Gromov-product cores identically across both snapshots and time courses, with Morse superlevel-cap root-tip exclusion preserving interior hub lineages such as Bone Marrow `Ery_2`).
3. **2×–7× Faster Million-Cell & Large-Atlas Scaling:** Single continuous Nyström effective-dimension RPCholesky stopping fits **1,000,000 cells (`D=50`) in `1.97 s` on H100 (`64.5 s` CPU)** with **`13.4 ms` GPU `transform(10k)`** (`5.16 GB` VRAM), `Whole-Animal Hydra 22.7k` reaches **`+0.765` rooted (`3` terms; `+0.764` CUDA no-root; `+0.436` CPU no-root)**, `Dentate Gyrus` rooted jumps to **`+0.731`**, and `Mouse Gastrulation Full 89.3k` rooted reaches **`+0.578`** in `13.7 s` (`+0.050` over DPT `0.528`, adjacent LOTO `E7.5`: `1.067 < 1.511 < 1.801` ✓ in `19.7 s`).

---

## Mathematical Architecture

Rheon operates directly on any `(N, D)` continuous representation (PCA, latent embeddings, multimodal coordinates) in $O(NM)$ time and $O(N + M^2)$ memory:

1. **Scale- & Translation-Invariant Mesoscopic Geometry:** Chunked `float64` centering + internal RMS normalization (exact $10^{-6}\times$ to $10^{6}\times$ scale and rotation/translation invariance), Gavish–Donoho (2014/2017) optimal Frobenius shrinkage (with exact continuous $\sigma_{\text{MP}} \to 0$ noiseless limit), TWO-NN Pareto MLE intrinsic dimension, seeded block-16 RPCholesky (CPU & CUDA) governed by a single continuous Marchenko–Pastur Nyström effective-dimension stopping law, unimodal local-window Berry–Harlim (2016) bandwidths, $\chi^2_d$ concentration balls, genuine connected components (zero force-merging), and lazy Coifman–Lafon ($\alpha = 1$) Laplace–Beltrami operator.
2. **Single Gaussian-Null Abstention:** Tests each connected component (when $H^1 = 0$, external flux $= 0$, and no explicit `root=` lies in a non-degenerate component) via a $\chi^2_{2r+1}$-style Schwarz BIC combining marginal Jarque–Bera normality and squared Mahalanobis radial variance: $\Delta\mathrm{BIC} = (T_{\text{JB}} + T_R) - (2r + 1)\ln N_c \le 0$.
3. **Intrinsic-Dimensional Matched-Null Persistent $H^1$ Cohomology:** Weighted-Rips / DTM persistent $H^1$ cohomology over $\mathbb{Z}/47\mathbb{Z}$ calibrated by a Bonferroni-corrected Monte Carlo test against intrinsic-dimensional covariance-matched Gaussian draws ($B = 20K - 1$, FWER $\le 0.05$), lifted via exact Riemannian 1-form `spsolve` with $w_e = e^{-d_e^2/(2r_{\text{mid}}^2)}/d_e^2$ and separated from acyclic convergent loops via exact zero-constant Hodge energy decomposition ($E_{\text{grad}} > E_{\text{harm}}$).
4. **Unified Entropic Unbalanced Transport & Prior Calibration:** Chizat-stabilized BLAS KL-relaxed quadratic Sinkhorn (`L1 < 1e-10` vs pure log-domain) with automatic exact log-domain fallback, single squared-Euclidean WFR ground cost, mesh-invariant Liero–Mielke–Savaré scale $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$, and smoothed 0-D Morse superlevel root/sink discovery. Optional `velocity_prior` inputs are calibrated continuously by $\max(0, \cos)^2$ alignment against temporal transport (rejecting inverted velocities, $w = 0$) or within-landmark SNR shrinkage.
5. **Diffusion-Tensor Origin, Morse-Persistence Tips, Gromov Cores & Hodge Arc-Length:**
   - **2-Step Smoothed Coifman–Lafon Diffusion-Tensor Rank** $P^2 \exp(H_{\text{vN}}(\Gamma(z, z)_a))$ provides a single unified unrooted origin rule.
   - **Neumann Heat-Kernel $p_{1/\mu_2}(z, z)$ + Exact 0-D Morse Superlevel Persistence (Elder-Rule Union-Find)** isolates branch tips and excludes root-owning tips only when the root lies above the tip's Morse saddle ($h(r) \ge h(t) - \operatorname{prom}(t)$).
   - **Root-Referenced Gromov-Product Committed Cores** $(x \mid s_k)_r - \max_{j \neq k}(x \mid s_j)_r \ge \frac{1}{2}\min_j \text{reach}_j$ produce arm-length-invariant $M$-matrix forward committors $q_k^+ \in [0, 1]$ and fate entropy $H(x) = -\sum_k q_k^+\ln q_k^+$ uniformly across snapshots and time courses.
   - **Hodge-Integrated Reactive Arc-Length** solves $d_0^* d_0 \Phi = d_0^*(w_e \operatorname{sgn}_e \ell_e)$ with smooth $\tanh$-weighted reactive current orientation.
6. **Bifurcation-Switch Driver Genes & Zero-Drift `transform()`:** Silverman Nadaraya–Watson trend subtraction weighted by $(4q_k^+(1-q_k^+))^2$ isolates early switch genes; streaming Nyström pushforward predicts pseudotime, phase, fates, velocity, consistent `branch_labels`, and conformal $p_{\text{ID}}$ on unseen cells without refitting.

---

## Visual Highlights

### 1. Universal Topological Generality, Unbiased Fates & Switch Drivers
![Universal Topologies and Fates](docs/figures/fig1_topology_and_fates.png)

### 2. Splicing-Free Real Biological Atlases & Holdout Generalization
![Real Biological Atlases](docs/figures/fig2_biological_atlases.png)

### 3. Million-Cell GPU/CPU Scaling, Zero-Drift `transform()`, and Calibration
![Scaling and Calibration](docs/figures/fig3_scaling_and_abstention.png)

---

## Quick Start

```python
import numpy as np
from rheon import Rheon, embed_anndata

model = Rheon(device="auto")  # auto-uses CUDA GPU when available, else vectorized CPU
model.fit(X_pca)              # unrooted discovery, or pass root=root_idx / time_labels=t

pseudotime = model.pseudotime_
phase = model.cyclic_phase_
fates = model.fate_probs_
entropy = model.fate_entropy_
velocity = model.velocity_
is_static = model.is_static_

pred = model.transform(X_unseen)  # zero-drift out-of-sample inference + conformal p_id
drivers = model.driver_genes(expr_matrix, gene_names=var_names, top_n=20)

# Drop-in AnnData API
adata, model = embed_anndata(adata, use_rep="X_pca", embedding_key="X_umap")  # pass counts_layer="counts" to use raw-count entropy
```

---

## Benchmark Summary (`v0.3.0`)

Every Rheon synthetic, real-biological, holdout, static-null, and 1M-cell GPU/CPU scaling number (and every plotted figure array) below is freshly generated from shipped `rheon-sc` `v0.3.0`, with every input mode explicitly disclosed and **zero circular scoring**. Where removing heuristic rescue ladders lowered a benchmark score relative to `v0.2.0`, the honest lower score is reported directly.

### Static-Null Calibration (`v0.3.0` — Single $\chi^2_{2r+1}$-style Schwarz BIC Gaussian Null)
| Negative Control | Scanpy DPT | Palantir | **Rheon `v0.3.0`** |
|---|---|---|---|
| Isotropic 50D Gaussian | trajectory | trajectory | **abstains** (`v=0, 0` terms) |
| 10:1 Stretched 50D Ellipsoid | trajectory | trajectory | **abstains** (`v=0, 0` terms) |
| 5 Separated Gaussian Clusters | trajectory | crash (inf) | **abstains** (`v=0, 0` terms) |
| Static Cluster Beside Real Trajectory | orders static cells | orders static cells | **static part flagged** (`TPR = 1.000, FPR = 0.000`) |
| Two Overlapping Gaussians (bimodal mixture) | trajectory | trajectory | trajectory *(non-Gaussian bimodal mixture; no shape veto)* |
| Non-Gaussian Uniform Solids (Disk/Square/Cube) & Connected Adult PBMC | trajectory | trajectory | trajectory *(non-Gaussian; no shape-heuristic veto)* |

### Synthetic 19-Scenario Stress Suite (`v0.3.0`)
| Scenario | Rheon Input Mode | Scanpy DPT (given root) | Palantir (given root) | **Rheon `v0.3.0`** |
|---|---|---:|---:|---:|
| Static: Gaussian / 10:1 Ellipsoid / 5 Clusters | unsupervised | 0% abstained | 0% / crash | **100% abstained** (all 3) |
| Y-Bifurcation (`Spearman / Fate Corr`) | given root | `0.992 / —` | `0.998 / 0.000` | **`0.997 / 0.910`** (exact `2` terms) |
| 5:1 Asymmetric Y (`Spearman / Trunk Bias`) | given root | `0.445 / —` | `0.999 / 0.338` | **`0.999 / 0.070`** *(fresh seeds `0.03–0.39`)* |
| Convergent Y `{R1, R2} -> T` (`Spearman`) | potency prior* | `0.184` | `0.272` | **`0.998`** (`2` roots, `2` terms) |
| Convergent Diamond (`Spearman / Cycles`) | time labels | `0.972 / 0` | `0.996 / 0` | **`0.771 / 0`** *(zero-constant Hodge test)* |
| Pure Cycle $S^1$ (`Phase Alignment`) | unsupervised | `0.468` | `0.439` | **`0.987`** (`1 cyc, 0 terms`) |
| 4:1 Elliptical Cycle (`Phase Alignment`) | unsupervised | `0.664` | `0.411` | **`0.949`** (`1 cyc, 0 terms`) |
| Cycle-to-Y-Branch (`Spearman / Phase / Fate`) | unsupervised | `-0.332 / 0.589` | `0.972 / 0.556 / 0.000` | **`0.964 / 0.982 / 0.891`** |
| 2-D Sheet w/ Sparse Dip (`Spearman / Cyc`) | given root | `0.973 / 0` | `0.963 / 0` | **`0.980 / 0`** |
| Annulus + 6 Outlier Bridge Cells (`Phase / Cyc`) | unsupervised | `0.640 / 0` | `0.427 / 0` | **`0.997 / 1`** (`0` terms) |
| Unbalanced 10× Prolif/Apoptosis (`ρ / Fate / g`) | time labels | `0.904 / — / —` | `0.978 / NaN / —` | **`0.990 / 0.885 / +0.728`** |
| Disjoint-Support Leap (`Spearman / Fate`) | time labels | `0.225 / —` | `0.345 / 0.224` | **`0.906 / 0.000`** *(1 unified sink; single WFR cost)* |
| Disconnected Mixed + Static (`TPR / FPR / ρ`) | potency prior* | `0% / 0% / 0.992` | `0% / 0% / 0.460` | **`100% / 0% / 0.929`** |
| Inverted Velocity Prior (`Spearman / w`) | time + vel | `0.993` *(ignores)* | `0.999` *(ignores)* | **`0.975 / w = 0.000`** |
| Rare Stem 20k (`0.1%` stem, `ρ / OOD AUROC`) | given root | `—` | `—` | **`0.997 / 1.000`** (`self diff = 0.0`) |
| Switch Driver Genes (`AUROC / AP`) | given root | N/A | N/A | **`1.000 / 1.000`** (10/10 top-10) |

*\*A single root cell cannot specify multiple disconnected or convergent origins, so Convergent Y and Disconnected Mixed use `potency_prior`.*

### Real Public Biological Atlases (Non-Circular Evaluation, CPU `random_state=0`)

| Dataset (Public) | Split | DPT (given root) | Palantir (given root) | scVelo (introns) | **Rheon `v0.3.0` (no root)** | **Rheon `v0.3.0` (given root)** | **Rheon (`time_labels`, indep. stage)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pancreas** (3.7k) | Dev | `0.930` | `0.951` (1 term) | `0.945` | `-0.812` | **`+0.943`** (`5.0 s`) | — |
| **Paul15 Hematopoiesis** (2.7k) | Dev | `0.577` | `0.512` | N/A | **`+0.570`** | **`+0.507`** (`3.6 s`) | — |
| **Human Bone Marrow** (5.8k) | Dev | `0.851` | `0.865` | `0.233` | **`+0.736`** (`0.762` ref) | **`+0.823`** (`0.855` ref; `Ery_2` fate `0.840`) | — |
| **Hydra Whole-Animal** (22.7k) | Dev | `0.283` | `0.209` (1 term) | N/A (PCA-50) | **`+0.436`** *(6-seed `0.02–0.76`; CUDA `+0.764`)* | **`+0.765`** (`3` terms, `9.2 s`) | — |
| **Gastrulation Erythroid** (9.8k) | Dev | `0.949` | `0.954` (0 terms) | `0.928` | **`+0.346`** | **`+0.961`** (`d=0.825`, `4.9 s`) | **`+0.956`** *(indep. celltype, `6.6 s`)* |
| **Dentate Gyrus** (2.9k, P12/P35) | Dev | `0.767` | `0.649` | `-0.383` | `-0.666` | **`+0.731`** (`d=0.572`, `2.2 s`) | `+0.318` *(indep. 5-stage)* |
| **Mouse Gastrulation E7.5** (7.2k) | Holdout | `0.504` | `0.529` (2 terms) | — | **`+0.473`** (`2` terms) | **`+0.451`** (`2` terms) | — |
| **Mouse Gastrulation Full** (89.3k) | Holdout | `0.528` (`d`, 7.1 s) | not run | — | `-0.131` (`14.3 s`) | **`+0.578`** (`+0.050` vs DPT, `13.7 s`) | **LOTO E7.5:** `1.067 < 1.511 < 1.801` ✓ (`19.7 s`) |
| **Moignard15** (3.9k, 42 genes) | Holdout | `0.010` | `0.065` | N/A | **`+0.122`** | **`+0.110`** | LOTO HF overlaps 4SG |

### Mega-Scale Speed & Memory ($D = 50$, Single `root=` Only — Zero Continuous Prior)

*Measured fresh on `rheon-sc v0.3.0` on an idle NVIDIA H100 80GB (`5.16 GB` peak VRAM at 1M) and multi-core CPU.*

| Cells $N$ | Landmarks $M$ | H100 GPU `fit()` | H100 `transform(10k)` | CPU `fit()` | CPU `transform(10k)` | `Spearman` (GPU / CPU) | `transform(X)` max diff | `OOD AUROC` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | `496` | `2.61 s` | `80.4 ms` | `2.78 s` | `187.8 ms` | `0.9983 / 0.9985` | `0.0` (CPU) / `9.5e-7` (GPU) | `1.0000` |
| `50,000` | `496` | `2.27 s` | `54.1 ms` | `6.41 s` | `297.4 ms` | `0.9985 / 0.9984` | `0.0` (CPU) / `2.4e-6` (GPU) | `1.0000` |
| `200,000` | `496` | `2.64 s` | `22.2 ms` | `17.30 s` | `165.4 ms` | `0.9985 / 0.9984` | `2.8e-7` (CPU) / `1.9e-6` (GPU) | `1.0000` |
| **`1,000,000`** | **`496`** | **`1.97 s`** | **`13.4 ms`** | **`64.52 s`** | **`270.2 ms`** | **`0.9984 / 0.9984`** | **`4.3e-7` (CPU) / `1.9e-6` (GPU)** | **`1.0000`** |

---

## Constants & Runtime Scaling Caps (`v0.3.0`)

### 1. Canonical Mathematical Invariants
| Mechanism | Rule | Mathematical Basis |
|---|---|---|
| Scale & shift invariance | Chunked `float64` centering + RMS normalization `(X - mean) / rms` | Exact $X \mapsto cX + b$ invariance ($N \le 50$k / CUDA; `ρ > 0.999` CPU $>50$k) |
| Signal subspace | Gavish–Donoho (2014/2017) $\omega(\beta)$ with exact $\sigma_{\text{MP}} \to 0$ noiseless limit | Marchenko–Pastur bulk edge |
| Intrinsic dimension $\hat d$ | TWO-NN Pareto MLE $[\operatorname{mean}\ln(r_2/r_1)]^{-1}$ | Exact nearest-neighbor ratio law |
| Local bandwidth $\varepsilon_a^*$ | Unimodal local Berry–Harlim scaling-dimension extremum + 1-hop log-harmonic smooth | Exact Gaussian scaling $\mathbb{E}[d^2] = 2\hat d\varepsilon$ |
| Local tangent ball | $r^2_a = 2(\hat d_a + \sqrt{2\hat d_a})\varepsilon_a^*$ | $\chi^2_d$ mean + 1 std concentration |
| Gaussian-null abstention | $\Delta\mathrm{BIC} = (T_{\text{JB}} + T_R) - (2r+1)\ln N_c \le 0$ | $\chi^2_{2r+1}$-style Schwarz BIC |
| Persistent $H^1$ test | Intrinsic-dimensional $B = 20K - 1$ matched-Gaussian Monte Carlo test (FWER $\le 0.05$) | Monte Carlo Gaussian null test (Bonferroni FWER) |
| Cyclic vs gradient flow | Exact Hodge energy comparison $E_{\text{grad}} > E_{\text{harm}}$ | Zero-constant orthogonal Hodge decomposition |
| Unbalanced transport $\delta_*$ | Liero–Mielke–Savaré $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$, single squared-Euclidean cost | Spectral transport-vs-growth length |
| Unrooted origin | 2-step smoothed Coifman–Lafon diffusion-tensor rank $P^2\exp(H_{\text{vN}}(\Gamma_a))$ | Local developmental dimensionality |
| Tip & time-course modes | Neumann $p_{1/\mu_2}$ / smoothed density + exact 0-D Morse superlevel persistence | Topological persistence (Elder Rule) |
| Absorbing terminal cores | Root-referenced Gromov-product excess $\ge \frac{1}{2}\min_j \text{reach}_j$ | Arm-length-invariant hyperbolic midpoint |
| Driver-gene smoothing | Silverman rule-of-thumb bandwidth $h = 1.06\,\hat\sigma_\Phi M^{-1/5}$ + $(4q(1-q))^2$ | 1D Gaussian-kernel trend subtraction |
| OOD scoring | Finite-sample conformal $p_{\text{ID}}$ on Nyström kernel mass $Z$ | Exchangeability rank statistic |

### 2. Explicit Runtime/Memory Scaling Caps & Numerical Guardrails
- **Runtime / memory scaling caps:** SVD / TWO-NN / static-test subsample cap `16,384`; all-landmark exact path `N <= 256`; block-16 RPCholesky schedule (`64 × 1.5`, memory ceiling `1,200` landmarks); sparse `eigsh` switch above `Mc > 400` (`max(32, ceil(2.5*sqrt(M)))` modes, `maxiter=2000`); `O(Ms^3)` `ripser` farthest-point cover cap `350` landmarks (`min 64`).
- **Remaining numerical guardrails:** RPCholesky ridge `0.05 * noise_k_floor * m`, `1e-3` trace stop, `1e-2` noise-floor min; Berry–Harlim `48`-point log-grid (`[sigma_mp2, 16 * eps_pilot]`); harmonic loop support `> 0.10 * median`, `3`-cycle cap; Morse relative prominence `0.25` (plus `0.05 * rho_max` on zero-baseline densities), `3.0` local diffusion merge radius; Sinkhorn `1e-5` tol (`500` iters, `8` Chizat absorptions before exact log-domain fallback, `±6` tilt clip, `1e-9` stationary-distribution tol); cross-component WFR transport coupling (`dt_comp > 1e-6`, `cross_flow >= 0.10 * min(m_i, m_j)`) and Schwarz BIC spatial-temporal $R^2$ flux test (`-n ln(1 - R^2) > r ln n`); smooth Hodge `tanh` fallback weights `(1.0, 0.25, 0.05)`.

---

## Honest Limitations & Tradeoffs

1. **Static-null scope (no shape heuristics):** By design, `v0.3.0` uses only the single Gaussian-null Schwarz BIC and does not include convex-solid or multi-cluster shape vetoes. Uniform bounded solids (disks, squares, cubes) and connected multi-cluster adult PBMC are genuinely non-Gaussian and therefore do not abstain; separating a connected static tissue from a branching continuum without timepoints or prior knowledge is mathematically ill-posed without shape assumptions that risk falsely vetoing real developmental trees.
2. **Unrooted orientation & spurious cycle sensitivity:** Without a root, timepoints, or explicit `counts_layer`, 2-step diffusion-tensor rank orients `Bone Marrow` (`+0.736`, 6-seed range `0.17–0.81`; `2` terminals `Ery_2`/`Mono_1`), `Paul15` (`+0.570`, 6-seed `0.54–0.59`), `E7.5` (`+0.473`), and `Erythroid` (`+0.346`) positively, while `Dentate Gyrus` inverts (`-0.666`) and `Gastrulation 89.3k` is seed-dependent (`-0.14` to `+0.57` across CPU/CUDA seeds). Removing the persistence floor causes weak $H^1$ loops to become the origin (`orientation_identifiable=True`) on unrooted `Pancreas` (`-0.81` to `-0.87` across 6 seeds) and `Hydra` CPU seed 0 (`+0.436`, 6-seed range `0.02–0.76`; CUDA `+0.764`). Passing a root or `time_labels` resolves orientation reliably (`Pancreas +0.943`, `Hydra +0.765`, `Dentate +0.731`, `Gastrulation 89.3k +0.578`).
3. **Time-course & multi-component tradeoffs:** Removing diameter-NMS and `is_disjoint` heuristics yields one unified pipeline, at the honest cost of merging the two closely spaced `t1` branches on the disjoint leap into one unified sink (`ρ = 0.906`, `fate = 0.0`), lower `Convergent Diamond` Spearman (`0.771`, `0` false cycles), weaker 2-timepoint `Dentate Gyrus` `time_labels` (`0.318`, vs `0.731` rooted), and occasional (`2/24` runs) false cycles on isolated static Gaussian clusters beside a trajectory.
4. **External velocity gating without time labels & open arcs:** Without `time_labels`, within-landmark SNR shrinkage cannot detect a globally coherent sign-inverted velocity field. Removing the heuristic open-arc veto means near-closed open arcs frequently trigger $H^1$ (`330°`, `N = 1,200`, 12 seeds: `9/12`, `11/12`, `11/12` at noise `0.05, 0.10, 0.15`; `300°`: `0/12`, `0/12`, `1/12`).

---

## Installation & Testing

```bash
pip install rheon-sc
# Or from source with optional GPU & AnnData support:
pip install -e ".[gpu,anndata,dev]"

pytest -v
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
