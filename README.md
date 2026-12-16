# Rheon (`v0.2.0`)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/rheon/blob/main/paper/RHEON.pdf)

**Self-calibrating, splicing-free manifold flow, persistent-cohomology cycle, and non-equilibrium cell-fate inference at million-cell scale.**

https://github.com/user-attachments/assets/872b87db-5e7b-4820-9efb-927b95f4ef9e

*Rheon — A cell at a fork (4:37 explainer; [full 1080p60 master MP4](https://github.com/openevidence/rheon/releases/download/v0.2.0/RHEON_explainer_1080p60.mp4)).*


Rheon (*Greek: rheo, "to flow"*) unifies snapshot manifolds, longitudinal multi-timepoint experiments with differential proliferation and apoptosis, and optional directional priors under a single mesoscopic operator framework. Install via `pip install rheon-sc`.

---

## What's New in `v0.2.0`

1. **Unified 3-Regime Static-Null Abstention (Isotropic Convex Solids & Multi-Cluster Static Tissue):** Extends static-cloud abstention beyond unimodal Gaussians to **isotropic flat convex solids** (2-D disks, 2-D squares, 3-D cubes) and **Morse-separated multi-cluster static tissues** (overlapping Gaussians and fresh adult PBMC `pbmc3k_processed`, `5/5` seeds abstained), abstaining with `v = 0`, `0` cycles, and `0` endpoints while preserving explicit user-supplied `root=` trajectories (including noisy bifurcations), elongated 2-D developmental sheets (`ρ = 0.969`), disconnected mixed atlases (`100% TPR / 0% FPR`), and developmental trajectories.
2. **Zero-Root Biological Origin Discovery via Coifman–Lafon Diffusion-Tensor Rank:** Replaces the `v0.1.0` `32`-mode Green's-center heuristic with the exact 1-step Coifman–Lafon Carré du Champ diffusion metric tensor rank $\exp(H_{\text{vN}}(\Gamma(z, z)_a))$, substantially improving unrooted (`root=None`, zero splicing, zero gene counts) ordering across real atlases (6-seed ranges reported):
   - **Pancreas:** `-0.904` $\to$ **`+0.934..+0.940`** on `5/6` seeds (`-0.946` sign flip on `1/6`; seed `0`: `+0.937`)
   - **Paul15:** `+0.191` $\to$ **`+0.537..+0.608`** across `6/6` seeds (seed `0`: `+0.588`)
   - **Human Bone Marrow:** `+0.736` $\to$ **`+0.753..+0.842`** across `6/6` seeds (seed `0`: `+0.833`, `0.855` vs Palantir ref)
   - **Whole-Animal *Hydra* (22.7k):** `+0.598` $\to$ **`+0.654..+0.750`** across `6/6` CPU seeds (seed `0`: `+0.704` in `5.7 s`; `+0.772` on CUDA)
   - **Holdout Mouse Gastrulation E7.5 (7.2k):** `+0.224` $\to$ **`+0.510`** (seed `0`)
3. **Deeper Canonicalization, Exact Numerics & Speed:**
   - **Signal-Subspace Covering-Number Stopping (`m^{-2/d}`) + Sparse `eigsh` (Deterministic Seeded `v0`):** Removes the `1,200` landmark cap (`Pancreas` and `Hydra` stop naturally via the covering floor) and accelerates sparse 2-hop adjacency (`442×` faster at `M = 2,400`, `41.3 s` $\to$ `93.5 ms`).
   - **Exact 0-D Morse Superlevel Tip Persistence & Heat-Kernel $p_{1/\mu_2}(z, z)$:** Replaces snapshot-mode `0.25·diam` NMS and `[2, 14]` / `32`-mode spectral caps with Elder-Rule Union-Find tip persistence; replaces the `450`-landmark `ripser` cap with an adaptive Nerve-Theorem $\sqrt{\bar\varepsilon^*}$-net and graph-bridged open-arc filtering (reducing `330°` open-arc false cycles to `1, 0, 4, 9 / 24` across 24 data seeds at noise `0.05–0.20`, vs `3, 14, 21, 22 / 24` in `v0.1.0`).
   - **Stabilized BLAS Unbalanced Sinkhorn + Exact Log-Domain Fallback:** Exact Chizat-stabilized scaling (`L1 < 1e-12` vs pure log-domain) with automatic fallback to exact log-domain Sinkhorn on stiff transitions, plus `float64` chunked centering above `50k` cells preserving `+1e7` translation invariance (`Spearman > 0.9999` on CPU `>50k`; exact below `50k` and on CUDA).

---

## Mathematical Architecture

Rheon operates directly on any `(N, D)` continuous representation (PCA, latent embeddings, multimodal coordinates) in $O(NM)$ time and $O(N + M^2)$ memory:

1. **Scale- & Translation-Invariant Mesoscopic Geometry:** Chunked `float64` centering + internal RMS normalization (exact $10^{-9}\times$ to $10^{9}\times$ scale and `+1e7` shift invariance below `50k` and on CUDA; `Spearman > 0.9999` on CPU `>50k`), Gavish–Donoho (2014/2017) Frobenius shrinkage (with noiseless low-rank handling), TWO-NN Pareto MLE intrinsic dimension, seeded block RPCholesky (CPU & CUDA) governed by the signal-subspace covering floor $m^{-2/d}$ and Marchenko–Pastur noise floor, first-mesoscopic-peak Berry–Harlim (2016) local bandwidths, $\chi^2_d$ concentration balls, and deterministic sparse Coifman–Lafon ($\alpha = 1$) Laplace–Beltrami operator via `eigsh`.
2. **Unified 3-Regime Static-Null Abstention:** Tests each connected component (when $H^1 = 0$, external flux $= 0$, and no explicit `root=` lies in the component) against: (i) unimodal Gaussian/degenerate null (protected on 1-D trajectories by Neumann Weyl-vs-OU ratio $\mu_2/\mu_1 > 3$), (ii) isotropic affine-flat convex solids ($d_{\text{unwhite}}/r \ge 0.80$, 1-bandwidth chord convexity $\mathcal{C}_1 \ge 0.95$, $\mu_2/\mu_1 < 2$), and (iii) affine-flat multi-cluster static tissues (convex Morse density-ascent basins $\mathcal{C}_{1,\text{basin}} \ge 0.95$ with either isotropic spectrum $\mu_2/\mu_1 < 2$ or half-maximum valleys $\text{saddle}/\text{peak} < 0.5$).
3. **Multi-Scale Weighted-Rips / DTM Persistent $H^1$ Cohomology:** Adaptive Nerve-Theorem $\sqrt{\bar\varepsilon^*}$-net cover + DTM births immune to outlier bridges, calibrated against 5 matched-DTM Gaussian null draws ($\sqrt{e}$ threshold) with graph-bridged open-arc verification (`adj_local`).
4. **Unified Entropic Unbalanced Transport & Prior Gating:** Chizat-stabilized BLAS KL-relaxed quadratic Sinkhorn with automatic exact log-domain fallback and mesh-invariant Liero–Mielke–Savaré scale $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$ recovers differential growth/apoptosis $g(x)$, bridges disjoint temporal leaps, and separates convergent diamonds ($\langle J, \eta\rangle \approx 0$) from periodic cycles. Optional `velocity_prior` inputs are gated via $\cos^2$ alignment against temporal transport (rejecting inverted velocities, $w = 0$).
5. **Diffusion-Tensor Origin, Morse-Persistence Tips, Gromov Cores & Hodge Arc-Length:**
   - **Coifman–Lafon Diffusion-Tensor Rank** $\exp(H_{\text{vN}}(\Gamma(z, z)_a))$ locates uncommitted high-dimensional progenitors without manual roots or gene counts.
   - **Neumann Heat-Kernel $p_{1/\mu_2}(z, z)$ + Exact 0-D Morse Superlevel Persistence (Elder-Rule Union-Find)** isolates snapshot branch tips without global diameter NMS.
   - **Arm-Length-Invariant Gromov-Product Committed Cores** eliminate asymmetric-arm resistance bias in exact $M$-matrix forward committors $q_k^+ \in [0, 1]$ and fate entropy $H(x) = -\sum_k q_k^+\ln q_k^+$.
   - **Hodge-Integrated Arc-Length** yields $O(L)$-linear pseudotime and a splicing-free drift field $\mathbf{v}(x)$.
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
model.fit(X_pca)              # unrooted automatic discovery, or pass root=root_idx / time_labels=t

pseudotime = model.pseudotime_
phase = model.cyclic_phase_
fates = model.fate_probs_
entropy = model.fate_entropy_
velocity = model.velocity_
is_static = model.is_static_

pred = model.transform(X_unseen)  # zero-drift out-of-sample inference + conformal p_id
drivers = model.driver_genes(expr_matrix, gene_names=var_names, top_n=20)

# Drop-in AnnData API
adata, model = embed_anndata(adata, use_rep="X_pca", embedding_key="X_umap")
```

---

## Benchmark Summary (`v0.2.0`)

All synthetic, biological, and static-null benchmarks below match the shipped `rheon-sc` `v0.2.0` codebase (with scaling measured on the same RPCholesky core), every input mode explicitly disclosed, and **zero circular scoring** (time-labelled runs are never evaluated against their own input labels).

### Static Null & Edge-Case Calibration Suite (`v0.2.0`)
| Null / Edge Case | Scanpy DPT | Palantir | Rheon `v0.1.0` | **Rheon `v0.2.0`** |
|---|---|---|---|---|
| Isotropic 50D Gaussian | trajectory | trajectory | abstains | **abstains** (`v=0, 0` terms) |
| 10:1 Stretched 50D Ellipsoid | trajectory | trajectory | abstains | **abstains** (`v=0, 0` terms) |
| 5 Disconnected Clusters | trajectory | crash (inf) | abstains | **abstains** (`v=0, 0` terms) |
| Flat 2-D Disk | trajectory | trajectory | 6 end pts | **abstains** (`v=0, 0` terms) |
| Uniform 2-D Square & 3-D Cube | trajectory | trajectory | 4 end pts | **abstains** (`v=0, 0` terms) |
| Two Overlapping Gaussians | trajectory | trajectory | 1 end pt | **abstains** (`v=0, 0` terms) |
| **Adult PBMC (`pbmc3k_processed`, 2.6k, fresh)** | trajectory | trajectory | — | **abstains (`5/5` seeds, `0` terms)** |
| Adult PBMC (`pbmc68k_reduced`, 700 cells) | trajectory | trajectory | 3 end pts | **abstains (`2/5` seeds)** |
| 330° Open Arc (`N=1200`, noise `0.05/0.10/0.15/0.20`, 24 seeds) | — | — | `3, 14, 21, 22 / 24` | **`1, 0, 4, 9 / 24` false cycles** |
| Evenly Spaced 60-Cell Line & Noiseless Rank-3 | — | — | static / `r_gd=1` | **structured / exact `r_gd=3`** |

### Synthetic 19-Scenario Stress Suite (`v0.2.0`)
| Scenario | Rheon Input Mode | Scanpy DPT (given root) | Palantir (given root) | **Rheon `v0.2.0`** |
|---|---|---:|---:|---:|
| Static: Gaussian / Ellipsoid / 5 Clusters / 2-D Disk | unsupervised | 0% abstained | 0% / crash | **100% abstained** (all 4) |
| Y-Bifurcation (`Spearman / Fate Corr`) | given root | `0.992 / —` | `0.998 / 0.000` | **`0.997 / 0.925`** (`3` terms) |
| 5:1 Asymmetric Y (`Spearman / Trunk Bias`) | given root | `0.445 / —` | `0.999 / 0.338` | **`0.999 / 0.0024`** (141× lower bias) |
| Convergent Y `{R1, R2} -> T` (`Spearman`) | potency prior* | `0.184` | `0.272` | **`0.998`** (`2 roots, 1 term`) |
| Convergent Diamond (`Spearman / Cycles`) | time labels | `0.972 / 0` | `0.996 / 0` | **`0.999 / 0`** |
| Pure Cycle $S^1$ (`Circular Corr`) | unsupervised | `0.094` | `0.357` | **`0.986`** (up from `0.883`) |
| 4:1 Elliptical Cycle (`Circular Corr`) | unsupervised | `0.136` | `0.459` | **`0.967`** (`1 cyc, 0 terms`) |
| Cycle-to-Y-Branch (`Spearman / Circ / Fate`) | unsupervised | `-0.332 / —` | `0.972 / — / 0.000` | **`0.973 / 0.967 / 0.896`** |
| 2-D Sheet w/ Sparse Dip (`Spearman / Cyc`) | given root | `0.973 / 0` | `0.963 / 0` | **`0.969 / 0`** |
| Annulus + 6 Outlier Bridge Cells (`Circ / Cyc`) | unsupervised | `0.621 / 0` | `0.091 / 0` | **`0.904 / 1`** *(v0.1.0: `0.945`)* |
| Unbalanced 10× Prolif/Apoptosis (`ρ / Fate / g`) | time labels | `0.904 / — / —` | `0.978 / NaN / —` | **`0.981 / 0.898 / +0.667`** |
| Disjoint-Support Leap (`Spearman / Fate`) | time labels | `0.225 / —` | `0.345 / 0.224` | **`0.915 / 0.992`** |
| Disconnected Mixed + Static (`TPR / FPR / ρ`) | potency prior* | `0% / 0% / 0.992` | `0% / 0% / 0.460` | **`100% / 0% / 0.830`** |
| Inverted Velocity Prior (`Spearman / w`) | time + vel | `0.993` *(ignores)* | `0.999` *(ignores)* | **`0.992 / w = 0.000`** |
| Rare Stem 20k (`0.1%` stem, `ρ / OOD AUROC`) | given root | `—` | `—` | **`0.997 / 1.000`** (`self diff = 0.0`) |
| Switch Driver Genes (`AUROC / AP`) | given root | N/A | N/A | **`1.000 / 1.000`** (10/10 top-10) |

*\*A single root cell cannot specify multiple disconnected or convergent origins, so Convergent Y and Disconnected Mixed use `potency_prior`.*

### Real Public Biological Atlases (Non-Circular Evaluation, CPU `random_state=0` + 6-Seed Ranges)

*Note: `Moignard15`, `Gastrulation E7.5`, `Gastrulation Full 89.3k`, and `pbmc68k_reduced` were originally blind in `v0.1.0` and re-evaluated during `v0.2.0` development (labeled `Holdout` below); `pbmc3k_processed` was added fresh.*

| Dataset (Public) | Split | DPT (given root) | Palantir (given root) | scVelo (introns) | **Rheon `v0.2.0` (no root)** | **Rheon `v0.2.0` (given root)** | **Rheon (`time_labels`, indep. stage)** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pancreas** (3.7k) | Dev | `0.930` | `0.951` (1 term) | `0.945` | **`+0.937`** *(5/6 seeds `+0.93..+0.94`; 1/6 `-0.95`)* | **`+0.946`** (4 terms) | — |
| **Paul15 Hematopoiesis** (2.7k) | Dev | `0.577` | `0.512` | N/A | **`+0.588`** *(6/6 seeds `+0.54..+0.61`)* | **`+0.518`** (3 terms) | — |
| **Human Bone Marrow** (5.8k) | Dev | `0.851` | `0.865` | `0.233` | **`+0.833`** *(6/6 seeds `+0.75..+0.84`; `0.855` ref)* | **`+0.847`** (`0.872` ref) | — |
| **Hydra Whole-Animal** (22.7k) | Dev | `0.283` | `0.209` (1 term) | N/A (PCA-50) | **`+0.704`** *(6/6 CPU `+0.65..+0.75`; CUDA `+0.772`)* | **`+0.705`** (4 terms) | — |
| **Gastrulation Erythroid** (9.8k) | Dev | `0.949` | `0.954` (0 terms) | `0.928` | **`+0.423`** *(v0.1.0: `-0.963`)* | **`+0.962`** (`d=0.823`) | **`+0.953`** *(indep. celltype, `49 s`)* |
| **Dentate Gyrus** (2.9k, P12/P35) | Dev | `0.767` | `0.649` | `-0.383` | `-0.610` *(v0.1.0: `-0.164`)* | **`+0.680`** (`d=0.503`) | **`+0.741`** *(indep. 5-stage)* |
| **Adult PBMC (`pbmc3k`, 2.6k)** | **Fresh** | trajectory | trajectory | N/A | **`5/5` seeds abstained** (`0` terms) | — | — |
| **Adult PBMC (`pbmc68k`, 0.7k)** | Holdout | trajectory | trajectory | N/A | `2/5` seeds abstained (seed `0`: abstained) | — | — |
| **Mouse Gastrulation E7.5** (7.2k) | Holdout | `0.504` | `0.529` (2 terms) | — | **`+0.510`** *(v0.1.0: `+0.224`)* | **`+0.501`** (2 terms) | — |
| **Mouse Gastrulation Full** (89.3k) | Holdout | `0.528` (`d`, 7.1 s) | not run | — | `-0.060` | **`+0.564`** (`d`, +0.036 vs DPT) | **LOTO E7.5:** `0.692 < 1.141 < 1.455` ✓ |
| **Moignard15** (3.9k, 42 genes) | Holdout | `0.010` | `0.065` | N/A | `+0.061` | **`+0.130`** *(0.12–0.45 by PS root)* | LOTO HF overlaps 4SG |

### Mega-Scale Speed & Memory ($D = 50$, Single `root=` Only — Zero Continuous Prior)

*GPU timings measured on an idle NVIDIA H100 80GB (`4.06 s` fit / `99 ms` transform at 1M cells; shared-GPU contention can increase wall time).*

| Cells $N$ | Landmarks $M$ | H100 GPU `fit()` | H100 `transform(10k)` | CPU `fit()` | CPU `transform(10k)` | `Spearman` (GPU / CPU) | `transform(X)` max diff | `OOD AUROC` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | `734–736` | `3.57 s` | `122.5 ms` | `3.47 s` | `446.8 ms` | `0.9984 / 0.9984` | `0.0` (CPU) / `1.8e-6` (GPU) | `1.0000` |
| `50,000` | `736` | `2.86 s` | `93.1 ms` | `8.82 s` | `620.1 ms` | `0.9985 / 0.9985` | `0.0` (CPU) / `2.5e-6` (GPU) | `1.0000` |
| `200,000` | `736` | `3.15 s` | `135.5 ms` | `24.40 s` | `625.8 ms` | `0.9984 / 0.9984` | `4.0e-7` (CPU) / `2.6e-6` (GPU) | `1.0000` |
| **`1,000,000`** | **`736`** | **`4.06 s`** | **`99.3 ms`** | **`111.2 s`** | **`577.1 ms`** | **`0.9984 / 0.9983`** | **`4.6e-7` (CPU) / `2.1e-6` (GPU)** | **`1.0000`** |

---

## Constants & Guardrails (`v0.2.0`)

### 1. Canonical Data-Driven Invariants
| Mechanism | Rule | Mathematical Basis |
|---|---|---|
| Scale & shift invariance | Chunked `float64` centering + RMS normalization `(X - mean) / rms` | Exact $X \mapsto cX + b$ invariance ($N \le 50$k / CUDA; `ρ > 0.9999` CPU $>50$k) |
| Signal subspace | Gavish–Donoho (2014/2017) $\omega(\beta)$ + noiseless exact-rank guard | Marchenko–Pastur bulk edge |
| Landmark stopping | Signal-subspace covering floor $m^{-2/d_{\text{emb}}}$ + MP noise floor + $1/\sqrt{d_{\text{eff}}}$ | Classical $\varepsilon$-entropy covering law |
| Intrinsic dimension $\hat d$ | TWO-NN Pareto MLE $[\operatorname{mean}\ln(r_2/r_1)]^{-1}$ | Exact nearest-neighbor ratio law |
| Local bandwidth $\varepsilon_a^*$ | First-mesoscopic-peak Berry–Harlim + 1-hop log-harmonic smooth | Exact Gaussian scaling $\mathbb{E}[d^2] = 2\hat d\varepsilon$ |
| Local tangent ball | $r^2_a = 2(\hat d_a + \sqrt{2\hat d_a})\varepsilon_a^*$ | $\chi^2_d$ mean + 1 std concentration |
| Persistent $H^1$ cover | Adaptive Nerve-Theorem $\sqrt{\bar\varepsilon^*}$-net + 5 matched-DTM null draws ($\sqrt{e}$) | Nerve & Stability Theorems |
| Unbalanced transport $\delta_*$ | Liero–Mielke–Savaré $\delta_* = \frac{1}{\pi}\sqrt{2\hat d/\mu_1}$ | Spectral transport-vs-growth length |
| Unrooted origin | 1-step Coifman–Lafon diffusion-tensor rank $\exp(H_{\text{vN}}(\Gamma(z, z)_a))$ | Local developmental dimensionality |
| Snapshot tip isolation | Heat-kernel $p_{1/\mu_2}(z, z)$ + exact 0-D Morse superlevel prominence | Diffusion reflection & Elder Rule |
| Absorbing terminal cores | Gromov-Product post-saddle depth $\ge \frac{1}{2}\min_j \text{reach}_j$ | Arm-length-invariant midpoint |
| Driver-gene smoothing | Silverman bandwidth $h = 1.06\,\hat\sigma_\Phi M^{-1/5}$ + $(4q(1-q))^2$ | Exact 1D Gaussian-kernel rule |
| OOD scoring | Finite-sample conformal $p_{\text{ID}}$ on Nyström kernel mass $Z$ | Exchangeability rank statistic |

### 2. Explicit Engineering Caps & Numerical Guardrails (Complete Inventory)
- **Replaced/eliminated in `v0.2.0`:** Raised the `1,200` landmark ceiling to a `2,400` memory guard; replaced snapshot-mode `0.25·diam` NMS and `0.20·diam` sink filter with 0-D Morse persistence and local diffusion-radius exclusion (both diameter thresholds remain live in the multi-timepoint mode-finder `transport.py:224-225`); replaced the `450`-landmark `ripser` cap with an adaptive $\sqrt{\bar\varepsilon^*}$-net (`[64, 600]` bounds); removed `[2, 14]` VAMP rank cap, `32`-mode Green's cap, `1.35` $H^1$ floor, and `0.02 / 0.08` TWO-NN fudge terms.
- **All remaining explicit guardrails:** SVD/TWO-NN/static-test subsample cap `16,384`; all-landmark cutoff `N <= 256`; landmark schedule `64 × 1.5`, memory ceiling `2,400`, covering-floor gate `m >= 729`, MP early-stop gate `m >= 128`, `noise_k_floor` clip `[1e-3, 0.15]`, residual floor `0.01`, `eff_floor <= 0.10`, `0.05` ridge reg; sparse `eigsh` switch `Mc > 400` (`max(24, ceil(2*sqrt(M)))` modes, `maxiter=2000`); Berry–Harlim `48`-point log-grid (`s0 >= 2`, first peak `>= 0.5 * gmax`); static-null guards (`N < 20`, `M < 6`, `M_c >= 100` for landmark convexity, `r_sig <= 10`, Gaussian `0.90*r_sig` / kurtosis `< 2.2`, unwhitened flatness `>= 0.80`, convex solid `>= 0.95`, multi-cluster `>= 0.75 / 0.80 / 0.95`, half-max valley `< 0.5`, isotropic $\mu_2/\mu_1 < 2$, 1-D Weyl protection $\mu_2/\mu_1 > 3$); $H^1$ `1.35` mid-scale factor, core speed `> 0.10`, `3`-cycle cap, open-arc gap (`> pi/8`, `> 10x` median step, and unbridged in `adj_local`); Morse tip prominence (`rel_prom >= 0.25`, `>= 0.05 * h_span`, `3.0–3.5x` local diffusion radius), shell connectivity (`4, 12, 3x, 0.9x`), tensor-origin trigger `d_c > 2.5`; Sinkhorn `1e-5` tol up to `500` iters (Chizat absorption cap `8` before exact log-domain fallback, `2.5 * sqrt(eps_bar)` disjoint switch, `0.015 * median(C)` entropic floor, `0.05` forward-kernel blend, `50` power iters, time-course NMS `0.25*diam` / `0.20*diam`); diamond circulation `< 0.25`, pure-cycle core `>= 0.90`, velocity gate `0.05`, tilt clip `±6`.

---

## Honest Limitations & Tradeoffs

1. **Unrooted orientation variability:** Although 1-step diffusion-tensor rank dramatically improves unrooted biological ordering (`Paul15 +0.54..+0.61`, `Bone Marrow +0.75..+0.84`, `Hydra +0.65..+0.75`), unrooted geometry remains heuristic (`orientation_identifiable=False`): `Pancreas` is positive on `5/6` seeds (`+0.93..+0.94`) but flips sign (`-0.95`) on `1/6` seeds or reduced PC counts, and `Dentate Gyrus` (`-0.61`) and `Gastrulation Full 89k` (`-0.06`) require a known root or timepoints for reliable orientation.
2. **Static-null scope & small-sample variance:** Convex-solid abstention targets **isotropic** convex solids (2-D disks, squares, 3-D cubes; anisotropic `2:1` rectangles intentionally retain developmental sheet sensitivity). Connected static tissues with very small cell counts (`700`-cell `pbmc68k_reduced`) abstain on `2/5` seeds, whereas `2,638`-cell `pbmc3k_processed` abstains on `5/5` seeds. Sparse i.i.d. 1-D curves (`N = 60–300`) can fragment into multiple components (causing sign flips on unrooted sub-components) unless sampled more densely.
3. **Closed-cycle recall vs. open-arc precision:** Graph-bridged open-arc filtering cuts `330°` open-arc false cycles sharply (`1, 0, 4, 9 / 24` at noise `0.05–0.20` vs `3, 14, 21, 22 / 24` in `v0.1.0`), while recovering `4–5 / 8` on small `N = 400` rings and `13/25` across `30°–90°` (`1–10%`-density) sparse-sector rings (`8/8` for `N >= 2,500` rings).
4. **Minor `v0.2.0` regressions vs. `v0.1.0`:** Annulus with outlier bridge (`0.945` $\to$ `0.904`), unrooted Dentate Gyrus (`-0.164` $\to$ `-0.610`), and synthetic Y-bifurcation terminal count (`2` $\to$ `3` tips, while Spearman `0.997` and fate correlation `0.925` improved).
5. **External velocity gating without time labels:** $\cos^2$ alignment rejects inverted velocity when `time_labels` are provided ($w = 0$); without time labels, the within-landmark SNR gate cannot detect a globally coherent sign-inverted velocity field.
6. **Conformal $p_{\text{ID}}$ calibration at small $N$ & CPU runtime on 10–16D atlases:** $p_{\text{ID}}$ is mildly anti-conservative below $N \approx 2,000$ (`~8–9%` below `0.05`), converging cleanly by $N = 20,000$. Very high-dimensional multi-organ atlases (`Erythroid`, `E7.5`, `89k` Gastrulation) reach the `2,400` landmark guard (`15–51 s` on CPU; `49 s` for `Erythroid` multi-timepoint; `~4 s` on H100 GPU at 1M cells).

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
