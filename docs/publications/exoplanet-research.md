---
title: "An XAI-Driven, Uncertainty-Aware Ternary Triage Engine for Exoplanet Detection"
description: "A calibrated 1D Ternary CNN triage engine for single-sector TESS light curves, validated with pre-softmax XAI consensus, causal ablation, and Monte Carlo Dropout."
pubDate: 2026-12-08
tags: ["Explainable AI", "Astrophysics", "Machine Learning", "TESS", "Model Calibration"]
coverImage: "/portfolio/images/exoplanets/TESS.jpg"
coverCredit: "Artist impression of the TESS spacecraft. NASA"
---

> **Interactive Engineering Platform:** Explore the live web application, 1D Grad-CAM visualizer, and pipeline architecture in the [Exoplanet ML Project Showcase](/portfolio/projects/exoplanet-ml).
>
> **Companion Research:** For an empirical investigation of statistical preprocessing and representation shift on this exact frozen model and test split, see [When Robust Scaling Becomes a Representation Shift (Z-Score vs. MAD)](/portfolio/blog/mad).

*🔗 Source Code: [github.com/K4yan0/exoplanet-detection-ml](https://github.com/K4yan0/exoplanet-detection-ml) (Reference commit: `bd58e67bb7afb16ba8ff46c918ddf60d53627409`)*

## 1. Abstract
Classical Box-Least Squares (BLS) transit searches frequently confuse planetary transits with astrophysical false positives—most notably Eclipsing Binaries (EBs), whose primary eclipses can mimic deep planetary dips. This study presents an automated Ternary Triage Engine built on a 1D Convolutional Neural Network (CNN) trained to classify phase-folded single-sector TESS SPOC light curves into three mutually exclusive regimes: **Noise (0)**, **Planet (1)**, and **Eclipsing Binary (2)**.

After resolving a Barycentric TESS Julian Date (BTJD) epoch-offset bug that raised EB primary-eclipse centering from **8.1% to 68.6%** and enforcing a leak-free, TIC-grouped three-way split across **890 light curves (590 unique TICs)**, the model achieves **74.81% accuracy** and **0.8944 weighted OvR ROC-AUC** on the strictly held-out test set ($N = 135$, 90 TICs), with an expected astrophysical performance hierarchy (**EB F1 = 0.8312**, **Noise F1 = 0.7788**, **Planet F1 = 0.6250**). Backend Temperature Scaling ($T = 1.3986$, fitted exclusively on `val_cal` pre-softmax logits) reduces test Expected Calibration Error (ECE) from **7.64% to 5.28%**, while 50-pass Monte Carlo Dropout (`np.std`) separates correct (**0.0534**) from incorrect (**0.0679**) predictions. Finally, unified pre-softmax Explainable AI (XAI) consensus across all 45 test Planets reveals strong spatial agreement between Integrated Gradients and SHAP ($r = 0.8701$), and a systematic counterfactual ablation across all 32 correctly classified test EBs under both `zero` and `gaussian_mad` infill demonstrates a **double dissociation** between primary-eclipse (`Noise` flips) and out-of-eclipse (`Planet` flips) features.

## 2. Data Acquisition & Preprocessing Methodology
The production inference pipeline (`src/core/astronomy.py`) and dataset builder (`src/pipeline/build_ternary_dataset.py`) ingest TESS Simple Prerelease Object Catalog (SPOC) light curves via `lightkurve` from the NASA MAST archive (with local FITS caching during dataset generation) under the frozen **`TERNARY_V1` preprocessing contract**:

1. **Single-Sector Ingestion & Corrupted-Flux Filtering:** Exactly **1 SPOC sector** (`sectors_used = 1`) is processed per target. Light curves with fewer than 200 valid points after `remove_nans()` or a non-positive median flux ($\text{median}(\text{flux}) \le 0$) are dropped prior to detrending to prevent flux inversion during normalization.
2. **Savitzky-Golay Polynomial Detrending:** Low-frequency stellar variability (e.g., rotational spot modulation) is attenuated using `lightkurve`'s `flatten(window_length=101)`—a **Savitzky-Golay polynomial filter** (`window_length=101`), rather than a spline—preserving narrow transit morphologies while flattening slow stellar baselines.
3. **BLS Periodogram & Phase-Folding:** During live inference, `to_periodogram(method='bls')` evaluates a discrete **100,000-point grid** (`20,000` period grid points $\times$ `5` trial durations from `0.02` to `0.20` days, `frequency_factor=500`) over `[1.0, max_period]` days, where `max_period = max(10.0, min(time_span / 2, 60.0))`. On a standard ~27-day single TESS sector, this bounds the searchable period to **~13.5 days**. During supervised dataset generation, confirmed planets and EBs are folded at their catalog orbital period and BTJD epoch, whereas synthetic `Noise (0)` curves are produced by folding planet light curves at a mismatched period (`1.345 * period`) and half-period-shifted epoch (`epoch + 0.5 * period`).
4. **Uniform 2,000-Bin Resampling:** Each phase-folded curve is binned into **2,000 phase bins** (`bins=2000`), with bidirectional linear interpolation for empty/NaN bins (and linear resampling to 2,000 bins in inference if `lightkurve` drops empty edge bins).
5. **Per-Sample Z-Score Normalization (No Clipping):** No outlier removal (`outlier_removal = false`) and no asymmetric clipping are applied. Each 2,000-point curve is standardized independently via $z = (x - \mu) / (\sigma + 10^{-8})$. In live MAST inference (`src/core/inference.py`), a downstream heuristic guardrail (`np.max(X_scaled) > 10.0`) flags extreme unclipped stellar flares for manual inspection.

```mermaid
flowchart LR
    A["1 SPOC Sector"] --> B["Filter: median > 0 & len >= 200"]
    B --> C["Savitzky-Golay (101)"]
    C --> D["BLS Grid (100k pts)"]
    D --> E["Phase Binning (2,000 bins)"]
    E --> F["Per-Sample Z-Score"]
    F --> G["1D CNN (16 -> 32 -> 64)"]
    G --> H["Logits / T = 1.3986"]
    H --> I["MC-Dropout (50 passes) + XAI Consensus"]
```

![Raw vs Detrended Light Curve](/portfolio/images/exoplanets/raw_vs_detrended.png)
*Figure 1: Reproducible single-sector TESS preprocessing (`TIC 261136679`, 1 SPOC sector, frozen v2 cohort, `src/pipeline/generate_preprocessing_figure.py`) comparing raw PDCSAP/SAP flux (top) and Savitzky-Golay polynomial detrending (`window_length=101`, bottom).*

## 3. Dataset Curation, BTJD Epoch Fix & Leak-Free Split
### Architecture & Training Protocol
To distinguish planetary transits from Eclipsing Binaries and folded noise without hand-crafted morphological thresholds, we train a 1D CNN (`src/pipeline/train_model.py`) taking inputs of shape `(2000, 1)`:
- Three sequential convolutional blocks: `Conv1D(16, kernel_size=5, relu)` $\rightarrow$ `MaxPooling1D(2)`, `Conv1D(32, 5, relu)` $\rightarrow$ `MaxPooling1D(2)`, and `Conv1D(64, 5, relu)` $\rightarrow$ `MaxPooling1D(2)`.
- Classification head: `Flatten()` $\rightarrow$ `Dense(64, relu)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense(3, softmax)`.
- Optimization: `adam` with `sparse_categorical_crossentropy` and `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)` monitored exclusively on the validation-calibration split (`val_cal`).

### Resolution of the BTJD Epoch Offset Bug
**Observation:** During dataset auditing (`dc1f7b88`), we identified a coordinate-system mismatch in EB target acquisition (`src/pipeline/fetch_eb_targets.py`). The VizieR Villanova TESS Eclipsing Binary Catalog (`J/ApJS/258/16`) already reports primary eclipse epochs (`BJD0`) in **BTJD** (~1324–1610), whereas the legacy acquisition script subtracted `2457000.0` unconditionally—producing negative epochs and shifting EB primary eclipses out of phase center.
**Result:** Guarding the conversion (`epoch - 2457000.0` only when `epoch > 2400000.0`) increased the empirical fraction of EB flux minima (`argmin`) centered within the `[900, 1100]` phase window from **8.1% to 68.6%**, ensuring consistent phase alignment across the **890-curve** dataset (`data/tess_ml_arrays/tess_dataset_ternary.npz`, **590 unique TICs**: `0_noise`: 300, `1_planet`: 300, `2_eb`: 290).

### TIC-Grouped Three-Way Split
Because each confirmed planet star generates both a `Planet (1)` curve and a mangled-period `Noise (0)` curve sharing the same `tic_id` and stellar noise realization, a naive random split leaks star-specific noise signatures between training and evaluation. We enforce zero TIC overlap using `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` grouped by `tic_id` and frozen in `docs/manifests/dataset_splits_v2.json`:

| Split | Folds | Curves ($N$) | Unique TICs | Noise (0) | Planet (1) | EB (2) | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train`** | 14 (~70%) | 620 | 410 | 210 | 210 | 200 | Model weights & SHAP background |
| **`val_cal`** | 3 (~15%) | 135 | 90 | 45 | 45 | 45 | Early stopping & Temperature Scaling |
| **`test`** | 3 (~15%) | 135 | 90 | 45 | 45 | 45 | Strictly held-out evaluation |

## 4. Test Performance, Calibration & Epistemic Uncertainty
### Held-Out Test Performance (`test`, $N=135$, 90 TICs)
Evaluated on the strictly held-out `test` split with 50-pass calibrated MC-Dropout ($T = 1.3986$), the model achieves **74.81% accuracy** (95% TIC-cluster bootstrap CI: `[0.6794, 0.8112]`), **0.8944 weighted OvR ROC-AUC** (95% CI: `[0.8460, 0.9339]`), and **0.7450 macro F1**:

| Class | Precision | Recall | F1-Score | Support | Confusion Row (`[Noise, Planet, EB]`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Noise (0)** | 0.6471 | 0.9778 | **0.7788** | 45 | `[44, 1, 0]` |
| **Planet (1)** | 0.7143 | 0.5556 | **0.6250** | 45 | `[20, 25, 0]` |
| **EB (2)** | 1.0000 | 0.7111 | **0.8312** | 45 | `[4, 9, 32]` |

**Astrophysical Interpretation:** The per-class hierarchy ($\text{EB F1} = 0.8312 > \text{Noise F1} = 0.7788 > \text{Planet F1} = 0.6250$) reflects the physical signal-to-noise ratio (SNR) regime of single-sector TESS observations. Planetary transits in 27-day single-sector curves exhibit shallower depths and fewer stacked events than eclipsing binaries; consequently, **20 of 45 planets** drop below the network's detection boundary and are conservatively assigned to `Noise`, while **0 of 45 planets** are misclassified as `EB`. Conversely, EBs frequently display deep primary eclipses, secondary eclipses, and continuous ellipsoidal variations, enabling **1.0000 EB precision**, though **9 of 45 EBs** lacking strong out-of-eclipse discriminators are misclassified as `Planet`.

### Backend Temperature Scaling & Monte Carlo Dropout
To provide calibrated probabilities rather than overconfident softmax outputs, **Temperature Scaling** is optimized via SciPy NLL minimization exclusively on the `val_cal` pre-softmax logits ($N = 135$, 90 TICs), yielding $T = 1.3986$ (`data/models/calibration_params.json`; reducing `val_cal` 10-bin ECE from **7.60%** to **5.90%**).

Crucially, in the production inference engine (`src/core/inference.py`), `extract_logits` extracts the raw pre-softmax logits on every forward pass and applies `tf.nn.softmax(logits / temperature)` directly in the backend rather than rescaling post-softmax probabilities. Across **50 Monte Carlo Dropout passes** (`Dropout(0.3)` active at inference), epistemic uncertainty is quantified as the **mean per-class standard deviation (`np.std`)** across the 50 calibrated probability vectors.

On the held-out `test` set:
- **Expected Calibration Error (ECE, 10 bins):** Drops from **7.64%** (`0.0764`) uncalibrated to **5.28%** (`0.0528`, 95% CI: `[0.0376, 0.1281]`) after Temperature Scaling.
- **Multiclass Brier Score:** Improves slightly from **0.3572** to **0.3550** (95% CI: `[0.2915, 0.4242]`) with invariant decision boundaries (accuracy unchanged at `0.7481`).
- **MC-Dropout Standard Deviation (`np.std`):** Averages **0.0571** overall (median `0.0601`; 95% CI: `[0.0522, 0.0610]`), and is systematically lower on correct predictions (**0.0534**) than on misclassified targets (**0.0679**), indicating that elevated dispersion tracks epistemic ambiguity.

![Reliability Diagram & Calibration Curve](/portfolio/images/exoplanets/reliability_diagram_ternary.png)
*Figure 2: 2 × 2 reliability grid comparing the `val_cal` fit split ($N = 135$, ECE improving from 7.60% to 5.90%, top row) and the isolated held-out `test` split ($N = 135$, 50-pass MC-Dropout, ECE improving from 7.64% to 5.28% under backend logit Temperature Scaling $T = 1.3986$, bottom row).*

## 5. Pre-Softmax XAI Consensus & Systematic Causal EB Ablation
### Unified Pre-Softmax XAI Consensus on Test Planets ($N = 45$)
To avoid softmax saturation artifacts, `src/core/xai.py` aligns **Grad-CAM** (`conv1d`), **Integrated Gradients (IG)**, and **SHAP (`GradientExplainer`)** on a shared **pre-softmax logit target** (`logits_model_parity_max_diff = 0.0`). IG uses 300-step trapezoidal quadrature (`m_steps=300`) from a zero baseline, achieving a median relative completeness error of **0.76%** (mean **0.77%**, max **1.35%**) across all **45 test Planets**. SHAP uses a deterministic (`seed=42`, `rseed=42`, repeatability `max_diff = 0.0`) background of **50 `Noise (0)` curves** drawn exclusively from `train`.

Across all 45 test Planets (`docs/reports/xai_consensus_v2.json`):
- **Central Transit Energy (`[900, 1100]`, 10% of phase bins):** All three methods concentrate comparable relative energy in the central transit window: **17.07%** (Grad-CAM `conv1d`), **15.56%** (IG `m=300`), and **15.39%** (SHAP).
- **Spatial Agreement (`|IG|` vs `|SHAP|`):** Fine-grained input attributions exhibit strong positive agreement, with mean Pearson **$r = 0.8701$** (std `0.0244`, median `0.8651`), Spearman **$\rho = 0.6125$** (median `0.6563`), and Top-20% IoU **0.5238** (median `0.5534`). By contrast, `conv1d` Grad-CAM exhibits low pointwise correlation with IG ($r = 0.2270$) and SHAP ($r = 0.2251$), reflecting the coarser spatial resolution of ReLU-rectified convolutional feature maps relative to pointwise gradient attributions.

### Systematic Causal EB Ablation & Double Dissociation ($N = 32$)
To test causally which phase regions drive EB classification—and to rule out artificial step-edge artifacts from hard-zero masking—we evaluated counterfactual masking across **all 32 EBs in `test`** correctly classified under calibrated Z-score MC-Dropout (`docs/reports/eb_ablation_v2.json`, deterministic baseline mean $P_{EB} = 0.9019$, median `0.9938`). Three 200-bin masks were applied under two fill regimes: **`zero`** (`0.0`) and **`gaussian_mad`** (5 draws per mask from $\mathcal{N}(\text{median}_{\text{out}}, (1.4826 \cdot \text{MAD}_{\text{out}})^2)$ matched to each star's out-of-eclipse noise floor):

| Masking Condition (200 bins) | Fill Mode | Mean $\Delta P_{EB}$ | Median $\Delta P_{EB}$ | Flip Out of EB | Flip to Noise (0) | Flip to Planet (1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`central_eclipse_900_1100`** | `zero` | +0.0725 | $5.78 \times 10^{-6}$ | **15.63%** (5/32) | **15.63%** | **0.00%** |
| **`central_eclipse_900_1100`** | `gaussian_mad` | +0.0651 | $4.41 \times 10^{-6}$ | **12.50%** (4/32) | **12.50%** | **0.00%** |
| **`top200_ig_out_of_eclipse`** | `zero` | +0.0289 | +0.0080 | **3.13%** (1/32) | **0.00%** | **3.13%** |
| **`top200_ig_out_of_eclipse`** | `gaussian_mad` | +0.0140 | +0.0006 | **3.13%** (1/32) | **0.00%** | **3.13%** |
| **`random_out_of_eclipse_200`** | `zero` | -0.0010 | +0.0002 | 1.25% | 0.00% | 1.25% |
| **`random_out_of_eclipse_200`** | `gaussian_mad` | +0.0006 | $1.49 \times 10^{-7}$ | 1.88% | 0.00% | 1.88% |

**Observations & Statistical Tests:**
1. **Top-200 IG vs Random Out-of-Eclipse:** Paired Wilcoxon signed-rank tests confirm that masking the Top-200 IG out-of-eclipse bins decreases $P_{EB}$ significantly more than masking a contiguous 200-bin random out-of-eclipse window under both `zero` ($W = 87.0$, **$p = 9.34 \times 10^{-4}$**) and `gaussian_mad` ($W = 146.0$, **$p = 0.0273$**).
2. **Double Dissociation:** Masking `[900, 1100]` causes **12.5%–15.6%** of EBs to flip exclusively to **Noise (0)** and **0%** to **Planet (1)**, whereas masking the Top-200 IG out-of-eclipse bins induces flips exclusively to **Planet (1)** (**3.13%**) and **0%** to **Noise (0)**. Meanwhile, overall $\Delta P_{EB}$ magnitudes between central and Top-200 IG masking are statistically indistinguishable ($p = 0.832$ for `zero`; $p = 0.949$ for `gaussian_mad`).

**Interpretation:** This double dissociation provides causal evidence that the Ternary CNN separates EBs from Planets and Noise using distinct, complementary phase evidence: the primary central dip distinguishes an eclipsing system from flat `Noise`, while the IG-localized out-of-eclipse features (consistent with secondary eclipses or continuous binary phase modulations) distinguish `EB` from `Planet`. Because both the significance over random masking and the dissociated transition directions persist under matched `gaussian_mad` noise infill, the effect is not an artifact of hard-zero step discontinuities.

![Systematic Causal EB Ablation](/portfolio/images/exoplanets/eb_causal_ablation.png)
*Figure 3: Systematic causal ablation across all 32 correctly classified `test` EBs under `zero` clamping (left) and calibrated `gaussian_mad` infill (right). Stacked bars resolve the double dissociation between *Noise* flips (central `[900, 1100]` masking: 15.63% `zero` / 12.50% `gaussian_mad`) and *Planet* flips (Top-200 IG out-of-eclipse masking: 3.13% in both modes, yielding significantly larger $P_{EB}$ drops than random out-of-eclipse windows, Wilcoxon $p = 9.34 \times 10^{-4}$ and $p = 0.0273$).*

> **Exploratory Historical Note (`TIC 185259483`):** Earlier V1 documentation illustrated ablation qualitatively on a single target, **TIC 185259483** (see Figure 4). That single-target observation is retained strictly as an exploratory historical note: in the Villanova catalog, `TIC 185259483` has an ultra-short orbital period of **0.310564 days**, which falls below the 1.0-day lower bound of the live BLS search grid and causes single-sector BLS inference to fold onto a **period alias**. Consequently, single-target perturbation on `TIC 185259483` cannot be generalized; the causal evidence for EB feature learning rests on the 32-star cohort ablation above.
>
> ![XAI Heatmaps for Eclipsing Binary](/portfolio/images/exoplanets/xai_grid_tic185259483.png)
> *Figure 4 (Exploratory V1 Illustration): Legacy single-target XAI visualization on TIC 185259483 (catalog period 0.310564 d, subject to BLS period aliasing below 1.0 d).*

## 6. Scope, Exploratory V0 Notes & Future Work
### Single-Sector Period Ceiling & Exploratory V0 Multi-Sector Notes
Because the frozen v2 pipeline ingests **1 TESS sector** (~27 days) and bounds BLS at `max_period = max(10.0, min(time_span / 2, 60.0))`, its reliable period recovery ceiling is **~13.5 days**.

> **Exploratory Note (Unarchived V0 Multi-Sector Prototype):** Earlier exploratory runs of an unarchived 5-sector prototype (predating the frozen single-sector v2 pipeline and excluded from `docs/manifests/v2_reproducibility_manifest.json`) examined multi-sector edge cases such as **TOI-700 c** (reported orbital period `16.0512` days) and **TOI-1231** (a `40.8093`-day multi-sector gap-aliasing artifact vetoed by the CNN). Those observations are **not** reproducible under the current 1-sector v2 pipeline (`max_period` ~13.5 d) and are reported solely as historical motivation for multi-sector follow-up research.

### Open Challenges & Future Directions
1. **Multi-Sector Long-Period Architectures:** Extending reliable inference beyond the ~13.5-day single-sector limit requires multi-sector datasets and sequence/attention architectures capable of handling inter-sector data gaps without aliasing.
2. **Transit Timing Variations (TTVs):** Strict phase-folding assumes strictly periodic ephemerides; in dynamically interacting multi-planet systems, TTVs smear folded transits, motivating unfolded time-series sequence or attention models.
3. **Grazing Exoplanets:** Shallow, V-shaped grazing planetary transits remain an unresolved edge case because the ternary model associates V-shaped profiles without secondary eclipses near the `Planet`/`EB` boundary.

## 7. Reproducibility & Artifacts
All dataset arrays, frozen TIC-grouped splits, trained weights, calibration parameters, 300 DPI figures, and JSON evaluation reports are archived under commit `bd58e67bb7afb16ba8ff46c918ddf60d53627409` with `random_seed = 42`:
- **Reproducibility Manifest:** `docs/manifests/v2_reproducibility_manifest.json`
- **Dataset (`tess_dataset_ternary.npz`, SHA-256):** `f874b8f411c7f3ad951b506c551ebce6491a5333b790c3d8f501d4a0e9cf7393`
- **Splits (`docs/manifests/dataset_splits_v2.json`, SHA-256):** `d75ea074b335644ac609a330f351810b8a2967028eda0866527b695ff28e7263`
- **Model (`exoplanet_cnn_v2_ternary.keras`, SHA-256):** `cbf18cbcb4d86df9e38743040c0327f9b24f3d99adf44ffd4729e73714f43b39`
- **Calibration (`calibration_params.json`, SHA-256):** `c2cb5f1141c6f43f8f33b30b11d1942057535751e9ed949e603a2b3e0cbfe33e`
- **XAI Consensus Report:** `docs/reports/xai_consensus_v2.json`
- **Causal EB Ablation Report:** `docs/reports/eb_ablation_v2.json`
- **Data Reconstruction Note:** Binary artifacts under `data/` are `.gitignored` to keep the repository lightweight, but are deterministically reconstructible from NASA MAST and VizieR by running `src/pipeline/fetch_targets.py`, `src/pipeline/fetch_eb_targets.py`, `src/pipeline/build_ternary_dataset.py`, `src/pipeline/train_model.py`, and `src/pipeline/calibrate_model.py`.

---

### Related Research & Engineering
* **[Exoplanet ML Project Architecture & Dashboard](/portfolio/projects/exoplanet-ml)**
* **[Companion Paper: Representation Shift & Noise Floor Analysis (Z-Score vs. MAD)](/portfolio/blog/mad)**
