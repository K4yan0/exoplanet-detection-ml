---
title: "When Robust Scaling Becomes a Representation Shift: An Empirical Study of Z-Score and MAD Normalization for TESS Transit Classification"
description: "Why replacing Z-score normalization with MAD scaling without retraining induces a representation shift in a 1D Ternary CNN, triggering an eclipsing binary collapse in TESS transit classification."
pubDate: 2026-12-08
tags: ["Astrophysics", "Machine Learning", "TESS", "Data Normalization", "Representation Shift"]
coverImage: "/portfolio/images/exoplanets/TESS.jpg"
coverCredit: "Artist impression of the TESS spacecraft. NASA"
---

> **Interactive Engineering Platform:** Explore the live dashboard, 1D Grad-CAM visualizer, and pipeline architecture in the [Exoplanet ML Project Showcase](/portfolio/projects/exoplanet-ml).
>
> **Flagship Research Paper:** For the core paper on the Calibrated Ternary CNN, Monte Carlo Dropout uncertainty, and causal EB ablation, see [An XAI-Driven, Uncertainty-Aware Ternary Triage Engine](/portfolio/blog/exoplanet-research).

*🔗 Source Code: [github.com/K4yan0/exoplanet-detection-ml](https://github.com/K4yan0/exoplanet-detection-ml) (Reference commit: `bd58e67bb7afb16ba8ff46c918ddf60d53627409`)*

## 1. Abstract
In machine learning for astronomical time series, robust scaling is routinely proposed as an antidote to heavy-tailed outliers such as stellar flares. Replacing standard **Z-score normalization** with **Median Absolute Deviation (`MAD * 1.4826`)** scaling therefore appears to be an attractive drop-in upgrade for TESS exoplanet transit classification.

In this controlled empirical study on the frozen **Ternary 1D CNN** and strictly held-out **test split ($N = 135$ curves, 90 unique TICs)**, we show that substituting `MAD * 1.4826` for Z-score normalization without retraining triggers a statistically significant representation shift (McNemar exact binomial $p = 0.001831$). Overall accuracy drops by **8.89 percentage points** (from **74.81%** to **65.93%**, 95% TIC-cluster bootstrap CI: `[-14.64, -3.65]` pts), expected calibration error (ECE) degrades from **5.28%** to **9.49%**, and mean predictive standard deviation (`np.std` across 50 MC-Dropout passes) increases from **0.0571** to **0.0738**. Crucially, Integrated Gradients (IG) diagnostics reveal the exact mechanism of failure: the accuracy loss is overwhelmingly driven by an **Eclipsing Binary (EB) F1 collapse of -21.58 points** (**0.8312 $\rightarrow$ 0.6154**), as **12 correctly classified EBs** lose out-of-eclipse attribution energy (**60.34% $\rightarrow$ 40.67%**) and shift **+19.67 percentage points** toward the central eclipse (`[900, 1100]`), causing **10 of 12** to flip into false-positive **Planet** predictions.

## 2. Why Normalization Matters for Transit Classification
The Transiting Exoplanet Survey Satellite (TESS) records continuous single-sector photometry spanning ~27 days per sector. Prior to 1D CNN inference, each Savitzky-Golay flattened (`window_length=101`), phase-folded, 2,000-bin light curve must be normalized to a dimensionless scale.

### The Z-Score Baseline (`TERNARY_V1` Training Contract)
Our frozen reference model (`data/models/exoplanet_cnn_v2_ternary.keras`) was trained exclusively on per-sample Z-score standardized inputs:
$$ z = \frac{x - \mu}{\sigma + 10^{-8}} $$
where $\mu$ and $\sigma$ are the per-sample mean and standard deviation across the 2,000 phase bins, with no outlier clipping (`outlier_removal = false`). Because $\sigma$ reflects the total variance across the entire phase curve—including deep eclipses and flares—large flux excursions increase $\sigma$ and compress the normalized amplitude of shallower features.

### The MAD Hypothesis
To prevent extreme outliers or flares from inflating the scale denominator, we tested replacing Z-score normalization at inference time with Gaussian-consistent **Median Absolute Deviation (MAD)** scaling:
$$ \text{MAD}(X) = \text{median}\left(|x_i - \text{median}(X)|\right) $$
$$ x_{\text{robust}} = \frac{x - \text{median}(X)}{\text{MAD}(X) \times 1.4826} $$
where the factor $1.4826$ matches the standard deviation of a normal distribution. **Hypothesis:** Because MAD is anchored to the median out-of-transit noise floor rather than extreme excursions, it should preserve transit contrast on active stars and maintain or improve planetary recall.

## 3. Experimental Design and Controls
To isolate the normalization transform as the sole independent variable, we evaluated both scalings on the identical frozen model, identical held-out `test` cohort ($N = 135$, **90 unique TICs**: 45 Noise, 45 Planet, 45 EB), identical 50-pass MC-Dropout seed (`random_seed = 42`), and identical backend logit Temperature Scaling ($T = 1.3986$, fitted exclusively on `val_cal`):

```mermaid
flowchart LR
    A[Raw TESS SPOC Sector] --> B(SG101 Polynomial Filter)
    B --> C(Phase Folding)
    C --> D(2,000 Phase Bins)

    D -->|Training Contract| E[Per-Sample Z-Score]
    E --> G{Frozen 1D CNN + T=1.3986}

    D -->|Intervention| F["MAD * 1.4826 Scaling"]
    F --> G

    G --> H[50-Pass MC-Dropout]
    H --> I[Bootstrap CIs + McNemar + XAI]
```

| Experimental Component | Z-Score Baseline | MAD Intervention |
| :--- | :--- | :--- |
| **Test Cohort (`test` split)** | $N = 135$ (90 TICs; 45/45/45) | Identical |
| **Sectors / Detrending** | 1 SPOC sector / SG `window_length=101` | Identical |
| **Phase Bins / Clipping** | 2,000 bins / None | Identical |
| **Model Weights & Temperature** | Frozen v2 CNN / $T = 1.3986$ on logits | Identical |
| **MC-Dropout Protocol** | 50 passes (`seed = 42`), `np.std` | Identical |
| **Independent Variable** | **Z-Score ($\mu, \sigma$)** | **`MAD * 1.4826`** |

Statistical uncertainty was quantified via **2,000 cluster-bootstrap resamples grouped by unique TIC ID** (preserving within-star `Planet`+`Noise` pairing), and paired classification agreement was tested using **McNemar's exact binomial test** (`docs/reports/zscore_vs_mad_v2_evaluation.json`).

## 4. Z-Score vs. MAD Results (`test`, $N = 135$)
**Observation:** The intervention decisively rejected our hypothesis. Rather than improving planetary recall, `MAD * 1.4826` degraded overall accuracy, ROC-AUC, and Planet F1—and caused a disproportionate collapse in Eclipsing Binary recognition:

| Metric (Calibrated, $T = 1.3986$) | Z-Score [95% CI] | MAD $\times 1.4826$ [95% CI] | $\Delta$ (MAD $-$ Z) [95% CI] |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **0.7481** `[0.6794, 0.8112]` | **0.6593** `[0.5814, 0.7368]` | **-0.0889** `[-0.1464, -0.0365]` |
| **ROC-AUC (Weighted OvR)** | **0.8944** `[0.8460, 0.9339]` | **0.8467** `[0.7928, 0.8911]` | **-0.0477** `[-0.0814, -0.0185]` |
| **EB F1** (`EB (2)`) | **0.8312** | **0.6154** | **-0.2158** |
| **Planet F1** (`Planet (1)`) | **0.6250** `[0.4922, 0.7391]` | **0.5556** `[0.4198, 0.6739]` | **-0.0694** `[-0.1343, -0.0046]` |
| **Noise F1** (`Noise (0)`) | **0.7788** | **0.7652** | **-0.0135** |

- **Paired McNemar's Test:** Out of 135 test curves, both regimes agreed on 88 correct and 33 incorrect predictions, while **13 curves were classified correctly only under Z-score** versus **1 curve only under MAD** (14 discordant pairs; continuity-corrected $\chi^2 = 8.6429$, exact binomial **$p = 0.001831$**).
- **Asymmetric Class Breakdown:** `Noise` and `Planet` recall remain identical under both scalings (`Noise` 44/45 = `0.9778`; `Planet` 25/45 = `0.5556`), leaving `Noise F1` nearly unchanged (-1.35 points). The entire accuracy drop (-8.89 points) originates in the **Eclipsing Binary class**, where EB recall plunges from **0.7111 (32/45)** to **0.4444 (20/45)** (-21.58 F1 points) and **10 misclassified EBs spill directly into `Planet`**, dragging `Planet` precision down from `0.7143` to `0.5556`.

## 5. Calibration, Uncertainty & Mechanism of the EB Collapse
### Calibration and Predictive Standard Deviation (`np.std`)
Because Temperature Scaling ($T = 1.3986$) was calibrated on Z-scored `val_cal` logits, shifting the input scaling at test time also degrades probability reliability and increases epistemic dispersion across the 50 MC-Dropout passes:

| Reliability / Uncertainty Metric (Calibrated) | Z-Score [95% CI] | MAD $\times 1.4826$ [95% CI] | $\Delta$ (MAD $-$ Z) [95% CI] |
| :--- | :---: | :---: | :---: |
| **Expected Calibration Error (ECE, 10 bins)** | **0.0528** `[0.0376, 0.1281]` | **0.0949** `[0.0580, 0.1879]` | **+0.0421** `[-0.0329, +0.1124]` |
| **Multiclass Brier Score** | **0.3550** `[0.2915, 0.4242]` | **0.4572** `[0.3733, 0.5485]` | **+0.1022** `[+0.0455, +0.1712]` |
| **Mean Predictive Std Dev (`np.std`, 50 passes)** | **0.0571** `[0.0522, 0.0610]` | **0.0738** `[0.0644, 0.0836]` | **+0.0168** `[+0.0075, +0.0276]` |

Under Z-score normalization, mean predictive standard deviation (`np.std`) is **0.0534** on correct predictions versus **0.0679** on incorrect predictions. Under `MAD * 1.4826`, uncertainty on incorrect predictions spikes to **0.1041** (vs **0.0582** on correct predictions), confirming heightened model confusion on the out-of-distribution representation. *(Note: uncalibrated ECE also degrades from `0.0764` under Z-score to `0.1648` under MAD.)*

![Predictive Uncertainty: Z-Score vs MAD](/portfolio/images/exoplanets/mad_uncertainty_plot.png)
*Figure 1: Mean predictive standard deviation (`np.std`) across 50 MC-Dropout passes increases significantly under `MAD * 1.4826` scaling (+0.0168, 95% CI `[+0.0075, +0.0276]`), concentrated in misclassified targets.*

### Proven Mechanism of the EB Collapse (Integrated Gradients Diagnostic)
To uncover *why* 12 correctly classified EBs fail under `MAD * 1.4826` (**10/12 flipping to false-positive `Planet` and 2/12 to `Noise`**), we computed pre-softmax **Integrated Gradients** (`m_steps = 300`, zero baseline) on both Z-score and MAD-scaled inputs (`docs/reports/xai_consensus_v2.json`, Experiment 2). Quadrature convergence was verified via the IG completeness axiom, yielding a median relative completeness error of **0.18%** under both Z-score (`0.00178`) and MAD (`0.00180`) on the 12 flipped EBs (with bounded absolute error: max `0.0139` under Z-score and `0.0998` under `MAD * 1.4826`; Z-score mean relative error `2.12%`, max `20.36%` near the decision boundary).

**Observation on the 12 Flipped EBs (`Z-correct` $\rightarrow$ `MAD-wrong`):**
- **Out-of-Eclipse Attribution Energy (`bins outside [900, 1100]`):** Drops sharply from **60.34%** (median `54.81%`) under Z-score to **40.67%** (median `40.98%`) under `MAD * 1.4826` (**-19.67 percentage points**).
- **Central Eclipse Attribution Energy (`bins [900, 1100]`):** Jumps symmetrically by **+19.67 percentage points**, surging from **39.66%** under Z-score to **59.33%** under `MAD * 1.4826`, while normalized Shannon entropy contracts from **0.8215** to **0.6963** (-0.1252).
- By contrast, on the **20 stable EBs** that remain correctly classified under both scalings, out-of-eclipse IG attribution starts higher under Z-score (**71.76%**) and retains **62.37%** under `MAD * 1.4826` (central `[900, 1100]` rises more modestly from `28.24%` to `37.63%`).

**Interpretation:** In eclipsing binaries with prominent deep dips or tidal modulations, the global standard deviation $\sigma$ is larger than the median-anchored scale `MAD * 1.4826`. Switching to `MAD * 1.4826` rescales the central primary eclipse to a much larger negative amplitude relative to the baseline; evaluated by a CNN whose weights were fitted to Z-scored amplitude distributions, this shift concentrates gradient attribution onto the central primary dip (+19.67 pts) at the expense of the subtle out-of-eclipse binary cues (secondary eclipses and continuous phase variations). Stripped of out-of-eclipse evidence, the CNN classifies **10 of the 12** affected EBs as isolated **Planetary transits**.

![Mechanism of MAD-Induced EB Collapse](/portfolio/images/exoplanets/mad_eb_flip_ig.png)
*Figure 2: Mechanism of the MAD-induced EB collapse (`docs/assets/mad_eb_flip_ig.png`). Left: cohort-level `|IG|` energy redistribution across the 12 flipped test EBs (out-of-eclipse attribution dropping from 60.34% to 40.67%, while central `[900, 1100]` energy surges from 39.66% to 59.33%, +19.67 pts). Right: concrete test example `TIC 387178621`, where $P(\text{EB})$ collapses from 95.07% (correct EB) to 8.00% (flipped to false-positive Planet) as central `[900, 1100]` IG energy increases from 47.55% to 93.57%.*

## 6. Quantitative Grad-CAM Analysis Across Test Planets ($N = 45$)
To test whether `MAD * 1.4826` also disrupts spatial localization on genuine planetary transits, we evaluated pre-softmax **Grad-CAM** across all **45 Planets** in the `test` split (`docs/reports/gradcam_zscore_vs_mad_v2.json`) at both the first (`conv1d`) and final (`conv1d_2`) convolutional layers:

| Conv Layer | Regime | `[900, 1100]` Energy (Mean $\pm$ Std) | `[850, 1150]` Energy (Mean) | Normalized Shannon Entropy | Paired Pearson $r$ (Mean / Median) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`conv1d`** | Z-Score | **17.07%** $\pm$ 18.73% | 21.34% | **0.8939** $\pm$ 0.0658 | `0.9105` / `0.9738` |
| **`conv1d`** | `MAD * 1.4826` | **12.20%** $\pm$ 8.18% | 16.72% | **0.9151** $\pm$ 0.0173 | — |
| **`conv1d_2`** | Z-Score | **8.06%** $\pm$ 3.78% | 12.96% | **0.9633** $\pm$ 0.0394 | **`0.9512`** / `0.9936` |
| **`conv1d_2`** | `MAD * 1.4826` | **7.97%** $\pm$ 3.28% | 12.79% | **0.9711** $\pm$ 0.0255 | — |

**Observation & Interpretation:** On planetary transits, the early feature extractor (`conv1d`) exhibits a mild spatial diffusion under `MAD * 1.4826`—central `[900, 1100]` energy decreases from **17.07% to 12.20%** and normalized Shannon entropy rises from **0.8939 to 0.9151**—whereas the deeper convolutional layer (`conv1d_2`) remains **virtually invariant** (`8.06%` vs `7.97%`, mean paired Pearson **$r = 0.9512$**, median `0.9936`). Figure 3 illustrates this behavior on a representative test planet (**TIC 91555165**). Thus, `MAD * 1.4826` does not erase planetary transit localization (Planet recall remains `0.5556`); rather, its decisive failure mode is the representation shift on **Eclipsing Binaries**, where amplitude rescaling overwhelms out-of-eclipse binary features.

![Grad-CAM Comparison: Z-Score vs MAD](/portfolio/images/exoplanets/mad_gradcam_comparison.png)
*Figure 3: 2 × 2 Grad-CAM comparison on representative test planet `TIC 91555165` comparing Z-score (left) vs `MAD * 1.4826` (right) across depth: row 1 shows early layer `conv1d` (cohort $N = 45$ mean $r = 0.9105$), and row 2 shows deep layer `conv1d_2` (cohort $N = 45$ mean $r = 0.9512$).*

## 7. What This Experiment Proves / Does Not Prove

> [!IMPORTANT]
> **Scope & Limitations (No Native MAD Retraining):**
> This experiment does **not** prove that MAD normalization is intrinsically inferior to Z-score normalization for exoplanet transit detection.
>
> It proves that substituting `MAD * 1.4826` for Z-score normalization **at inference time without retraining the CNN** induces a statistically significant representation shift ($p = 0.001831$), collapsing Eclipsing Binary F1 by 21.58 points, inflating Planet false positives, and degrading calibration (ECE `5.28%` $\rightarrow$ `9.49%`) and predictive standard deviation (`0.0571` $\rightarrow$ `0.0738`).
>
> Training a dedicated CNN natively on `MAD * 1.4826`-normalized light curves from scratch remains a separate experimental question.

## 8. Conclusion & Reproducibility
Even mathematically well-motivated robust estimators can act as harmful distribution shifts when swapped into a frozen neural pipeline. Here, replacing Z-score normalization with `MAD * 1.4826` altered the relative amplitude between central eclipses and out-of-eclipse modulations, shifting Integrated Gradients attribution onto the primary dip (+19.67 pts) and causing Eclipsing Binaries to masquerade as planetary transits.

All numbers, confidence intervals, 300 DPI figures, and XAI diagnostics in this study are deterministically reproducible (`random_seed = 42`) from commit `bd58e67bb7afb16ba8ff46c918ddf60d53627409`:
- **Reproducibility Manifest:** `docs/manifests/v2_reproducibility_manifest.json`
- **Frozen Dataset & Splits:** `data/tess_ml_arrays/tess_dataset_ternary.npz` (SHA-256 `f874b8f411c7f3ad951b506c551ebce6491a5333b790c3d8f501d4a0e9cf7393`), `docs/manifests/dataset_splits_v2.json` (SHA-256 `d75ea074b335644ac609a330f351810b8a2967028eda0866527b695ff28e7263`)
- **Evaluation Reports:** `docs/reports/zscore_vs_mad_v2_evaluation.json`, `docs/reports/gradcam_zscore_vs_mad_v2.json`, and `docs/reports/xai_consensus_v2.json`
- **Data Reconstruction Note:** Binary artifacts under `data/` are `.gitignored` to keep the repository lightweight, but are deterministically reconstructible from NASA MAST and VizieR via `src/pipeline/fetch_targets.py`, `src/pipeline/fetch_eb_targets.py`, `src/pipeline/build_ternary_dataset.py`, `src/pipeline/train_model.py`, and `src/pipeline/calibrate_model.py`.

---

### Related Research & Engineering
* **[Exoplanet ML Project Architecture & Dashboard](/portfolio/projects/exoplanet-ml)**
* **[Core Research Paper: Calibrated Ternary Triage Engine & Epistemic Uncertainty](/portfolio/blog/exoplanet-research)**
