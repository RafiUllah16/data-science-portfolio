# When prediction intervals stop working: an online conformal experiment under distribution shift

**Rafi Ullah · 6 December 2026 · Statistics, time series, and uncertainty quantification**

Prediction intervals often look reliable until a time series changes. This experiment asks a practical question: if the forecasting model is held fixed and the uncertainty in its observations shifts, how quickly can an interval-calibration procedure recover a 90% empirical coverage rate? The comparison deliberately isolates interval calibration from model retraining.

This is a numerical methods study using synthetic, fully specified time series. It is not a new conformal algorithm, nor a demonstration of coverage guarantees for arbitrary data streams. All reported measurements come from locally executed code. The self-contained notebook can be run on Kaggle without a dataset upload or credentials.

## Design

A deterministic two-frequency signal is treated as the point forecast. The observed response adds Gaussian AR(1) innovations (coefficient 0.25), scaled by a time-dependent standard deviation; in one scenario it also receives an unmodelled bias. The first 240 observations form the calibration sample. The next 720 are predicted sequentially. In each of 30 random seeds, the three interval methods use exactly the same observations.

The four predeclared scenarios are:

| Scenario | Test-period change |
|---|---|
| Stable | Constant noise scale 0.65; no bias |
| Abrupt variance | Scale jumps from 0.65 to 1.65 after 240 test observations |
| Gradual variance | Scale rises linearly from 0.65 to 1.65 over the test horizon |
| Bias and variance | After 240 test observations the noise scale becomes 1.25 and the target shifts by +0.95 |

Intervals are symmetric around the same fixed point prediction, so differences arise only from the estimated uncertainty. Methods use a target miscoverage of 0.10:

1. **Fixed split:** compute the finite-sample corrected 90% absolute-residual quantile on the initial 240 calibration values and never update it.
2. **Rolling:** recompute the corrected 90% quantile from the latest 160 *already observed* residuals.
3. **Rolling + ACI:** use the latest 160 residuals, but adapt the target quantile level after each response is revealed, with a preselected learning rate of 0.015. The working miscoverage level is clipped to [0.01, 0.50] to keep the numerical experiment finite. This is a bounded **ACI-style heuristic**, not an implementation of the unrestricted theoretical guarantees.

All intervals are issued before their corresponding outcomes are revealed. Future observations are inaccessible to the procedure. Calibration length, window, learning rate, synthetic scenario definitions, random seeds, and metrics were fixed before measurement; hyperparameters were not optimized on test outcomes.

## Results

The table reports mean empirical coverage, mean full interval width, and average absolute error of the coverage rate over consecutive blocks of 90 observations. Results average 30 independently generated streams per scenario.

| Scenario | Method | Coverage | Mean width | Mean absolute block coverage gap |
|---|---|---:|---:|---:|
| Stable | Fixed split | 90.09% | 2.138 | 0.0263 |
| Stable | Rolling | 90.06% | 2.144 | 0.0244 |
| Stable | Rolling + ACI | 90.04% | 2.165 | 0.0185 |
| Abrupt variance | Fixed split | 62.45% | 2.138 | 0.2829 |
| Abrupt variance | Rolling | 86.97% | 4.026 | 0.0476 |
| Abrupt variance | Rolling + ACI | 89.98% | 4.479 | 0.0249 |
| Gradual variance | Fixed split | 66.52% | 2.138 | 0.2364 |
| Gradual variance | Rolling | 86.61% | 3.458 | 0.0388 |
| Gradual variance | Rolling + ACI | 89.85% | 3.830 | 0.0175 |
| Bias and variance | Fixed split | 62.58% | 2.138 | 0.2816 |
| Bias and variance | Rolling | 86.74% | 3.880 | 0.0495 |
| Bias and variance | Rolling + ACI | 89.94% | 4.251 | 0.0242 |

For abrupt variance change, the average reduction in block coverage error from fixed calibration to rolling + ACI was 0.2580 (paired bootstrap 95% interval: 0.2480 to 0.2678). The intervals widen substantially as their coverage improves. A system that reports accuracy without interval width would hide this cost. The bootstrap uncertainty reflects variation between the 30 simulated streams, not uncertainty about the scientific correctness of the simulation assumptions.

![Coverage by 90-observation windows](results/coverage_by_block.svg)

![Coverage versus width](results/tradeoff.svg)

## Reproduction

Use Python 3.10+:

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v test_study.py
```

The script writes `results/trials.csv` (all 360 replicate-method comparisons), `results/windows.csv` (90-observation coverage windows), `results/summary.csv` (bootstrap intervals), `results/paired_comparisons.csv`, and `results/single_stream.csv` (one trace per method and scenario), together with two figures. The notebook `online_conformal_shift.ipynb` runs the same study from a single Kaggle code cell, without a separate dataset or file dependency.

**Validation:** Six unit tests passed on 6 December 2026. They check corrected order statistics, invalid inputs, reproducibility, the calibration period, output structure, and a direct no-future-leakage perturbation test. These checks are necessary, not sufficient, for a claim of overall implementation correctness.

## Interpretation and limitations

This work illustrates a coverage–width tradeoff, not universal superiority of one method. A fixed calibration interval works on the stable stream, but becomes inadequate when the scale increases. A moving residual window adjusts slowly; adding ACI-style feedback brings average coverage close to 90%, at the cost of greater width. These differences are conditional on the simulation choices.

The study has deliberately simple synthetic observations, a point forecaster that knows the deterministic signal, only one autocorrelation setting, one learning rate, one window length, and 30 streams per scenario. The oracle mean removes model-estimation difficulty; practical forecasting systems would be harder. The residuals are serially dependent, and an adaptive, clipped procedure does not inherit finite-sample exchangeability guarantees. Long-run average coverage does not itself imply conditional coverage for every regime or short time window. The scenario recipes are not empirical probability models for any real application. Future work should use real public time-series datasets with strictly chronological train/calibration/test partitions, sensitivity analysis across window sizes and adaptation rates, and stronger online conformal baselines (including the dynamically tuned ACI method of Gibbs & Candès 2024).

## Literature and data provenance

- Gibbs, I. and Candès, E. (2021). [Adaptive Conformal Inference Under Distribution Shift](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html). *NeurIPS 34*.
- Zaffran, M., Féron, O., Goude, Y., Josse, J. and Dieuleveut, A. (2022). [Adaptive Conformal Predictions for Time Series](https://proceedings.mlr.press/v162/zaffran22a.html). *ICML*, PMLR 162.
- Gibbs, I. and Candès, E. (2024). [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://jmlr.org/beta/papers/v25/22-1218.html). *Journal of Machine Learning Research*, 25(162).
- Angelopoulos, A. N., Barber, R. and Bates, S. (2024). [Online conformal prediction with decaying step sizes](https://proceedings.mlr.press/v235/angelopoulos24a.html). *ICML*, PMLR 235.

**Data:** entirely synthetic, generated from the equations and fixed seeds in `study.py`. No private data, external downloads or Kaggle competition data were used. This notebook is Kaggle-ready but a Kaggle upload, execution, or submission is **not** claimed.

**Author:** Rafi Ullah · [GitHub](https://github.com/RafiUllah16) · [Kaggle](https://www.kaggle.com/raffiiullah)
