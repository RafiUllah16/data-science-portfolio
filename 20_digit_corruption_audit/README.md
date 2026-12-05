# When digit strokes disappear: a small study of image classification under corruption

**5 December 2026 · Rafi Ullah · Computer vision and statistical learning**

A classifier that identifies clear handwritten digits may fail once parts of an image are missing. Less obvious is what happens to its confidence: does the model recognise uncertainty, and how many images must it decline before its remaining predictions become reliable?

This study measures both questions using a reproducible, modestly sized benchmark. It is an experiment in robustness and selective classification, not a claim to have invented a new recognition algorithm.

## Data and research question

The images come from `sklearn.datasets.load_digits`, a built-in copy of 1,797 samples from the UCI Optical Recognition of Handwritten Digits collection. Each sample has an 8 × 8 grid, integer-valued pixels between 0 and 16, and one of ten labels. No external API or private data is needed. The source material is documented by [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

We ask: **How much predictive accuracy remains when information is removed from an image, and how much coverage is sacrificed when a classifier rejects its least confident predictions?**

The dataset is randomly divided into 1,078 training images, 359 validation images and 360 test images, with class stratification and seed 2026. A logistic regression, radial-basis SVM and random forest are trained on the same clean training set. The test data is never used to fit a model or select a threshold. The SVM ranks first on clean validation accuracy (98.05%). This criterion selects it for the detailed discussion below.

For each fitted classifier, the acceptance threshold is set to the 20th percentile of its maximum predicted class probability on the *clean validation split*. This gives roughly 80% validation coverage. The threshold is then held fixed across clean and damaged test images. The corruption is deterministic and identical for all models, and test labels remain unchanged.

## What was measured

The experiments include independent random pixel erasure (10–40%), additive Gaussian noise, a central 2 × 2 or 3 × 3 missing patch, and Gaussian blur. Each damaged image is clipped back to the original 0–16 pixel range. The study reports accuracy, macro-F1, multiclass Brier score, ten-bin expected calibration error, acceptance coverage, accuracy on accepted samples, high-confidence errors and Wilson 95% confidence intervals for ordinary accuracy. A single fixed corruption sample is used per setting, so the intervals reflect **test-set sampling uncertainty only**, not the variability of possible damage patterns.

### Measured results: pixel erasure

| Pixels erased | SVM accuracy | Random forest accuracy | SVM coverage | SVM accepted images |
|---:|---:|---:|---:|---:|
| 0% | 97.22% | 96.11% | 80.00% | 288 / 360 |
| 10% | 94.72% | 92.50% | 45.00% | 162 / 360 |
| 20% | 89.17% | 88.33% | 19.17% | 69 / 360 |
| 30% | 77.78% | 83.06% | 6.39% | 23 / 360 |
| 40% | 61.94% | 71.11% | 1.67% | 6 / 360 |

Results were produced by running `study.py` with Python, scikit-learn and SciPy on 5 December 2026. The machine-readable measurements for every model and corruption are in `results/metrics.csv`; the selected confidence thresholds and validation scores are in `results/validation.csv`.

The forest retains more ordinary accuracy than the SVM once 30–40% of pixels disappear. However, the comparison should not be treated as a definitive model ranking: the dataset is small, model settings were not exhaustively tuned, and each damage intensity was evaluated with only one deterministic random realisation.

The SVM's acceptance rule is extremely conservative under erasure. By 40%, it accepts only six predictions. All six happen to be correct, but **six correct accepted predictions do not demonstrate robustness**: the model refuses the other 354 images. Accuracy and coverage therefore belong side by side when assessing whether a confidence-based rejection rule remains useful.

### Figures

After running the code, the script produces:

- `results/corruption_examples.png` — clean and corrupted versions of the same digits
- `results/robustness.png` — accuracy and coverage as increasing fractions of pixels are erased
- `results/clean_confusion_matrix.png` — clean-test confusion matrix for the model selected on validation data

The self-contained notebook `digit_corruption_audit.ipynb` reproduces the same calculations and figures, including on Kaggle without a separately uploaded dataset.

## Reproduction

Use Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v test_study.py
```

All splits and image transformations use a fixed seed. We checked five unit tests, including no modification of source images, deterministic erasure, independent blur processing, metric calculations and invalid input handling.

## Limitations and next experiments

These digits are extremely low resolution and more homogeneous than photographs, scans or medical images. The study does not measure real camera failures, natural corruption frequencies, out-of-domain digit styles, or clinical safety. Random occlusion location, several repeated random seeds, pre-specified model tuning, and calibration on a shifted validation set are natural next steps. An image transformation that hides some features can also change the identity that a person would read, making label preservation an assumption rather than a certainty at severe corruption.

## Related work

- Hendrycks, D. and Dietterich, T. (2019), [*Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*](https://mlanthology.org/iclr/2019/hendrycks2019iclr-benchmarking/), ICLR. A wider benchmark for image corruption robustness.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017), [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599). Motivation for examining confidence quality separately from accuracy.
- [scikit-learn digits dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) and [UCI Optdigits source](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

**Author:** Rafi Ullah · [GitHub](https://github.com/RafiUllah16) · [Kaggle](https://www.kaggle.com/raffiiullah)