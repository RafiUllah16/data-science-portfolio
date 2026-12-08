# When a faster wake looks slower on camera

**Project 25 · Rafi Ullah · 8 December 2026**

A wake oscillating at 14 Hz can look like a 6 Hz oscillation to a camera recording 20 frames per second. How often would a standard spectral peak detector recover the correct frequency across a range of wake speeds?

![Estimated frequencies at two frame rates](sampling.png)

## Experiment

This original synthetic benchmark represents a transverse wake measurement as a sinusoid with a second harmonic of amplitude 0.25. We sample 400 fundamental frequencies uniformly between 9 and 15 Hz. Each four-second recording includes independent Gaussian noise with standard deviation 0.35 relative to unit fundamental amplitude. The same frequencies and phases are used at each frame rate. Seed 25 fixes all draws.

For each recording we remove the mean, apply a Hann window and locate the strongest positive-frequency FFT bin. Four seconds gives 0.25 Hz bin spacing at every frame rate. The estimator receives no information about the simulated frequency range.

## Results

| Frames/s | Estimates within 0.5 Hz | Median absolute error (Hz) |
|---:|---:|---:|
| 16 | 0.00% | 8.363 |
| 20 | 18.75% | 4.239 |
| 24 | 51.50% | 0.209 |
| 28 | 84.50% | 0.073 |
| 32 | 100.00% | 0.061 |
| 48 | 100.00% | 0.061 |
| 64 | 100.00% | 0.061 |

At 20 frames/s the sampled fundamental folds back above 10 Hz. A narrow, clean-looking spectral peak can therefore identify the wrong physical frequency. At 32 frames/s every simulated fundamental lies below the 16 Hz Nyquist limit, and all 400 estimates met the tolerance. The weaker second harmonic can still alias at this rate.

## Scope and reproduction

These are synthetic time traces representing an ideal instantaneous camera-derived measurement. The experiment excludes image tracking, exposure averaging, dropped frames and nonstationary shedding. The reported percentages describe these 400 signals.

Run the self-contained notebook or install numpy, pandas and matplotlib and run `python study.py`. Each execution writes the 2,800 individual estimates to trials.csv, the aggregate metrics to summary.csv and the two-panel figure to sampling.png.
