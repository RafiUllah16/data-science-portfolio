# Can better sensor locations recover flow and diffusion from sparse images?

**An inverse transport experiment with image observations**  
5 December 2026 · Rafi Ullah · Applied mathematics / scientific computing

A camera looking at a moving tracer can show both transport and spreading, but recording every pixel at every time is not always possible. If only 72 measurements could be retained from six images, where should they be taken? Would those locations still work when observations are noisy or some sensors fail?

This project tests a simple, falsifiable proposition: **measurements selected for parameter information should recover advection velocity and diffusivity more accurately than an equal number of randomly placed observations.** It compares a sequential D-optimal information criterion with one reproducibly sampled random design. The experiment is deliberately limited to a known synthetic physical model; it does not claim that sensor placement for advection–diffusion is a new idea.

## Transport model and measurements

The simulated image intensity is a passive tracer concentration obeying

\[
\partial_t c + v_x\partial_x c + v_y\partial_y c = D\nabla^2 c,
\qquad (x,y)\in[0,1)^2.
\]

The boundaries are periodic. The initial image consists of three Gaussian tracer patches, known to the inverse model. On a 64 × 64 grid, a Fourier-space solution advances the initial condition without time-stepping error for its discrete Fourier representation:

\[
\widehat c(\mathbf k,t)=\widehat c(\mathbf k,0)
\exp\{-[D|\mathbf k|^2+i\mathbf k\cdot\mathbf v]t\}.
\]

Six observation times span 0.12 to 1.0. True parameters are \(v_x=0.11\), \(v_y=-0.075\), \(D=0.0024\) in nondimensional units. The design algorithm **does not use these true values**: it computes its sensitivity at the preassigned nominal values \((0,0,0.0030)\). This distinction matters because sensor locations would otherwise benefit from information unavailable before an experiment.

We consider 1,536 possible pixel-time positions (a spatial grid sampled every fourth pixel at each of six frames) and retain only **72**. The D-optimal greedy routine sequentially selects locations that increase the regularised determinant of the local sensitivity information matrix. The comparison uses 72 positions sampled uniformly without replacement, once, at a fixed seed.

The inverse solver uses bounded nonlinear least squares with **analytic derivatives** obtained by differentiating the Fourier solution. Parameter scales prevent diffusivity from being dominated numerically by the velocity components. The same inverse model is fitted to both sensor designs.

## Experiment

Each setting contains 30 independently simulated image-noise fields. Image noise is zero-mean Gaussian with standard deviation 2% or 6% of the initial image maximum. A second experimental factor independently removes either 0% or 25% of the selected observations. Both designs see the *same underlying noise and dropout fields* within each trial, though they sample different pixels.

The primary score is the Euclidean estimation error after scaling each parameter by \((0.15,0.15,0.005)\). It is dimensionless, but it is **not a relative percentage error**. We additionally record component-wise relative errors and the actual number of usable observations. The bootstrap uncertainty interval is for the mean *paired* difference between random and information-selected scores, conditional on the two sensor designs.

### Measured results

| Image noise | Missing readings | Information-selected mean error | Random mean error | Paired improvement, 95% bootstrap interval |
|---|---:|---:|---:|---:|
| 2% | 0% | 0.0253 | 0.0490 | 0.0238 [0.0153, 0.0324] |
| 2% | 25% | 0.0252 | 0.0555 | 0.0304 [0.0189, 0.0421] |
| 6% | 0% | 0.0630 | 0.1481 | 0.0851 [0.0593, 0.1115] |
| 6% | 25% | 0.0712 | 0.1722 | 0.1010 [0.0639, 0.1445] |

All 240 inversions converged according to the numerical solver. These results came from executing `study.py` and its five tests locally on 5 December 2026. The complete trial-level estimates, diagnostics, confidence intervals, sensor coordinates and run settings are stored under [`results/`](results/). No Kaggle leaderboard score is claimed.

![Tracer images, sensor locations and recovery error](results/study_figure.png)

### What can and cannot be concluded

In this **particular** controlled experiment, the information-selected locations yield lower mean estimation error in every tested noise/missing-data setting. Their advantage remains visible with a moderately misspecified nominal transport velocity.

This result has important boundaries:

- The exact initial image, periodic boundaries and constant transport coefficients are assumed known, and the forward and inverse models are the same. Actual flows seldom satisfy this perfectly.
- Sensor choice is made against a local nominal model. We have not explored many nominal guesses or adversarial model discrepancy.
- Only one random sensor placement is used. The 30 replicates vary image noise and dropout, **not the random design itself**; the intervals must not be interpreted as averaging over alternative random sensor layouts.
- The noise is independent, Gaussian and homogeneous. Cameras often exhibit correlated, heteroscedastic or non-Gaussian errors.
- The sequential log-det heuristic is not guaranteed to find a globally optimal subset, and cost / mechanical placement constraints are absent.
- This project estimates three global physical coefficients. It does not reconstruct arbitrary space-varying velocity fields, and it has not been validated on experimental imagery.

Worthwhile extensions are design ensembles, correlated camera noise, image registration errors, spatially varying coefficients, mis-specified boundary conditions and truly held-out experimental tracer videos.

## Reproduce the study

The project requires Python 3.10+ and runs on CPU. No data downloads, API keys, internet access or GPU are needed.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v test_study.py
```

The standalone [`transport_sensor_design.ipynb`](transport_sensor_design.ipynb) executes the complete experiment on Kaggle without uploading any dataset. [`kernel-metadata.json`](kernel-metadata.json) accompanies it for Kaggle CLI publishing. Its initial visibility is **private** to allow results to be checked before release.

The study creates `results/trials.csv`, `results/summary.csv`, `results/paired_differences.csv`, `results/run_config.json`, `results/sensor_locations.npz` and `results/study_figure.png`. Exact run settings, the random seed and the predeclared sensor budget are recorded in the configuration file.

## Related work

Optimal placement of measurements in inverse problems has a substantial literature. This notebook is a small, transparent empirical test of ideas developed more generally in:

- Alexanderian, A. (2021). [Optimal experimental design for infinite-dimensional Bayesian inverse problems governed by PDEs: a review](https://doi.org/10.1088/1361-6420/abe10c). *Inverse Problems*, 37, 043001.
- Alexanderian, A., Saibaba, A. K. (2018). [Efficient D-optimal design of experiments for infinite-dimensional Bayesian linear inverse problems](https://doi.org/10.1137/17M115712X). *SIAM Journal on Scientific Computing*. This work includes a related advection–diffusion sensor placement application; our project does **not** claim originality for that basic concept.
- [SciPy nonlinear least squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).

**Author:** Rafi Ullah · [GitHub](https://github.com/RafiUllah16) · [Kaggle](https://www.kaggle.com/raffiiullah)
