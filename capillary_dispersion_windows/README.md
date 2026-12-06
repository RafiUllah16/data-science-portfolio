# When does a capillary measurement recover Taylor dispersion?

A detector records a tracer pulse for a finite interval. Estimating dispersion from the change in axial variance over that interval gives a different answer depending on when the detector starts. How long should an observer wait to recover 95% of the long-time shear contribution?

![Finite-window measurements compared with the asymptotic enhancement](windows.svg)

## What the observer measures

Consider a straight circular tube of radius $a$, molecular diffusivity $D$, and mean speed $U$. The pulse starts uniformly across the tube, the wall reflects solute, and the axial domain is unbounded. Time below is measured in units of $a^2/D$. The observer subtracts molecular diffusion from half the slope of axial variance between two times, then divides the remainder by the Taylor–Aris enhancement $U^2a^2/(48D)$.

| Observation duration | Fraction recovered when starting at release | Earliest start for 95% recovery |
|---:|---:|---:|
| 0.01 | 7.48% | 0.1971 |
| 0.05 | 30.22% | 0.1785 |
| 0.20 | 68.42% | 0.1249 |
| 0.50 | 86.68% | 0.0663 |

For a 100 μm radius and diffusivity of 10⁻⁹ m²/s, the radial diffusion time is 10 seconds. A two-second observation should start about 1.25 seconds after release. Starting that same observation immediately recovers only 68.4% of the shear enhancement. The percentage error in **total** dispersion also depends on the Péclet number.

## Calculation and independent check

The area-weighted autocovariance of the dimensionless shear velocity has the expansion $C(t)=\sum_k p_k e^{-\lambda_k t}$. Integrating once gives the instantaneous shear enhancement. Averaging this integral over the observation interval gives the variance-slope estimate. The script calculates that average analytically in time.

The first solver discretizes radial diffusion on concentric annuli with exact area weights and zero wall flux. The second uses the positive zeros $j_k$ of the Bessel function $J_1$, with $\lambda_k=j_k^2$ and $p_k=64/j_k^4$ from the area-weighted projection of the parabolic velocity profile. The 200-mode sum reproduces the steady coefficient to relative tolerance 10⁻¹⁰. Across 16 combinations of start time and duration, the maximum discrepancy falls from 0.00165 at 16 annuli to 0.0000064 or less at 256. The threshold times use the Bessel expansion.

## Reproduce the figure and tables

Install the packages in requirements.txt, then run `python study.py` from this directory. The script checks the steady limit and mesh convergence, writes windows.csv and convergence.csv, and draws windows.svg. The notebook runs the same calculation in one session without downloading data.

## Scope and sources

This deterministic benchmark isolates observation-window bias. An off-centre injection, a detector at a fixed axial station, wall adsorption, or measurement noise requires a different observation model. The variance here describes the whole pulse at each instant.

Taylor derived the long-time tube result, and Aris developed its moment formulation. Vedel, Hovad and Bruus investigated transient dispersion for localized releases. This project uses a uniform release to turn the transient calculation into a measurement-timing benchmark.

- [Taylor (1953), Dispersion of soluble matter in solvent flowing slowly through a tube](https://doi.org/10.1098/rspa.1953.0139)
- [Aris (1956), On the dispersion of a solute in a fluid flowing through a tube](https://doi.org/10.1098/rspa.1956.0065)
- [Vedel, Hovad and Bruus (2014), Time-dependent Taylor–Aris dispersion of an initial point concentration](https://doi.org/10.1017/jfm.2014.324)
