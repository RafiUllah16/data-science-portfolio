# Can swapping two thermometers separate heat loss from sensor lag?

**Rafi Ullah · Project 27 · Inverse heat transfer**

A temperature wave loses amplitude and accumulates phase as it travels along a rod. A slow thermometer does both, too. Can two uncalibrated probes recover the rod’s thermal diffusivity and its distributed heat-loss rate? This synthetic study compares two equal-budget protocols and tests whether their conclusions survive sensor drift and an insulated end.

![Percentage of trials recovering both thermal parameters within ten percent, across four heating periods](recovery.png)

## Inverting the wave

Let the excess temperature obey $T_t=\alpha T_{xx}-\beta T$. The heater imposes a sinusoidal temperature at the left end. Far from the opposite end the complex wave amplitude is proportional to $e^{-kx}$, where $k=u+iv$ and $k^2=(\beta+i\omega)/\alpha$. At probes separated by $d$, the physical far-to-near ratio is $r=e^{-kd}$. A single measured ratio is $R_1=rH_B/H_A$, with unknown complex probe responses. Many pairs of material and probe responses give the same reading.

After interchanging the probes, the second ratio is $R_2=rH_A/H_B$. Averaging the two complex logarithms gives $-kd$ when the phases lie on the appropriate branch. The boundary driving amplitude and phase cancel within each run. The recovered parameters are $\alpha=\omega/(2uv)$ and $\beta=\alpha(u^2-v^2)$. At higher frequencies the two squared terms approach each other, making the loss estimate sensitive to noise.

## Experiment

Each of 2,000 simulated specimens uses the same material parameters and an independently drawn probe pair. The true diffusivity is 12 mm²/s and the loss rate is 0.015 per second. The probes sit at 2 and 10 mm. Each sensor has response $H=g/(1+i\omega\tau)$ with independently uniform gain from 0.85 to 1.15 and time constant from 0.5 to 6 s. The same pair is used at periods of 40, 80, 160 and 320 s. Run two has 82% of the original drive amplitude and a 0.43-radian phase shift. Independent Gaussian noise of standard deviation 0.003 in each quadrature is added to the complex amplitudes, in units of the first drive amplitude. Both protocols use two runs and share the same noise draws. No estimates are clipped or discarded.

## Results

At 320 s, the following counts satisfy the 10% relative-error threshold for **both** parameters.

| Scenario | Fixed probes twice | Swap probes |
|---|---:|---:|
| Long rod, stable probes | 41 / 2,000 | 1,899 / 2,000 |
| Long rod, probe A gains 5% between runs | 36 / 2,000 | 289 / 2,000 |
| Insulated tip at 16 mm, long-rod inversion | 5 / 2,000 | 0 / 2,000 |

With stable probes on the long rod, the swap gives median absolute relative errors of 2.06% in diffusivity and 3.42% in loss at 320 s. A 5% gain increase on probe A during the second run leaves half the log-gain change in the averaged log ratio. Even a small remounting error can dominate the loss estimate.

## Recovering the short-rod case

An insulated end reflects the thermal wave. Its normalized temperature is $\cosh[k(L-x)]/\cosh(kL)$. Swapping still recovers the spatial transfer, but converting it to a single exponential gives the wrong material parameters. We fit the complex log of the finite-rod transfer at all four periods by unweighted nonlinear least squares in the log parameters, starting at 20 mm²/s and 0.03 per second. All 2,000 fits converged and recovered both parameters within 10%. Median absolute relative errors were 0.425% and 1.766%, respectively. This recovery uses four periods, the known rod length, and the correct tip condition. Its measurement budget exceeds the single-period comparisons.

A separate centered finite-difference boundary-value solver checked the finite-rod temperature profile at 80 s. Maximum absolute discrepancies fell from 4.36 × 10⁻⁵ to 1.09 × 10⁻⁵ to 2.73 × 10⁻⁶ as the grid doubled from 40 to 80 to 160 intervals. The analysis also checks noiseless probe cancellation at every tested frequency.

## Scope and prior work

The contribution is the paired numerical comparison, the drift and end-reflection failure cases, and the finite-rod recovery benchmark. The phasors represent steady periodic measurements. Real mounting changes can alter contact dynamics, effective position and local temperature. The experiment assumes homogeneous material, linear distributed losses, known probe positions, and no probe loading. Phase unwrapping requires extra information at wider separations or higher frequencies. The simulation quantifies performance only for the stated noise model. It includes no experimental data.

Ångström-type periodic heating and joint inference of diffusivity and heat transfer have a long history. Related public software estimates thermal diffusivity using infrared thermography. These sources give context for the independent implementation here. The search did not establish worldwide priority.

- [Ångström methods applied to simultaneous measurements of thermal diffusivity and heat transfer coefficients, Part 1](https://www.sciencedirect.com/science/article/pii/S0735193399000962)
- [Criteria for accurate measurement of thermal diffusivity of solids using the Angstrom method](https://www.sciencedirect.com/science/article/pii/S129007291830259X)
- [Public Angstrom-method software for infrared thermography](https://github.com/yuanyuansjtu/Angstrom-method)

## Reproduction

From this project directory, install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Run the seeded study to regenerate the two CSV tables and figure.

```sh
python study.py
```

Alternatively, run all cells of the self-contained notebook in a Python environment with the listed dependencies. It includes the source, checks, tables and figure. The CSV column names ending in pct denote percentages. The nonphysical rate counts nonpositive diffusivity or negative inferred loss.
