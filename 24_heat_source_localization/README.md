# Can two wall sensors reveal a hidden heat source?

**Project 24 · Rafi Ullah · 7 December 2026**

Two thermometers on opposite walls can agree with two widely separated heat sources. On an insulated square, sensors at the left and right wall midpoints see identical temperatures for a pulse at (x, y) and its reflection (x, 1 − y). This experiment measures the cost of that ambiguity and tests two alternative placements.

![Maximum separation of sources with similar temperature pairs. Diamonds mark thermometers.](ambiguity.png)

## What the simulation found

At a temperature noise standard deviation of 0.05, the following errors were measured in plate widths across 5,000 uniformly sampled off-grid sources.

| Sensor placement | Median error | 90th-percentile error | Error above 0.2 widths |
|---|---:|---:|---:|
| Opposite wall midpoints | 0.114 | 0.723 | 40.58% |
| Two on one wall | 0.031 | 0.213 | 11.10% |
| Two on adjacent walls | 0.031 | 0.131 | 3.62% |

The one-wall and adjacent-wall designs have similar median errors. Their upper tails tell a different story. With both probes on one wall, distant sources produce weak signals at both probes. The adjacent-wall design has the fewest large errors among the three placements tested.

## Model and experiment

The plate is a homogeneous unit square with insulated boundaries, zero initial background temperature and unit diffusivity. A unit point pulse is released at time zero. Both sensors measure temperature at dimensionless time 0.045. The solution is the product of two one-dimensional Neumann heat kernels, each evaluated with reflected Gaussian images from −4 to +4. The model describes conduction in a solid.

1. Sample 5,000 continuous source positions uniformly from [0.05, 0.95]² with seed 24.
2. Compute the probe temperatures. Add independent Gaussian errors in dimensionless temperature units, reusing the same standardized noise across designs for paired comparisons.
3. Match each observation to the nearest temperature pair on a 91 × 91 candidate grid using Euclidean distance. Report the distance from the inferred position to the true position.
4. For each grid location, find the farthest candidate whose two-temperature vector lies within Euclidean distance 0.05 of its own. The map shows this deterministic ambiguity measure. The threshold is distinct from the per-sensor noise standard deviation.

Probe coordinates are (0, 0.5) and (1, 0.5) for opposite midpoints, (0, 0.2) and (0, 0.8) for one wall, and (0, 0.3) and (0.7, 0) for adjacent walls. A nearest-neighbor solver returns one candidate when reflected candidates tie. Its particular choice affects individual estimates.

## Reproduce

Run the self-contained notebook or use Python with the commands below.

```sh
python -m pip install -r requirements.txt
python study.py
```

The script writes all nine evaluation rows to [results.csv](results.csv) and regenerates the figure. Pulse strength, release time, diffusivity and boundary conditions are known exactly. Real thermometers, model mismatch and unknown pulse strength would require separate validation. All measurements here are simulated.
