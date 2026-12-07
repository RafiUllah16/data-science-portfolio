# How late can a CO₂ report arrive before the forecast changes?

**Rafi Ullah · 7 December 2026**

At Mauna Loa, the last measured concentration is a strong starting point for next week's forecast. But what if the latest four weekly reports have yet to arrive? This historical replay holds the forecast dates fixed and moves only the last available observation.

![Mean absolute error by reporting delay and forecast horizon](reporting-delay.svg)

## A reversal at one week

| Reporting delay | Last observation | Same week last year | Trend and harmonics |
|---|---:|---:|---:|
| None | **0.445** | 1.499 | 0.590 |
| Four weeks | 1.357 | 1.499 | **0.643** |
| Twelve weeks | 2.953 | 1.499 | **0.708** |

Values are mean absolute errors in ppm for the same 150 one-week targets. With current readings, persistence wins. With four weeks of missing reports, its error more than triples. Extrapolating the annual cycle then gives less than half the persistence error. At 26 weeks the harmonic fit leads under all three delays.

## Replay design

Every fourth Saturday from January 1990 through June 2001 serves as a forecast origin. For each origin, the model sees the preceding five years ending at the chosen reporting cutoff. It predicts 1, 4, 13 and 26 weeks ahead. Missing measurements are omitted. All models and delays share the same targets, and the script checks that pairing explicitly.

The three estimates use the last visible observation, the visible observation nearest the target minus 52 weeks, or a least-squares fit with a linear trend and two annual Fourier harmonics. The seasonal baseline can access last year's reading even at the longest delay. Its unchanged errors across delay scenarios provide a useful control.

## Reproduction and scope

Run `python -m pip install -r requirements.txt` followed by `python study.py` from this folder. The script writes all 5,400 forecast records to forecasts.csv, the 36 aggregated comparisons to summary.csv, and the figure above. The notebook embeds the same archived measurements and runs offline.

The concentrations are measured. Reporting delays are imposed retrospectively, using the final archived series. Historical revisions and actual publication timestamps are unavailable here. The overlapping forecast windows share observations, so the 150 origins should not be treated as independent experimental replicates. The result applies to this station and evaluation period.

## Data and method

- [Statsmodels Mauna Loa weekly atmospheric CO₂ dataset and original attribution](https://www.statsmodels.org/stable/datasets/generated/co2.html)
- [Archived weekly observations distributed by statsmodels](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/datasets/co2/co2.csv)
- [Hyndman and Athanasopoulos, forecasting with rolling origins](https://otexts.com/fpp3/tscv.html)
