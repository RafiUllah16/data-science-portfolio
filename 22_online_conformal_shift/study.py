"""Prequential prediction intervals for synthetic nonstationary time series.

Every interval is issued before the current response is revealed. All
settings are prespecified rather than chosen using test-set outcomes.
This is a benchmark, not an implementation of the theoretical guarantees
of Gibbs and Candes' algorithm for all possible nonstationary processes.
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 20261206
ALPHA = 0.10
CALIBRATION = 240
HORIZON = 720
WINDOW = 160
BLOCK = 90
REPLICATES = 30
GAMMA = 0.015
METHODS = ('fixed_split', 'rolling', 'rolling_aci')
SCENARIOS = ('stable', 'abrupt_variance', 'gradual_variance', 'bias_and_variance')
OUT = Path(__file__).resolve().parent / 'results'


def conservative_quantile(scores, alpha):
    """Finite-sample split-conformal order statistic for absolute residuals."""
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) == 0 or np.any(~np.isfinite(s)):
        raise ValueError('scores must be a nonempty finite vector')
    if not (0 < alpha < 1):
        raise ValueError('alpha must be between zero and one')
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float(np.inf if k > len(s) else np.partition(s, k - 1)[k - 1])


def generate_series(seed, scenario):
    """Known-mean forecasting benchmark; scale and bias change with time."""
    if scenario not in SCENARIOS:
        raise ValueError(f'unknown scenario: {scenario}')
    rng = np.random.default_rng(seed)
    n = CALIBRATION + HORIZON
    t = np.arange(n)
    mean = np.sin(2 * np.pi * t / 65) + 0.45 * np.cos(2 * np.pi * t / 23)
    z = rng.normal(size=n)
    innovations = np.empty(n)
    innovations[0] = z[0]
    for i in range(1, n):
        innovations[i] = 0.25 * innovations[i - 1] + np.sqrt(1 - 0.25**2) * z[i]
    scale = np.full(n, 0.65)
    bias = np.zeros(n)
    h = np.arange(HORIZON)
    if scenario == 'abrupt_variance':
        scale[CALIBRATION + 240:] = 1.65
    elif scenario == 'gradual_variance':
        scale[CALIBRATION:] = 0.65 + 1.0 * h / (HORIZON - 1)
    elif scenario == 'bias_and_variance':
        scale[CALIBRATION + 240:] = 1.25
        bias[CALIBRATION + 240:] = 0.95
    y = mean + bias + scale * innovations
    return mean, y, scale


def predict_online(mean, y, method, return_cutoffs=False):
    """Update only after observing y[t], never from future outcomes."""
    if method not in METHODS:
        raise ValueError(method)
    mean = np.asarray(mean, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(mean) != CALIBRATION + HORIZON or mean.shape != y.shape:
        raise ValueError('unexpected stream dimensions')
    initial = np.abs(y[:CALIBRATION] - mean[:CALIBRATION])
    past = initial.tolist()
    alpha_t = ALPHA
    cutoffs = np.empty(HORIZON)
    covered = np.empty(HORIZON, dtype=bool)
    alpha_path = np.empty(HORIZON)
    for j in range(HORIZON):
        t = CALIBRATION + j
        if method == 'fixed_split':
            q = conservative_quantile(initial, ALPHA)
        elif method == 'rolling':
            q = conservative_quantile(past[-WINDOW:], ALPHA)
        else:
            q = conservative_quantile(past[-WINDOW:], alpha_t)
        score = abs(y[t] - mean[t])
        cutoffs[j] = q
        alpha_path[j] = alpha_t
        covered[j] = score <= q
        # Observe the target only after issuing and scoring the interval.
        past.append(float(score))
        if method == 'rolling_aci':
            # Clipping makes this a bounded, practical ACI-style heuristic.
            alpha_t = float(np.clip(alpha_t + GAMMA * (ALPHA - float(not covered[j])), 0.01, 0.50))
    if return_cutoffs:
        return covered, cutoffs, alpha_path
    return covered, cutoffs


def blocks(covered, cutoffs):
    rows = []
    for start in range(0, HORIZON, BLOCK):
        c = covered[start:start + BLOCK]
        q = cutoffs[start:start + BLOCK]
        rows.append({'block_start': start, 'block_end': start + BLOCK,
                     'coverage': float(c.mean()), 'mean_width': float(np.mean(2 * q))})
    return rows


def bootstrap_mean_interval(values, seed, draws=2000):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def run_experiment(replicates=REPLICATES, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    records, block_records, traces = [], [], []
    for scenario in SCENARIOS:
        for trial in range(replicates):
            mean, y, scale = generate_series(SEED + trial, scenario)
            for method in METHODS:
                c, q, a = predict_online(mean, y, method, return_cutoffs=True)
                b = blocks(c, q)
                cover_blocks = np.array([item['coverage'] for item in b])
                records.append({'scenario': scenario, 'trial': trial, 'method': method,
                                'coverage': c.mean(), 'mean_width': np.mean(2*q),
                                'worst_block_coverage': np.min(cover_blocks),
                                'mean_absolute_block_gap': np.mean(abs(cover_blocks - (1-ALPHA))),
                                'max_width': np.max(2*q)})
                for item in b:
                    block_records.append({'scenario': scenario, 'trial': trial, 'method': method, **item})
                if trial == 0:
                    for j in range(HORIZON):
                        traces.append({'scenario': scenario, 'step': j, 'method': method,
                                       'covered': bool(c[j]), 'half_width': q[j],
                                       'alpha_t': a[j], 'actual_abs_residual': abs(y[CALIBRATION+j]-mean[CALIBRATION+j]),
                                       'noise_scale': scale[CALIBRATION+j]})
    trials = pd.DataFrame(records)
    windows = pd.DataFrame(block_records)
    trajectory = pd.DataFrame(traces)
    metrics = ('coverage', 'mean_width', 'worst_block_coverage', 'mean_absolute_block_gap')
    summary_rows = []
    for (scenario, method), group in trials.groupby(['scenario', 'method'], sort=True):
        row = {'scenario': scenario, 'method': method, 'replicates': len(group)}
        for metric in metrics:
            v = group[metric].to_numpy()
            lo, hi = bootstrap_mean_interval(v, SEED + 1000 + len(summary_rows))
            row[metric] = v.mean()
            row[metric+'_ci_low'] = lo
            row[metric+'_ci_high'] = hi
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    paired_rows = []
    for scenario in SCENARIOS:
        a = trials[trials.scenario == scenario].pivot(index='trial', columns='method', values='mean_absolute_block_gap')
        for method in ('rolling', 'rolling_aci'):
            diff = (a['fixed_split']-a[method]).to_numpy()
            lo, hi = bootstrap_mean_interval(diff, SEED + 2200 + len(paired_rows))
            paired_rows.append({'scenario': scenario, 'method': method,
                                'fixed_minus_method_block_gap': diff.mean(),
                                'ci_low':lo, 'ci_high':hi})
    paired = pd.DataFrame(paired_rows)
    trials.to_csv(out / 'trials.csv', index=False, float_format='%.8f')
    windows.to_csv(out / 'windows.csv', index=False, float_format='%.8f')
    trajectory.to_csv(out / 'single_stream.csv', index=False, float_format='%.8f')
    summary.to_csv(out / 'summary.csv', index=False, float_format='%.8f')
    paired.to_csv(out / 'paired_comparisons.csv', index=False, float_format='%.8f')
    make_figures(windows, summary, trajectory, out)
    return summary, paired


def make_figures(windows, summary, traces, out):
    names = {'fixed_split':'Fixed split', 'rolling':'Rolling 160', 'rolling_aci':'Rolling + ACI'}
    fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
    for ax, scenario in zip(axs.ravel(), SCENARIOS):
        sub = windows[windows.scenario == scenario]
        for method in METHODS:
            part = sub[sub.method == method].groupby('block_start').coverage.mean()
            ax.plot(part.index+BLOCK/2, part.values, marker='o', label=names[method])
        ax.axhline(.9, ls='--', color='gray', linewidth=1)
        ax.set_title(scenario.replace('_', ' ').capitalize())
        ax.set_ylim(.35, 1.01)
        ax.grid(alpha=.22)
    axs[1, 0].set_xlabel('Test observations elapsed')
    axs[1, 1].set_xlabel('Test observations elapsed')
    axs[0, 0].set_ylabel('Coverage per 90 observations')
    axs[1, 0].set_ylabel('Coverage per 90 observations')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(.5,-.025))
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(out/'coverage_by_block.png', dpi=160, bbox_inches='tight')
    fig.savefig(out/'coverage_by_block.svg', bbox_inches='tight')
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for method in METHODS:
        part = summary[summary.method == method].set_index('scenario').reindex(SCENARIOS)
        axs[0].plot(range(len(SCENARIOS)), part['mean_absolute_block_gap'], marker='o', label=names[method])
        axs[1].plot(range(len(SCENARIOS)), part['mean_width'], marker='o', label=names[method])
    for ax in axs:
        ax.set_xticks(range(len(SCENARIOS)), ['Stable','Abrupt','Gradual','Bias + scale'])
        ax.grid(alpha=.25)
    axs[0].set_ylabel('Mean absolute block coverage gap')
    axs[1].set_ylabel('Mean interval width')
    axs[0].set_title('Calibration error over time')
    axs[1].set_title('Price paid in interval width')
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out/'tradeoff.png', dpi=160)
    fig.savefig(out/'tradeoff.svg')
    plt.close(fig)


if __name__ == '__main__':
    pd.set_option('display.width', 180)
    summary, paired = run_experiment()
    print(summary[['scenario', 'method','coverage','mean_width', 'mean_absolute_block_gap', 'worst_block_coverage']].to_string(index=False, float_format=lambda x:f'{x:.4f}'))
    print('\nPaired improvement (fixed minus adaptive block gap):')
    print(paired.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
