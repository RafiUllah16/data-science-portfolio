"""Steady-periodic heat loss and diffusivity from two interchangeable probes."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

ALPHA = 1.2e-5  # m²/s
LOSS = 0.015  # 1/s
NEAR, FAR = 0.002, 0.010  # m
PERIODS = (40, 80, 160, 320)
TRIALS = 2000


def temperature(x, omega, length=None):
    k = np.sqrt((LOSS + 1j * omega) / ALPHA)
    if length is None:
        return np.exp(-k * x)
    # Insulated tip, prescribed unit oscillation at x=0.
    return np.cosh(k * (length - x)) / np.cosh(k * length)


def check_forward_model():
    """Solve the harmonic boundary-value problem on three independent grids."""
    length, omega = 0.016, 2 * np.pi / 80
    errors = []
    for cells in (40, 80, 160):
        grid = np.linspace(0, length, cells + 1)
        h = length / cells
        band = np.zeros((3, cells + 1), dtype=complex)
        band[1] = -2 - h**2 * (LOSS + 1j * omega) / ALPHA
        band[0, 1:] = 1
        band[2, :-1] = 1
        band[1, 0], band[0, 1] = 1, 0
        band[2, -2] = 2  # centered ghost point at insulated tip
        rhs = np.zeros(cells + 1)
        rhs[0] = 1
        field = solve_banded((1, 1), band, rhs)
        errors.append(np.max(np.abs(field - temperature(grid, omega, length))))
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.9)
    return errors


def estimate(ratios, omega):
    # Average logs individually to preserve the phase range of each run.
    k = -np.mean(np.log(ratios), axis=0) / (FAR - NEAR)
    alpha = omega / (2 * k.real * k.imag)
    loss = alpha * (k.real**2 - k.imag**2)
    return alpha, loss


def finite_rod_fit(periods, observations, length):
    """Fit complex log transfer jointly across periods in log parameters."""
    omega = 2*np.pi / np.asarray(periods)[:, None]
    params = np.tile(np.log([2e-5, 0.03]), (observations.shape[1], 1))
    for iteration in range(25):
        alpha, loss = np.exp(params).T
        k = np.sqrt((loss + 1j*omega) / alpha)
        a, b = length - FAR, length - NEAR
        predicted = np.log(np.cosh(k*a) / np.cosh(k*b))
        slope = a*np.tanh(k*a) - b*np.tanh(k*b)
        jac = np.stack([-slope*k/2, slope*loss/(2*alpha*k)], axis=-1)
        design = np.concatenate([jac.real, jac.imag]).transpose(1, 0, 2)
        residual = observations - predicted
        rhs = np.concatenate([residual.real, residual.imag]).T
        normal = design.transpose(0, 2, 1)
        step = np.linalg.solve(normal @ design, normal @ rhs[..., None])[..., 0]
        params += np.clip(step, -0.5, 0.5)
        if np.max(np.abs(step)) < 1e-8:
            return np.exp(params).T
    raise RuntimeError('Finite-rod fit did not converge')


def experiment():
    rng = np.random.default_rng(20261209)
    rows = []
    tip_observations = []
    tau = rng.uniform(0.5, 6, (2, TRIALS))
    gain = rng.uniform(0.85, 1.15, (2, TRIALS))
    for period in PERIODS:
        omega = 2 * np.pi / period
        probe = gain / (1 + 1j * omega * tau)
        # Shared across protocols for paired comparisons.
        noise = 0.003 * (rng.normal(size=(2, 2, TRIALS)) +
                         1j * rng.normal(size=(2, 2, TRIALS)))
        for scenario, length, gain_change in [
            ('Long rod', None, 1), ('Gain drift', None, 1.05),
            ('Insulated tip', 0.016, 1)]:
            near = temperature(NEAR, omega, length)
            far = temperature(FAR, omega, length)
            base = probe[1] * far / (probe[0] * near)
            reverse = probe[0] * far / (probe[1] * near)
            if length is None:
                exact = estimate([base, reverse], omega)
                np.testing.assert_allclose(exact[0], ALPHA, rtol=1e-10)
                np.testing.assert_allclose(exact[1], LOSS, rtol=1e-10)
            first = (probe[1]*far + noise[0, 1]) / (probe[0]*near + noise[0, 0])
            for method, near2, far2 in [
                ('Fixed twice', probe[0] * near, probe[1] * far),
                ('Swap', probe[1] * near, probe[0] * far)]:
                # A changes gain after run one, in both protocols.
                if method == 'Swap':
                    far2 = far2 * gain_change
                else:
                    near2 = near2 * gain_change
                drive = 0.82 * np.exp(0.43j)
                second = (drive*far2 + noise[1, 1]) / (drive*near2 + noise[1, 0])
                if method == 'Swap' and scenario == 'Insulated tip':
                    tip_observations.append((np.log(first) + np.log(second)) / 2)
                alpha, loss = estimate([first, second], omega)
                ea, eb = np.abs(alpha/ALPHA - 1), np.abs(loss/LOSS - 1)
                rows.append(dict(scenario=scenario, period_s=period, method=method,
                                 trials=TRIALS, diffusivity_median_pct=100*np.median(ea),
                                 loss_median_pct=100*np.median(eb),
                                 loss_p90_pct=100*np.quantile(eb, 0.9),
                                 joint_pass_pct=100*np.mean((ea <= 0.1) & (eb <= 0.1)),
                                 nonphysical_pct=100*np.mean((alpha <= 0) | (loss < 0))))
    alpha, loss = finite_rod_fit(PERIODS, np.array(tip_observations), 0.016)
    ea, eb = np.abs(alpha/ALPHA - 1), np.abs(loss/LOSS - 1)
    finite = dict(trials=TRIALS, diffusivity_median_pct=100*np.median(ea),
                  loss_median_pct=100*np.median(eb),
                  joint_pass_pct=100*np.mean((ea <= 0.1) & (eb <= 0.1)))
    return pd.DataFrame(rows), pd.DataFrame([finite])


def figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout='constrained')
    for ax, (scenario, subset) in zip(axes, results.groupby('scenario', sort=False)):
        for method, color in [('Fixed twice', '#99511c'), ('Swap', '#006f73')]:
            data = subset[subset.method == method]
            ax.plot(data.period_s, data.joint_pass_pct, 'o-', color=color, label=method)
        ax.set(xscale='log', xticks=PERIODS, xticklabels=PERIODS, ylim=(-4,104),
               title=scenario, xlabel='Heating period (s)')
        ax.minorticks_off()
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Both estimates within 10% (%)')
    axes[0].legend(loc='center right')
    return fig


if __name__ == '__main__':
    target = Path.cwd()
    print('Grid errors:', check_forward_model())
    results, finite = experiment()
    print(finite.to_string(index=False))
    finite.to_csv(target / "finite_fit.csv", index=False)
    print(results.round(2).to_string(index=False))
    results.to_csv(target / 'results.csv', index=False)
    figure(results).savefig(target / 'recovery.png', dpi=180)
