"""Sparse image measurements for identifying 2-D transport coefficients.

The Fourier solution is exact for a periodic, constant-coefficient PDE on
its band-limited discrete initial field. The initial field and camera noise
are synthetic. This experiment is a controlled identifiability study, not
an evaluation on field measurements.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

SEED = 20261205
N = 64
TIMES = np.array([0.12, 0.26, 0.43, 0.62, 0.82, 1.0], dtype=float)
SCALES = np.array([0.15, 0.15, 0.005])
TRUE = np.array([0.11, -0.075, 0.0024])
NOMINAL = np.array([0.0, 0.0, 0.0030])
BUDGET = 72
REPLICATES = 30
OUT = Path(__file__).parent / 'results'


def periodic_difference(a, center):
    return (a - center + 0.5) % 1.0 - 0.5


def initial_field(n=N):
    x, y = np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing='xy')
    spots = [(0.23, 0.29, 0.055, 1.0), (0.67, 0.72, 0.074, 0.70),
             (0.71, 0.26, 0.036, 0.45)]
    field = np.zeros((n, n))
    for cx, cy, width, amplitude in spots:
        dx, dy = periodic_difference(x, cx), periodic_difference(y, cy)
        field += amplitude * np.exp(-(dx**2 + dy**2) / (2 * width**2))
    return field


class Transport:
    def __init__(self, base):
        n = base.shape[0]
        if base.ndim != 2 or base.shape[1] != n:
            raise ValueError('The initial image must be square.')
        self.n = n
        self.spectrum = np.fft.fft2(base)
        k = 2*np.pi*np.fft.fftfreq(n, d=1/n)
        self.kx, self.ky = np.meshgrid(k, k, indexing='xy')
        self.k2 = self.kx**2 + self.ky**2

    def images_and_sensitivity(self, parameters, times=TIMES):
        vx, vy, diffusivity = parameters
        if diffusivity < 0:
            raise ValueError('Diffusivity must not be negative.')
        t = np.asarray(times)[:, None, None]
        multiplier = np.exp(-t*(diffusivity*self.k2 + 1j*(vx*self.kx + vy*self.ky)))
        signal_hat = self.spectrum[None] * multiplier
        images = np.fft.ifft2(signal_hat, axes=(-2, -1)).real
        derivatives = []
        for factor in (-1j*self.kx, -1j*self.ky, -self.k2):
            derivatives.append(np.fft.ifft2(signal_hat*t*factor, axes=(-2, -1)).real)
        return images, np.stack(derivatives, axis=-1)


def candidate_indices(n=N):
    # Six time points and a uniform 16-by-16 spatial grid.
    locs = [(t, y, x) for t in range(len(TIMES))
            for y in range(0, n, 4) for x in range(0, n, 4)]
    return np.array(locs, dtype=int)


def select_d_optimal(sensitivity, candidates, budget=BUDGET):
    """Sequential log-det design with a weak ridge prior in scaled coordinates."""
    j = sensitivity[tuple(candidates.T)] * SCALES
    # Normalise the three parameters before computing information.
    information = np.eye(3) * 1e-8
    remaining = np.ones(len(candidates), dtype=bool)
    selected = []
    for _ in range(budget):
        gain = np.einsum('ij,jk,ik->i', j, np.linalg.inv(information), j)
        gain[~remaining] = -np.inf
        idx = int(np.argmax(gain))
        selected.append(idx)
        remaining[idx] = False
        information += np.outer(j[idx], j[idx])
    return candidates[selected]


def fit_coefficients(transport, observations, coords, initial=NOMINAL):
    chosen = tuple(coords.T)
    def fun(q):
        im, _ = transport.images_and_sensitivity(q*SCALES)
        return im[chosen] - observations
    def jac(q):
        _, j = transport.images_and_sensitivity(q*SCALES)
        return j[chosen]*SCALES
    low = np.array([-.30, -.30, 0.00015]) / SCALES
    high = np.array([.30, .30, .0100]) / SCALES
    sol = least_squares(fun, initial/SCALES, jac=jac, bounds=(low, high),
                        method='trf', ftol=1e-10, xtol=1e-10, gtol=1e-10,
                        max_nfev=80)
    return sol.x*SCALES, bool(sol.success), int(sol.nfev)


def paired_bootstrap_ci(diff, rng, draws=3000):
    a = np.asarray(diff)
    idx = rng.integers(0, len(a), size=(draws, len(a)))
    means = a[idx].mean(axis=1)
    return np.quantile(means, [.025, .975])


def conduct(replicates=REPLICATES, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    field = initial_field()
    model = Transport(field)
    true_frames, _ = model.images_and_sensitivity(TRUE)
    _, nominal_sensitivity = model.images_and_sensitivity(NOMINAL)
    candidates = candidate_indices()
    optimal = select_d_optimal(nominal_sensitivity, candidates)
    random_coords = candidates[np.random.default_rng(SEED).choice(len(candidates),
                                  size=BUDGET, replace=False)]
    designs = {'d_optimal': optimal, 'random': random_coords}
    np.savez(out/'sensor_locations.npz', optimal=optimal, random=random_coords,
             times=TIMES, true_parameters=TRUE, nominal_parameters=NOMINAL)
    rng = np.random.default_rng(SEED+7)
    all_rows = []
    for noise in [0.02, 0.06]:
        for missing in [0., 0.25]:
            for trial in range(replicates):
                # Identical noise field and loss mask for both designs; different
                # selected coordinates mean their measured pixels still differ.
                noise_field = rng.normal(0, noise*field.max(), true_frames.shape)
                dropout_field = rng.uniform(size=true_frames.shape)
                noisy = true_frames + noise_field
                for name, coords in designs.items():
                    keep = dropout_field[tuple(coords.T)] >= missing
                    obs_coords = coords[keep]
                    predicted, success, steps = fit_coefficients(model, noisy[tuple(obs_coords.T)], obs_coords)
                    relative = abs(predicted - TRUE) / abs(TRUE)
                    error = np.linalg.norm((predicted-TRUE)/SCALES)
                    all_rows.append(dict(trial=trial, noise_fraction=noise,
                        missing_fraction=missing, design=name, n_observed=len(obs_coords),
                        vx=predicted[0], vy=predicted[1], diffusivity=predicted[2],
                        vx_relative_error=relative[0], vy_relative_error=relative[1],
                        diffusivity_relative_error=relative[2],
                        scaled_parameter_error=error, success=success, nfev=steps))
    df = pd.DataFrame(all_rows)
    df.to_csv(out/'trials.csv', index=False, float_format='%.9g')
    groups = df.groupby(['noise_fraction', 'missing_fraction', 'design'])
    summary = groups.agg(mean_error=('scaled_parameter_error', 'mean'),
                  median_error=('scaled_parameter_error', 'median'),
                  median_D_relative_error=('diffusivity_relative_error','median'),
                  n_trials=('trial','count'), failures=('success',lambda x: (~x).sum()),
                  mean_observed=('n_observed','mean')).reset_index()
    summary.to_csv(out/'summary.csv', index=False, float_format='%.8g')
    cis=[]
    for (noise, missing), gg in df.groupby(['noise_fraction', 'missing_fraction']):
        wide = gg.pivot(index='trial', columns='design', values='scaled_parameter_error')
        difference = wide['random'].to_numpy() - wide['d_optimal'].to_numpy()
        ci = paired_bootstrap_ci(difference, np.random.default_rng(SEED + int(noise*1000)+int(missing*100)))
        cis.append(dict(noise_fraction=noise,missing_fraction=missing,
                        mean_random_minus_optimal=float(difference.mean()),
                        ci_low=float(ci[0]),ci_high=float(ci[1])))
    pd.DataFrame(cis).to_csv(out/'paired_differences.csv', index=False, float_format='%.8g')

    fig, axes=plt.subplots(1,3,figsize=(13,3.8), constrained_layout=True)
    axes[0].imshow(true_frames[-1], cmap='viridis', origin='lower')
    axes[0].set_title('Tracer concentration at t = 1')
    for name,color in [('d_optimal','tab:blue'),('random','tab:orange')]:
        coords=designs[name]
        m=coords[:,0]==len(TIMES)-1
        axes[1].scatter(coords[m,2],coords[m,1],label=name.replace('_',' '),
                        s=22,alpha=.8,color=color)
    axes[1].imshow(true_frames[-1],cmap='Greys',origin='lower',alpha=.3)
    axes[1].set(xlim=(0,N),ylim=(0,N),title='Selected pixels at t = 1')
    axes[1].legend(fontsize=8, loc='upper left')
    subset=summary[summary['missing_fraction']==0]
    for name,color in [('d_optimal','tab:blue'),('random','tab:orange')]:
        rows=subset[subset.design==name].sort_values('noise_fraction')
        axes[2].plot(100*rows.noise_fraction,rows.mean_error,'o-',label=name.replace('_',' '),color=color)
    axes[2].set(xlabel='Noise (percent of image maximum)',ylabel='Mean scaled parameter error',
                title='Inverse reconstruction across 30 trials')
    axes[2].legend(fontsize=8)
    fig.savefig(out/'study_figure.png',dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print('\nPaired comparisons (random minus information-selected):')
    print(pd.DataFrame(cis).to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    manifest={'seed':SEED,'grid_size':N,'times':TIMES.tolist(),
              'truth':TRUE.tolist(),'nominal':NOMINAL.tolist(),
              'budget':BUDGET,'n_replicates_per_setting':replicates,
              'candidate_count':len(candidates),'output_files':['summary.csv','trials.csv',
              'paired_differences.csv','sensor_locations.npz','study_figure.png']}
    (out/'run_config.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return summary, pd.DataFrame(cis)


if __name__ == '__main__':
    conduct()
