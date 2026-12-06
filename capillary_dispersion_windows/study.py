"""Finite-window bias in capillary dispersion measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal
from scipy.special import jn_zeros
from scipy.optimize import brentq


def radial_modes(n):
    """Annular finite volumes, reflecting wall, area-weighted inner product."""
    edges = np.linspace(0, 1, n + 1)
    weights = np.diff(edges**2)
    conductance = 2 * n * edges[1:-1]
    diagonal = (np.r_[0, conductance] + np.r_[conductance, 0]) / weights
    off = -conductance / np.sqrt(weights[:-1] * weights[1:])
    rates, modes = eigh_tridiagonal(diagonal, off)
    # Exact annular average of the departure from mean Poiseuille velocity.
    shear = 1 - edges[:-1]**2 - edges[1:]**2
    projections = modes[:, 1:].T @ (np.sqrt(weights) * shear)
    return rates[1:], projections**2


def window_ratio(start, width, rates, power):
    """Window-averaged shear enhancement divided by its continuum limit."""
    remaining = np.exp(-rates * start) * (-np.expm1(-rates * width)) / (rates * width)
    return 48 * np.sum(power / rates * (1 - remaining))


def study():
    zeros = jn_zeros(1, 200)
    reference = (zeros**2, 64 / zeros**4)
    np.testing.assert_allclose(sum(reference[1] / reference[0]), 1/48, rtol=1e-10)
    windows = (0.01, 0.05, 0.2, 0.5)
    grids = []
    for n in (16, 32, 64, 128, 256):
        modes = radial_modes(n)
        errors = [abs(window_ratio(t,w,*modes) - window_ratio(t,w,*reference))
                  for t in (0, 0.02, 0.1, 0.3) for w in windows]
        grids.append((n,max(errors)))
    mesh = pd.DataFrame(grids, columns=['annuli','max_absolute_ratio_error'])
    assert mesh.iloc[-1,1] < 0.0001 and np.all(np.diff(mesh.iloc[:,1]) < 0)
    rows = []
    times = np.linspace(0, 0.4, 201)
    fig, ax = plt.subplots(figsize=(8, 4.7), layout='constrained')
    for width in windows:
        ratio = [window_ratio(t,width,*modes) for t in times]
        onset = brentq(lambda t: window_ratio(t,width,*reference)-0.95, 0, 1)
        rows.append((width,ratio[0],onset))
        ax.plot(times,ratio,label=f'Window {width:g}')
        ax.scatter(onset,0.95,s=22,color=ax.lines[-1].get_color())
    ax.axhline(.95,color='0.45',lw=1,ls='--')
    ax.set(xlabel='Start of observation window  (Dt/a²)',ylabel='Measured / asymptotic shear enhancement',
           title='Longer observation windows recover more of the shear contribution')
    ax.legend(frameon=False)
    results = pd.DataFrame(rows,columns=['window','fraction_at_release','start_for_95_percent'])
    mesh.to_csv('convergence.csv',index=False)
    results.to_csv('windows.csv',index=False)
    fig.savefig('windows.svg')
    print(results.round(5).to_string(index=False))
    print(mesh.to_string(index=False))
    return fig


if __name__ == '__main__':
    study()
