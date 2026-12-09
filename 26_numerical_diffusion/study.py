"""Numerical diffusion inferred from a translating dye pulse."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def simulate(cells, courant):
    dx = 1 / cells
    steps = round(.25 / (courant * dx))
    dt = .25 / steps
    c = dt / dx
    x = (np.arange(cells) + .5) * dx
    dye = np.exp(-.5 * ((x - .25) / .025)**2)
    mass = dye.sum()
    def variance(values):
        center = np.average(x, weights=values)
        return np.average((x - center)**2, weights=values)
    initial = variance(dye)
    for _ in range(steps):
        dye = (1 - c) * dye + c * np.roll(dye, 1)
    assert np.isclose(dye.sum(), mass) and dye.min() >= 0
    inferred = (variance(dye) - initial) / (.5)
    theory = .5 * dx * (1 - c)
    assert abs(inferred - theory) < 1e-8
    return cells, c, inferred, theory

rows = [simulate(n, c) for n in (80,160,320,640) for c in (.25,.5,.8,1)]
results = pd.DataFrame(rows, columns=['cells','courant','inferred_diffusivity','predicted_diffusivity'])
results.to_csv('results.csv', index=False)
print(results.to_string(index=False))
fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
for n, group in results.groupby('cells'):
    ax.plot(group.courant, group.inferred_diffusivity, 'o-', label=f'{n} cells')
ax.set(xlabel='Courant number', ylabel='Apparent diffusivity (dimensionless)', title='A coarser mesh makes a dye pulse spread faster')
ax.legend()
fig.savefig('apparent-diffusion.png', dpi=150)
plt.show()
