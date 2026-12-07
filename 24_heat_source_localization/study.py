"""Localize a unit heat pulse from two simultaneous insulated-wall measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

TIME = 0.045
PAIRS = {
    "Opposite midpoints": [(0, .5), (1, .5)],
    "One wall": [(0, .2), (0, .8)],
    "Adjacent walls": [(0, .3), (.7, 0)],
}


def kernel(wall, source):
    """One-dimensional Neumann heat kernel, evaluated by reflected images."""
    shifts = 2 * np.arange(-4, 5)
    minus = wall - source[:, None] + shifts
    plus = wall + source[:, None] + shifts
    return (np.exp(-minus**2 / (4*TIME)) + np.exp(-plus**2 / (4*TIME))).sum(axis=1) / np.sqrt(4*np.pi*TIME)


def readings(points, sensors):
    return np.column_stack([kernel(x, points[:, 0]) * kernel(y, points[:, 1])
                            for x, y in sensors])


def run(output=Path(".")):
    axis = np.linspace(.05, .95, 91)
    grid = np.column_stack([v.ravel() for v in np.meshgrid(axis, axis)])
    rng = np.random.default_rng(24)
    truth = rng.uniform(.05, .95, (5000, 2))
    noise = rng.normal(size=truth.shape)
    rows = []
    fig, panels = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for panel, (name, sensors) in zip(panels, PAIRS.items()):
        bank = readings(grid, sensors)
        tree = cKDTree(bank)
        exact = readings(truth, sensors)
        for sigma in [0, .01, .05]:
            observed = exact + sigma*noise
            _, index = tree.query(observed)
            error = np.linalg.norm(grid[index] - truth, axis=1)
            rows.append([name, sigma, np.median(error), np.quantile(error, .9),
                         np.mean(error > .2)])
        # Maximum physical separation inside a fixed ball in measurement space.
        far = np.empty(len(grid))
        for i, point in enumerate(bank):
            neighbors = tree.query_ball_point(point, .05)
            far[i] = np.linalg.norm(grid[neighbors] - grid[i], axis=1).max()
        image = panel.imshow(far.reshape(len(axis), -1), origin="lower",
                             extent=(.045,.955,.045,.955), vmin=0, vmax=1.28,
                             cmap="magma", interpolation="nearest")
        panel.scatter(*np.array(sensors).T, marker="D", s=45, color="#00a6af",
                      edgecolor="black", clip_on=False, zorder=4)
        panel.set(title=name, xlabel="Source x", xlim=(0,1), ylim=(0,1), aspect="equal")
    panels[0].set_ylabel("Source y")
    fig.colorbar(image, ax=panels, shrink=.78, label="Farthest matching source (plate widths)")
    fig.suptitle("How far apart can two thermally similar sources be?")
    fig.savefig(output / "ambiguity.png", dpi=150)
    result = pd.DataFrame(rows, columns=["placement","noise_sd","median_error","p90_error","fraction_over_0.2"])
    result.to_csv(output / "results.csv", index=False)
    return result, fig


if __name__ == "__main__":
    results, _ = run()
    print(results.to_string(index=False))
