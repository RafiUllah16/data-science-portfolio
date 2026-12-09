# When the mesh makes dye look diffusive

**Rafi Ullah · Project 26**

Can a passive dye pulse appear to diffuse in a flow whose physical diffusivity is exactly zero? This controlled numerical experiment transports a Gaussian through one quarter of a periodic unit domain at unit speed. It measures the increase in spatial variance and asks how much diffusion an observer would infer from that spreading.

![Apparent diffusivity against Courant number at four resolutions](apparent-diffusion.png)

## Why the pulse spreads

The first-order upwind scheme moves a fraction C of each cell's dye one cell downstream per step. The rest stays in place. This update adds C(1−C)Δx² to the variance per step on an unwrapped grid. Dividing by twice the time step gives the apparent diffusivity UΔx(1−C)/2. Here the pulse stays far from the periodic seam, so ordinary spatial moments approximate the unwrapped moments.

## Results

At C = 0.5, increasing the mesh from 80 to 640 cells reduces apparent diffusivity eightfold, from 0.003125 to 0.000390625. At C = 1 each update shifts every value by exactly one cell and preserves the initial pulse shape. Thus taking smaller time steps on the same grid can actually increase artificial spreading for this particular scheme.

## Reproduce

Run the self-contained notebook, or install numpy, pandas and matplotlib and run `python study.py`. The 16 simulations cover four grid sizes and four Courant numbers. Each run checks conservation of total dye, nonnegative concentrations and agreement with the analytical diffusivity to an absolute tolerance of 1e-8. Outputs include the CSV and figure. The benchmark assumes constant velocity in one dimension and contains no experimental measurements.
