# vdf-moment-fidelity

Calc-III Honors Project - Computational VDF and successive moment fidelity.

This project studies how finite velocity-space resolution affects the moments of a non-Maxwellian plasma distribution. The first test case is a three-dimensional Gaussian core plus a narrow drifting beam.

## Core plus a shoulder: simulations and a Wind measurement

The fall question is whether a well-integrated low-order moment can conceal a poorly sampled secondary population. Start with the [observed shoulder](results/wind_shoulder.png) and [measurement provenance](data/README.md).

- Run `python beam_cases.py` with NumPy for the [injection sweep](results/beam_injections.csv), [sampled three-population profiles](results/three_population_profiles.csv), and [reconstructed Wind cases](results/wind_fit_coarsening.csv). All relative errors are fractions. M0 through M4 use the conventions below. Peak recovery refers to the labeled secondary Gaussian in the simulation.
- The bell-plus-shoulder model uses (1−α) core + α beam. The three-population control uses (1−b−α) core + b primary + α weak beam. The injected fraction comes from the core, keeping total density and the primary beam fixed. We set b = 0.05, core width 1, primary width 0.4, primary drift +2, and weak-beam drift −2 in the three-population test. The simple two-population test places its beam at +2. Opposite drift in the three-population case is a synthetic choice. With widths 0.4 and weak fraction 0.001, the 12³ three-population case gives 2.37% total pressure error, 28.4% error in the weak-induced pressure change, and 9.60% peak recovery.
- Run `python wind_spectrum.py` with NumPy, SciPy and Matplotlib to compare one and two bells on the [digitized Wind histogram](data/wind_swe_20081104_fig2.csv). Inspect [bin-by-bin predictions](results/wind_bin_predictions.csv) and [profile changes under coarsening](results/wind_profile_moments.csv). Grouping three adjacent bins removes the secondary local maximum while changing the windowed centroid by 0.10 km/s. The original 11-bin spectrum is the reference for this operation.
- Run `python -m unittest test_beam_cases test_weak_beam test_successive_moments` to check the simulations and rebinning.

## Baseline

Normalized density is 1. The core standard deviation is 1, the beam standard deviation is 0.4, the beam fraction is 0.05, and its drift along x is 2. The velocity domain is [-6, 6] along each axis.

The initial goal is to verify density, bulk velocity, the second central moment, and the third central moment against the analytical Gaussian-mixture values before studying coarse grids.

## Successive-moment resolution study

Run `python resolution.py` with NumPy and Matplotlib installed. It writes the [error table](results/successive_moment_errors.csv) and [convergence plot](results/successive_moment_errors.png) for 11 resolutions on each of three velocity domains. To run without a display, use `MPLBACKEND=Agg python resolution.py`.

Here, M0 is density, M1 is bulk velocity, and M2 through M8 are full central tensors integrated against the VDF. Each reference and grid uses its own bulk velocity for centering. The sampled calculation factors each isotropic Gaussian into three one-dimensional midpoint sums. It counts each tensor component with its permutation multiplicity when computing a Frobenius norm. This gives the same tensor error as direct 3-D midpoint integration for this model.

Each row gives three error norms, all divided by the corresponding full-space moment norm. Total error compares the grid with the full-space Gaussian mixture. Grid error compares the grid with the exact finite-box integral. Box error compares the finite-box and full-space integrals. The underlying differences add as tensors, so their norms need not add. The finite-box reference uses integration by parts with endpoint terms.

| Velocity box | First tested grid with total error below 1% for every order through 8 |
| --- | --- |
| [-4, 4]³ | None through 128 cells per axis |
| [-6, 6]³ | 24 cells per axis |
| [-8, 8]³ | 32 cells per axis |

At L = 6 and N = 16, M3 has 3.51% error while M8 has 0.0991% error. Moment order alone does not rank grid accuracy. To isolate the effect of velocity coverage, compare rows at the same spacing. At Δv = 0.25, widening L from 4 to 6 lowers M8 total error from 4.01% to 0.00210%. Higher powers of velocity give more weight to the tails.

Run `python -m unittest test_successive_moments` to check the factored quadrature against direct 3-D sums and the Gaussian references against known moments.

## Fall honors checkpoint: can accurate moments conceal a weak beam?

Run `python weak_beam.py` (Python and NumPy) to regenerate the [moment and entropy results](results/weak_beam.csv) and [grid-placement check](results/beam_alignment.csv). The experiment uses orders 0–4, a unit-density Gaussian core-only control, and a baseline 0.1% drifting population. Five midpoint grids and three one-factor controls test resolution, width, population and finite-domain sensitivity.

Each relative error in the CSV is a fraction. Perturbations are differences between the mixture and the unit-density core. Each distribution uses its own bulk velocity. The exact density perturbation is zero, so its relative error field is empty. Moment references are full-space analytic Gaussian integrals. The entropy change compares the normalized mixture and core on the same finite box using natural logarithms, with independent product Gauss–Legendre references at 144 and 192 nodes per axis. The sampled peak fraction uses the known beam component at the closest three-dimensional midpoint. The alignment file translates both populations by the listed fraction of a cell in each coordinate at fixed relative drift.

On the baseline 12³ grid, total pressure error is 0.0520% and pressure perturbation error is 26.7%. On the 24³ grid, all five total moment errors fall below 0.0047% while the sampled peak reaches 55.7% of the analytical maximum. These are results for the specified model, sampling convention, and grid placement.
