# Velocity-space resolution and plasma moments

MTH 233 honors project, Waubonsee Community College.

Can a coarse velocity grid give accurate plasma moments while missing a weak proton beam? This project compares midpoint sums on a 3-D grid with exact Gaussian-mixture moments. A separate calculation groups velocity bins from a measured Wind/SWE proton spectrum.

## Weak-beam results

The two-population baseline has a stationary core of width 1 and a beam of width 0.4 centered at +2. The beam accounts for 0.1% of the particles. On a 12³ grid over [−6, 6]³, total pressure has 0.052% error, but the change in pressure caused by adding the beam has 26.7% error. On a 24³ grid, all five moments through fourth order have less than 0.0047% error, while the largest sampled beam value reaches 55.7% of its true peak. [Moment and entropy results](results/weak_beam.csv) · [Grid alignment](results/beam_alignment.csv)

The three-population case adds the weak beam at −2 while keeping a 5% primary beam at +2. Both beams have width 0.4. Increasing the weak fraction reduces the core fraction by the same amount. On the 12³ grid the total pressure error is 2.37%, and the error in the pressure change due to the weak beam is 28.4%. The opposite drift is a simulation choice. [Population comparisons](results/beam_injections.csv) · [Sampled profiles](results/three_population_profiles.csv)

For a 0.1% third population of width 0.2 on the 24³ grid, translating the entire mixture by 0, ¼, and ½ cell along each axis changes peak recovery from 9.60% to 55.66% to 100%. Total pressure error stays below 0.07% at all three placements, while error in the weak-beam pressure change is 27.64%, 6.79%, and 32.65%, respectively. A midpoint can land on the peak while neighboring cells still sample the beam too sparsely to recover its pressure contribution. Run `python run_analysis.py beam_cases` to reproduce the [placement table](results/narrow_beam_alignment.csv).

In the Wind example, grouping three adjacent velocity bins removes the smaller local peak. The centroid over the 11 digitized bins shifts by 0.10 km/s. [Spectrum plot](results/wind_shoulder.png) · [Data source and digitization](data/README.md) · [Profile moments](results/wind_profile_moments.csv)

## Measured Helios proton spectrum

Helios 1 recorded the fast-wind spectrum in Stansby et al. (2020), Fig. 1, on 15 March 1975 at 00:00:53 UT. Of 32 measured speed channels, 23 fall fully below the published proton/alpha divider. The authors’ archived 3-D estimates for this scan imply a beam number fraction of 8.91%. Fitting two Gaussian components to that one-dimensional profile assigns 9.97% of the fitted area in this window to the faster component. Grouping adjacent channels in pairs from the low-speed edge increases its fitted share to 24.05% and its width from 52 to 111 km/s. Over the same window and grouping, the bulk velocity vector from the directional measurements changes by 0.096% and the second central tensor by 9.44%. All triplet fits reach a parameter bound.

[Scan and method](data/README.md#helios-1-fast-wind-spectrum) · [Speed-profile fits](results/helios_fits.csv) · [Profile moments](results/helios_speed_moments.csv) · [Directional moments](results/helios_velocity_moments.csv) · [Plot](results/helios_coarsening.png)

## Run the calculations

Run these commands from the repository root. The simulations use NumPy. The resolution plot also uses Matplotlib, and the Wind spectrum fit uses SciPy and Matplotlib.

| Command | Output |
| --- | --- |
| `python run_analysis.py weak_beam` | Moments through fourth order, entropy, and beam peak recovery |
| `python run_analysis.py beam_cases` | Two- and three-population simulations and reconstructions from published Wind fit parameters |
| `python run_analysis.py wind_spectrum` | One- and two-Gaussian fits, grouped bins, centroid, and higher moments |
| `python run_analysis.py helios_spectrum` | Refit the measured Helios speed profile and compare moments across bin groupings |
| `python run_analysis.py resolution` | Grid spacing and domain-width comparison through eighth order |

To run the tests, use `python -m unittest test_beam_cases test_weak_beam test_successive_moments test_helios_spectrum`. For plots without a display, set `MPLBACKEND=Agg`.

## Definitions

M0 is density and M1 is bulk velocity. M2 and higher orders are central moment tensors. Each sampled and reference distribution uses its own bulk velocity. Tensor errors use the Frobenius norm, counting each ordered component. The CSV files give relative errors as fractions.

The weak-beam pressure change compares the mixture with its unit-density background on the same grid. The exact density change is zero, so its relative error is undefined. Entropy uses the normalized mixture and background on the same finite box. The reference calculation uses Gauss–Legendre quadrature at 144 and 192 nodes per axis.

## Velocity-domain comparison

The higher-order study uses a 5% beam. All moments through eighth order first fall below 1% total error at 24 cells per axis for [−6, 6]³ and 32 for [−8, 8]³. On [−4, 4]³, none of the tested grids through 128 cells per axis meet that criterion. At a fixed spacing of 0.25, widening the half-width from 4 to 6 reduces eighth-moment error from 4.01% to 0.00210%.

The table gives errors against both the analytic finite-box integral and the full-space integral. Each error is scaled by the corresponding full-space moment norm. [Resolution table](results/successive_moment_errors.csv) · [Convergence plot](results/successive_moment_errors.png)
