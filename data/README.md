# Wind/SWE source data

Wicks et al. (2016) examined Wind Solar Wind Experiment Faraday cup measurements on 4 November 2008. Two distinct products from the paper are included here. [Paper and DOI](https://doi.org/10.3847/0004-637X/819/1/6) · [Open PDF](https://discovery.ucl.ac.uk/id/eprint/1482211/1/apj_819_1_6o.pdf)

- **wind_swe_20081104_fig2.csv** contains 11 contiguous central bins manually digitized from the black measured histogram in Fig. 2 (left, roughly midday on DOY 309.5). Velocities are in km/s and heights use the published plotted units of cm⁻³. The selected window spans 286.9–402.4 km/s. Calibration at the displayed scale used x pixels 449.5 and 812.2 for 250 and 500 km/s and y pixels 430 and 110 for 0 and 0.5 cm⁻³. One pixel is about 0.69 km/s or 0.0016 cm⁻³; rounding precision is not an instrument uncertainty. These readings cover the central profile and shoulder. They omit tail bins and contain no counting uncertainties.
- **wind_swe_20081104_table1.csv** contains the authors’ reported parameters and uncertainties for three 92-second intervals, indexed by their published fractional day of year. These fits use both parallel and perpendicular temperatures. They are distinct from the 1-D digitization. The three beam density fractions are 23%, 37% and 29%. Weak 0.1% populations elsewhere in this repository are controlled simulation inputs.

## Reconstructing a field-aligned VDF

Set total proton density to one and work in the core rest frame. For each population with density fraction w, use parallel standard deviation σ∥ = V_A sqrt(β∥/(2w)) and perpendicular standard deviation σ⊥ = σ∥ sqrt(T⊥/T∥). This follows from the definitions of parallel beta and Alfvén speed in the Table 1 note. The core is centered at zero and the beam at the tabulated relative drift. The velocity marginals of a drifting bi-Maxwellian are Gaussians. The central-value reconstructions use the reported point estimates and preserve the input uncertainties in the source CSV.

## Comparing against the published measured shape

Fit bin-averaged Gaussian profiles to the digitized heights by unweighted least squares. The two-bell fit has six free parameters and the one-bell fit has three. Leave-one-bin-out predictions are reported alongside in-sample residuals. That check measures interpolation within one spectrum; the bins share an instrument and event. The fitted amplitudes describe the plotted profile, and density fractions for 3-D reconstructions come from Table 1.

The coarsening operation computes width-weighted averages of neighboring plotted steps, starting at the left edge and retaining the last partial group. It preserves the area over the selected window by construction. The centroid and central moments in wind_profile_moments.csv summarize this 1-D plotted profile. A spacecraft count-response model and independent 3-D validation would require the original instrument products.
