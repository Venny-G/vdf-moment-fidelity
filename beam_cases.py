"""Core and beam distributions for the synthetic and Wind/SWE cases."""
import csv
from pathlib import Path

import numpy as np

from grids import velocity_grid
from moments import pressure_tensor
from successive_moments import population_moments
from vdf import BEAM_DRIFT, BEAM_FRACTION, BEAM_SIGMA, CORE_SIGMA, population_vdf
from weak_beam import norm, relative

ROOT = Path(__file__).resolve().parent


def synthetic_populations(primary, weak, width, weak_drift):
    if primary < 0 or weak < 0 or primary+weak > 1 or width <= 0:
        raise ValueError("Density fractions must fit within unit mass and width must be positive")
    return [(1-primary-weak, 0., CORE_SIGMA, CORE_SIGMA),
            (primary, BEAM_DRIFT, BEAM_SIGMA, BEAM_SIGMA),
            (weak, weak_drift, width, width)]


def wind_populations(row):
    """Convert Wicks Table 1 to unit-density populations in the proton core frame, km/s."""
    pops = []
    for label, drift in [('core', 0.), ('beam', float(row['drift_kms']))]:
        fraction = float(row[label+'_fraction'])
        sigma = float(row['alfven_kms']) * np.sqrt(float(row[label+'_beta_parallel'])/(2*fraction))
        perpendicular = sigma * np.sqrt(float(row[label+'_Tperp_over_Tpar']))
        pops.append((fraction, drift, sigma, perpendicular))
    return pops


def sweep(name, populations, control, L, unit):
    exact = population_moments(populations)
    exact_control = population_moments(control)
    _, drift, width, perpendicular = populations[-1]
    for N in (12, 16, 24, 32, 48, 64):
        grid = population_moments(populations, 4, L, N)
        reference_grid = population_moments(control, 4, L, N)
        dv = 2*L/N
        nodes = (np.arange(N)+.5)*dv-L
        near_x = np.min(abs(nodes-drift))
        near_y = np.min(abs(nodes))
        peak = np.exp(-.5*((near_x/width)**2+2*(near_y/perpendicular)**2))
        for k in range(5):
            delta = exact[k]-exact_control[k]
            sampled_delta = grid[k]-reference_grid[k]
            yield dict(case=name, velocity_unit=unit, L=L, N=N, dv=dv, order=k,
                       total_rel=relative(norm(grid[k]-exact[k],k),norm(exact[k],k)),
                       perturb_rel=relative(norm(sampled_delta-delta,k),norm(delta,k)),
                       perturb_abs=norm(sampled_delta-delta,k), beam_peak_fraction=peak)


def narrow_beam_alignment():
    """Translate the mixture and its control together on the same midpoint grid."""
    n, limit = 24, 6.
    vx, vy, vz, dv = velocity_grid(N=n, L=limit)
    mixture = synthetic_populations(BEAM_FRACTION, .001, .2, -2.)
    control = synthetic_populations(BEAM_FRACTION, 0., .2, -2.)

    def reference_pressure(pops):
        # Full-space central pressure is invariant under a common translation.
        zz, yz, yy, xz, xy, xx = population_moments(pops, order=2)[2]
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

    exact = reference_pressure(mixture)
    delta = exact - reference_pressure(control)
    weak = mixture[-1]
    true_peak = population_vdf(weak[1], 0., 0., [weak])
    for offset in (0., .25, .5):
        shift = offset * dv
        coords = (vx-shift, vy-shift, vz-shift)
        sampled = pressure_tensor(population_vdf(*coords, mixture), vx, vy, vz, dv)
        background = pressure_tensor(population_vdf(*coords, control), vx, vy, vz, dv)
        yield dict(N=n, L=limit, dv=dv, shift_cells_each_axis=offset,
                   beam_peak_fraction=population_vdf(*coords, [weak]).max()/true_peak,
                   pressure_total_rel=np.linalg.norm(sampled-exact)/np.linalg.norm(exact),
                   pressure_perturb_rel=np.linalg.norm(sampled-background-delta)/np.linalg.norm(delta))


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=first,lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def generate():
    folder = ROOT/'results'
    folder.mkdir(exist_ok=True)
    rows = []
    for primary, drift, label in [(0., 2., 'core_and_weak'), (BEAM_FRACTION, -2., 'core_primary_weak')]:
        for weak, width in [(0.001,.4),(.01,.4),(.001,.2)]:
            pops = synthetic_populations(primary, weak, width, drift)
            control = synthetic_populations(primary, 0., width, drift)
            rows.extend(sweep(f'{label}_fraction{weak}_width{width}', pops, control, 6., 'core_sigma'))
    write_rows(folder/'beam_injections.csv', rows)
    write_rows(folder/'narrow_beam_alignment.csv', narrow_beam_alignment())

    with (ROOT/'data'/'wind_swe_20081104_table1.csv').open() as f:
        rows = []
        for row in csv.DictReader(f):
            pops = wind_populations(row)
            core = pops[0]
            control = [(1., *core[1:])]
            # A fixed, wide box in physical units covers the broadest fitted component.
            rows.extend(sweep('wind_fit_DOY'+row['doy'], pops, control, 300., 'km/s'))
        write_rows(folder/'wind_fit_coarsening.csv', rows)

    # Midpoint axial marginal of each 3-D sampled population; summing over y,z
    # with dv² preserves transverse undersampling in these synthetic profiles.
    rows = []
    for N in (12,24,48):
        dv = 12/N
        v = (np.arange(N)+.5)*dv-6
        grid = np.meshgrid(v,v,v,indexing='ij',sparse=True)
        pops = synthetic_populations(BEAM_FRACTION,.001,.4,-2.)
        marginals = [population_vdf(*grid,[pop]).sum(axis=(1,2))*dv**2 for pop in pops]
        for x,c,b,w in zip(v,*marginals):
            rows.append(dict(N=N,vx=x,core=c,primary=b,weak=w,total=c+b+w))
    write_rows(folder/'three_population_profiles.csv', rows)
