"""Fall MTH 233 experiment. Run with python weak_beam.py (NumPy only)."""
import csv
from math import comb
from pathlib import Path

import numpy as np

from successive_moments import components, mixture_moments
from moments import pressure_tensor
from vdf import BEAM_DRIFT, core_beam, maxwellian


def norm(tensor, order):
    weights = [comb(order, a) * comb(order-a, b) for a, b, _ in components(order)]
    return np.sqrt(np.dot(weights, tensor**2))


def relative(numerator, denominator):
    return numerator / denominator if denominator else None


def entropy(nodes, weights, alpha, width):
    """Normalized differential entropy H=log(mass)-integral(f log f)/mass."""
    y, z = nodes[:, None], nodes[None, :]
    area = weights[:, None] * weights[None, :]
    mass = flogf = 0.0
    for x, dx in zip(nodes, weights):
        f = core_beam(x, y, z, alpha=alpha, sigma_b=width)
        mass += dx * np.sum(area * f)
        flogf += dx * np.sum(area * f * np.log(f))
    return np.log(mass) - flogf / mass


def entropy_reference(L, alpha, width, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return entropy(L*nodes, L*weights, alpha, width) - entropy(L*nodes, L*weights, 0, width)


def midpoint_case(L, N, alpha, width):
    nodes = ((np.arange(N) + 0.5) / N * 2 - 1) * L
    dv = 2*L/N
    weights = np.full(N, dv)
    h = entropy(nodes, weights, alpha, width) - entropy(nodes, weights, 0, width)
    # The 3-D maximum of the Gaussian occurs at the closest grid node on each axis.
    x = nodes[np.argmin(abs(nodes-BEAM_DRIFT))]
    yz = nodes[np.argmin(abs(nodes))]
    peak = maxwellian(x, yz, yz, width, BEAM_DRIFT) / maxwellian(BEAM_DRIFT, 0, 0, width, BEAM_DRIFT)
    return h, peak


def results():
    # Baseline refinement, one-factor population/width controls, matched-spacing box check.
    cases = [(6, n, .001, .4) for n in (12, 16, 24, 32, 48)]
    cases += [(6, 24, .01, .4), (6, 24, .001, .2), (8, 32, .001, .4)]
    references = {}
    for L, N, alpha, width in cases:
        key = L, alpha, width
        if key not in references:
            references[key] = [entropy_reference(L, alpha, width, p) for p in (144, 192)]
        first, ref = references[key]
        h, peak = midpoint_case(L, N, alpha, width)
        grid = mixture_moments(4, L, N, alpha=alpha, sigma_b=width)
        exact = mixture_moments(4, alpha=alpha, sigma_b=width)
        core_grid = mixture_moments(4, L, N, alpha=0)
        core = mixture_moments(4, alpha=0)
        for k in range(5):
            delta = exact[k] - core[k]
            delta_grid = grid[k] - core_grid[k]
            absolute = norm(delta_grid-delta, k)
            yield dict(L=L, N=N, alpha=alpha, sigma_b=width, dv=2*L/N, order=k,
                       total_rel=relative(norm(grid[k]-exact[k], k), norm(exact[k], k)),
                       perturb_abs=absolute, perturb_rel=relative(absolute, norm(delta, k)),
                       exact_perturb_over_total=relative(norm(delta, k), norm(exact[k], k)),
                       peak_fraction=peak, entropy_change_grid=h, entropy_change_box=ref,
                       entropy_change_rel=relative(abs(h-ref), abs(ref)),
                       entropy_reference_abs_difference=abs(first-ref))


def alignment_results():
    """Translate both populations together inside the same box, preserving their drift."""
    L, N, alpha, width = 6, 24, .001, .4
    dv = 2*L/N
    v = (np.arange(N) + .5)*dv - L
    vx, vy, vz = np.meshgrid(v, v, v, indexing="ij")
    # Compact order-2 component order is zz, yz, yy, xz, xy, xx.
    zz, yz, yy, xz, xy, xx = mixture_moments(2, alpha=alpha, sigma_b=width)[2]
    exact = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    for phase in (0, .25, .5):
        shift = phase*dv
        x, y, z = vx-shift, vy-shift, vz-shift
        f = core_beam(x, y, z, alpha=alpha, sigma_b=width)
        p = pressure_tensor(f, vx, vy, vz, dv)
        peak = maxwellian(x, y, z, width, BEAM_DRIFT).max() / maxwellian(BEAM_DRIFT, 0, 0, width, BEAM_DRIFT)
        yield dict(shift_cells_each_axis=phase, peak_fraction=peak,
                   pressure_total_rel=np.linalg.norm(p-exact)/np.linalg.norm(exact))


def write_csv():
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    for name, rows in [("weak_beam", list(results())), ("beam_alignment", list(alignment_results()))]:
        with (folder / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    write_csv()
