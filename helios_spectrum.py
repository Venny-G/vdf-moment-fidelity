"""Refit the proton-speed profile of the Helios 1 scan in Stansby et al., Fig. 1."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from beam_cases import ROOT, write_rows
from wind_spectrum import bin_average, coarsen, profile_moments


def native_profiles():
    path = ROOT / "data/h1y75d074h00m00s53_hdm.0"
    lines = path.read_text().splitlines()
    i = lines.index(" 1-D i1a integrated")
    profile = np.fromstring(lines[i+1], sep=" ")
    speed = np.fromstring(lines[i+3], sep=" ")
    # Effective channel edges on the logarithmic energy grid.
    mid = np.sqrt(speed[:-1] * speed[1:])
    edges = np.r_[speed[0]**2 / mid[0], mid, speed[-1]**2 / mid[-1]]
    left, right = edges[:-1], edges[1:]
    keep = right <= 949.  # proton/alpha divider in Fig. 1, top panel
    start = next(i for i, line in enumerate(lines) if line.startswith("Maximum of distribution"))
    end = next(i for i, line in enumerate(lines) if line.startswith(" 2-D electron"))
    rows = np.loadtxt(lines[start+1:end])
    # HDM mode transmits these 7 x 7 look directions. Unlisted cells in the
    # selected aperture contribute zero to the sum over recorded entries.
    az, el, energy = rows[:, :3].astype(int).T
    angle_ids, inverse = np.unique(np.c_[az, el], axis=0, return_inverse=True)
    _, first = np.unique(inverse, return_index=True)
    phi, theta = rows[first, -2:].T
    directions = np.c_[np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)]
    f = np.zeros((len(angle_ids), len(speed)))
    f[inverse, energy-1] = rows[:, 3]
    # Constant nominal angular widths cancel in normalized moments. cos(theta)
    # weights equal angular cells. v² dv occurs once, here, for the 3-D PSD.
    shell_per_dv = (left**2 + right*left + right**2) / 3
    by_direction = f * np.cos(theta[:, None]) * shell_per_dv
    return left[keep], right[keep], profile[keep]/profile[keep].max(), by_direction[:, keep], directions


def group_profile(left, right, height, size, offset):
    """Retain all channels, including partial groups at either boundary."""
    grouped = coarsen(left[offset:], right[offset:], height[offset:], size)
    if offset == 0:
        return grouped
    first = coarsen(left[:offset], right[:offset], height[:offset], offset)
    return tuple(np.r_[prefix, rest] for prefix, rest in zip(first, grouped))


def fit_components(left, right, height):
    # A unit peak is of order one after normalization. Weight by speed interval.
    weight = np.sqrt((right-left) / np.mean(right-left))
    bounds = ([0, left[0], 5] * 2, [np.inf, right[-1], 300] * 2)
    candidates = []
    for core_width in (25., 50.):
        for beam_speed in (690., 760., 840.):
            for beam_width in (25., 80.):
                start = [1., 615., core_width, .15, beam_speed, beam_width]
                result = least_squares(
                    lambda p: weight * (bin_average(left, right, p) - height),
                    start, bounds=bounds, x_scale="jac", max_nfev=3000,
                    ftol=1e-12, xtol=1e-12, gtol=1e-12)
                if result.success:
                    candidates.append(result)
    if not candidates:
        raise RuntimeError("All two-component fits failed")
    best = min(candidates, key=lambda fit: fit.cost)
    parts = best.x.reshape(2, 3)
    core, beam = parts[np.argsort(parts[:, 1])]
    window_left, window_right = left[:1], right[-1:]
    component_areas = [bin_average(window_left, window_right, part)[0] *
                       (window_right[0] - window_left[0]) for part in (core, beam)]
    fraction = component_areas[1] / sum(component_areas)
    return core, beam, fraction, np.any(best.active_mask != 0)


def velocity_moments(left, right, by_direction, directions):
    """Aperture moments at the look centers, uniform radial mass per unit speed within bins."""
    # Three Gauss nodes exactly integrate polynomials through degree five.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    half = (right-left)/2
    speeds = (left+half)[:, None] + half[:, None]*nodes
    mass = (by_direction[:, :, None]*half[None, :, None]*weights).ravel()
    velocity = (directions[:, None, None, :]*speeds[None, :, :, None]).reshape(-1, 3)
    total = mass.sum()
    mean = mass @ velocity / total
    x = velocity-mean
    moments = [total, mean]
    for order, expression in enumerate(
            ("n,ni,nj->ij", "n,ni,nj,nk->ijk", "n,ni,nj,nk,nl->ijkl"), start=2):
        moments.append(np.einsum(expression, mass/total, *([x]*order), optimize=True))
    return moments


def analyze():
    left, right, height, by_direction, directions = native_profiles()
    baseline = profile_moments(left, right, height)
    summaries, moments, tensors = [], [], []
    native_tensors = velocity_moments(left, right, by_direction, directions)
    fig, panels = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True,
                               constrained_layout=True)
    for size in (1, 2, 3):
        for offset in range(size):
            a, b, h = group_profile(left, right, height, size, offset)
            core, beam, fraction, bound = fit_components(a, b, h)
            grouped_directions = np.array([
                group_profile(left, right, row, size, offset)[2] for row in by_direction])
            grouped_tensors = velocity_moments(a, b, grouped_directions, directions)
            for order, (original, grouped) in enumerate(zip(native_tensors, grouped_tensors)):
                tensors.append(dict(group_size=size, offset=offset, order=order,
                                    relative_change=np.linalg.norm(grouped-original)/np.linalg.norm(original)))
            summaries.append(dict(group_size=size, offset=offset, bins=len(h),
                                  core_center_kms=core[1], core_sigma_kms=core[2],
                                  beam_center_kms=beam[1], beam_sigma_kms=beam[2],
                                  faster_component_area_fraction=fraction, fit_at_bound=bool(bound)))
            for order, (before, after) in enumerate(zip(baseline, profile_moments(a, b, h))):
                moments.append(dict(group_size=size, offset=offset, order=order,
                                    native=before, grouped=after,
                                    fractional_change=(after-before)/abs(before)))
            if offset == 0:
                ax = panels[size-1]
                edges = np.r_[a, b[-1]]
                ax.stairs(h, edges, color="black", label="Measured")
                ax.stairs(bin_average(a,b,core)+bin_average(a,b,beam), edges,
                          color="#19766b", label="Core + beam", linestyle="--")
                ax.stairs(bin_average(a,b,beam), edges, color="#9b4934",
                          label="Fitted beam")
                ax.set_title(f"{len(h)} bins" + (" (native)" if size == 1 else f" (groups of {size})"))
                ax.set_xlabel("Proton-equivalent speed (km/s)")
    panels[0].set_ylabel("Normalized I1a speed profile")
    panels[-1].legend(frameon=False)
    fig.suptitle("Helios 1  •  15 March 1975  00:00:53 UT")
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "helios_coarsening.png", dpi=180)
    plt.close(fig)
    write_rows(folder / "helios_velocity_moments.csv", tensors)
    write_rows(folder / "helios_fits.csv", summaries)
    write_rows(folder / "helios_speed_moments.csv", moments)
