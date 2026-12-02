"""Symmetric central-moment tensors for the separable core and beam model."""

from math import comb, erf, exp, pi, sqrt

import numpy as np

from vdf import BEAM_DRIFT, BEAM_FRACTION, BEAM_SIGMA, CORE_SIGMA


def axis_integrals(order, mean, sigma, center, L, nodes):
    """Integrals of (v-center)^k times a 1-D Gaussian, k=0,...,order."""
    if nodes is not None:
        dv = 2 * L / len(nodes)
        weights = dv * np.exp(-0.5 * ((nodes - mean) / sigma)**2) / (sqrt(2*pi) * sigma)
        return [np.sum(weights * (nodes - center)**k) for k in range(order + 1)]

    mass = 1.0
    left_pdf = right_pdf = 0.0
    if L is not None:
        scale = sqrt(2) * sigma
        mass = (erf((L - mean) / scale) - erf((-L - mean) / scale)) / 2
        left_pdf = exp(-0.5 * ((-L - mean) / sigma)**2) / (sqrt(2*pi) * sigma)
        right_pdf = exp(-0.5 * ((L - mean) / sigma)**2) / (sqrt(2*pi) * sigma)

    # Integration by parts; a finite interval contributes two endpoint terms.
    values = [mass]
    for k in range(1, order + 1):
        value = (mean - center) * values[k - 1]
        if k >= 2:
            value += (k - 1) * sigma**2 * values[k - 2]
        if L is not None:
            value += sigma**2 * ((-L-center)**(k-1) * left_pdf
                                 - (L-center)**(k-1) * right_pdf)
        values.append(value)
    return values


def components(order):
    """Distinct powers (a,b,c) in a symmetric rank-order tensor."""
    for a in range(order + 1):
        for b in range(order - a + 1):
            yield a, b, order - a - b


def mixture_moments(order=8, L=None, N=None, *, alpha=BEAM_FRACTION, sigma_b=BEAM_SIGMA):
    """Return M0=density, M1=bulk velocity, and unnormalized central tensors.

    N selects composite midpoint integration on [-L,L]^3. With N omitted
    use exact Gaussian integrals on that box, or over all space if L is None.
    """
    return population_moments([(1-alpha, 0.0, CORE_SIGMA, CORE_SIGMA),
                               (alpha, BEAM_DRIFT, sigma_b, sigma_b)], order, L, N)


def population_moments(populations, order=4, L=None, N=None):
    """Moments of normalized gyrotropic Gaussians in a field-aligned frame.

    Components are (density fraction, parallel drift, parallel sigma, perpendicular sigma).
    """
    if order < 1 or (L is not None and L <= 0):
        raise ValueError("order and any supplied half-width must be positive")
    nodes = None
    if N is not None:
        if L is None or N < 1:
            raise ValueError("sampled moments require a half-width and positive N")
        nodes = ((np.arange(N) + 0.5) / N * 2 - 1) * L

    axes = []
    density = momentum = 0.0
    for fraction, drift, sigma, sigma_perp in populations:
        transverse = axis_integrals(order, 0.0, sigma_perp, 0.0, L, nodes)
        axial = axis_integrals(1, drift, sigma, 0.0, L, nodes)
        weight = fraction * transverse[0]**2
        density += weight * axial[0]
        momentum += weight * axial[1]
        axes.append(transverse)

    ux = momentum / density
    moments = [np.array([density]), np.array([0.0, 0.0, ux])]
    axial_axes = [axis_integrals(order, drift, sigma, ux, L, nodes)
                  for _, drift, sigma, _ in populations]
    for k in range(2, order + 1):
        entries = []
        for a, b, c in components(k):
            # The integration box, midpoint grid and VDF are symmetric in y,z.
            if b % 2 or c % 2:
                entries.append(0.0)
                continue
            entries.append(sum(fraction * axial[a] * transverse[b] * transverse[c]
                               for (fraction, _, _, _), axial, transverse in
                               zip(populations, axial_axes, axes)))
        moments.append(np.array(entries))
    return moments


def tensor_errors(estimate, reference, scale):
    """Frobenius error at each order, normalized by the full-space norm."""
    errors = []
    for k, (value, target, full) in enumerate(zip(estimate, reference, scale)):
        # Count every ordered tensor entry represented by each distinct component.
        weights = [comb(k, a) * comb(k-a, b) for a, b, _ in components(k)]
        diff_squared = np.dot(weights, (value - target)**2)
        errors.append(sqrt(diff_squared / np.dot(weights, full**2)))
    return np.array(errors)
