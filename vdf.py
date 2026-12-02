import numpy as np

def maxwellian(vx, vy, vz, sigma, drift = 0):
    coefficient = 1 / (2*np.pi*sigma**2)**(3/2)
    exponent = -((vx-drift)**2 + vy**2 + vz**2)
    return coefficient * np.exp(exponent / (2*sigma**2))

# Shared by the sampled VDF and the analytic resolution study.
BEAM_FRACTION = 0.05
BEAM_DRIFT = 2.0
CORE_SIGMA = 1.0
BEAM_SIGMA = 0.4


def core_beam(vx, vy, vz, alpha=BEAM_FRACTION, drift=BEAM_DRIFT,
              sigma_c=CORE_SIGMA, sigma_b=BEAM_SIGMA):
    core = maxwellian(vx, vy, vz, sigma_c)
    beam = maxwellian(vx, vy, vz, sigma_b, drift)

    return (1 - alpha) * core + alpha * beam


def population_vdf(vx, vy, vz, populations):
    """Density-weighted sum of field-aligned drifting bi-Maxwellians (x parallel)."""
    total = 0.
    for fraction, drift, parallel, perpendicular in populations:
        scale = (2*np.pi)**1.5 * parallel * perpendicular**2
        exponent = ((vx-drift)/parallel)**2 + (vy**2+vz**2)/perpendicular**2
        total = total + fraction / scale * np.exp(-0.5*exponent)
    return total
