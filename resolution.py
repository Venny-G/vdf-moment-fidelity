import numpy as np
import matplotlib.pyplot as plt

from vdf import core_beam
from grids import velocity_grid
from moments import density, bulk_velocity, third_moment, fourth_moment
from moments import heat_flux, pressure_tensor

def calculate_moments(N=128, L=6):
    vx, vy, vz, dv = velocity_grid(N=N, L=6)

    f = core_beam(vx, vy, vz)

    n = density(f, dv)
    u = bulk_velocity(f, vx, vy, vz, dv)
    P = pressure_tensor(f, vx, vy, vz, dv)
    Q = third_moment(f, vx, vy, vz, dv)
    R = fourth_moment(f, vx, vy, vz, dv)

    return [n, u, P, Q, R]

def relative_error(M, M_ref):
    M = np.asarray(M).flatten()
    M_ref = np.asarray(M_ref).flatten()

    return np.linalg.norm(M - M_ref) / np.linalg.norm(M_ref)

reference = calculate_moments(128)

resolutions = [4, 6, 8, 12, 16, 24, 32, 48, 64]

errors = np.zeros((len(resolutions), 5))

for i, N in enumerate(resolutions):

    M = calculate_moments(N)

    for k in range(5):
        errors[i, k] = relative_error(M[k], reference[k])

    print(N, errors[i])


dv = 12 / np.array(resolutions)

for k in range(5):
    plt.loglog(dv, errors[:, k],
               marker="o", label=f"Moment {k}")

plt.axhline(0.01, linestyle="--",
            color="gray", label="1% error")

plt.xlabel("Velocity-space spacing")
plt.ylabel("Relative moment error")
plt.title("Velocity-space resolution and moment fidelity")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()