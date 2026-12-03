import numpy as np

def velocity_grid(N=128, L=6):
    """Return the velocity midpoints and cell width on a cubic grid."""
    dv = 2*L/N
    v = np.linspace(-L + dv/2, L - dv/2, N)
    vx, vy, vz = np.meshgrid(v, v, v, indexing='ij')

    return vx, vy, vz, dv
