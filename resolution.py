import numpy as np
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from vdf import core_beam
from grids import velocity_grid
from moments import density, bulk_velocity, third_moment, fourth_moment
from moments import pressure_tensor
from successive_moments import mixture_moments, tensor_errors

def calculate_moments(N=128, L=6):
    vx, vy, vz, dv = velocity_grid(N=N, L=L)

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


def run_study(output_dir, order=8):
    """Compare the midpoint grid, analytic finite box, and full-space VDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    full = mixture_moments(order)
    resolutions = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    limits = (4, 6, 8)
    fig, panels = plt.subplots(1, len(limits), figsize=(13, 4.7), sharey=True)
    with (output_dir / "successive_moment_errors.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["L", "N", "dv", "order", "total_relative_error",
                         "grid_error_over_full_norm", "box_error_over_full_norm"])
        for L, panel in zip(limits, panels):
            box = mixture_moments(order, L=L)
            box_errors = tensor_errors(box, full, full)
            curves = []
            for N in resolutions:
                grid = mixture_moments(order, L=L, N=N)
                total = tensor_errors(grid, full, full)
                grid_errors = tensor_errors(grid, box, full)
                curves.append(total)
                for k in range(order + 1):
                    writer.writerow([L, N, 2*L/N, k, total[k], grid_errors[k], box_errors[k]])
            for k, curve in enumerate(np.transpose(curves)):
                panel.loglog(resolutions, curve, ".-", label=f"M{k}")
            panel.axhline(0.01, color="black", ls="--", lw=1, label="1%")
            panel.set(title=f"Velocity limit L = {L}", xlabel="Cells per axis, N")
            panel.grid(alpha=0.25)
    panels[0].set_ylabel("Relative error against full-space moment")
    fig.suptitle("Core–beam moment accuracy with grid refinement")
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=order+2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(output_dir / "successive_moment_errors.png", dpi=180)
    return fig


if __name__ == "__main__":
    run_study(Path(__file__).parent / "results")
    plt.show()
