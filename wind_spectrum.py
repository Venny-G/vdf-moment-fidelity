"""Fit the published Wind histogram and coarsen its plotted profile."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from beam_cases import ROOT, write_rows


def bin_average(left, right, parameters):
    """Uniform average of a Gaussian sum over each velocity interval."""
    values = np.zeros_like(left, dtype=float)
    for height, center, sigma in np.reshape(parameters, (-1, 3)):
        mass = ndtr((right-center)/sigma) - ndtr((left-center)/sigma)
        values += height * np.sqrt(2*np.pi) * sigma * mass / (right-left)
    return values


def fit(left, right, density, count):
    starts = [[.4, 325., 20.]] if count == 1 else [
        [.4, 320., 12., .18, 370., 16.],
        [.35, 315., 18., .12, 365., 23.],
        [.25, 325., 28., .20, 355., 15.],
    ]
    bounds = ([0, min(left), 2]*count, [2, max(right), 100]*count)
    fits = [least_squares(lambda p: bin_average(left,right,p)-density, start,
                          bounds=bounds) for start in starts]
    best = min(fits, key=lambda result: result.cost)
    if not best.success:
        raise RuntimeError(best.message)
    parts = best.x.reshape(count, 3)
    return parts[np.argsort(parts[:, 1])].ravel()


def coarsen(left, right, density, group):
    """Average contiguous plotted steps, preserving their area including the last bin."""
    starts = np.arange(0, len(left), group)
    stops = np.minimum(starts+group, len(left))
    area = np.add.reduceat((right-left)*density, starts)
    return left[starts], right[stops-1], area/(right[stops-1]-left[starts])


def profile_moments(left, right, height):
    """Area, centroid, and normalized central moments of the plotted step profile."""
    area = np.dot(height, right-left)
    center = np.dot(height*(right-left), (right+left)/2)/area
    central = [np.dot(height, ((right-center)**(k+1)-(left-center)**(k+1))/(k+1))/area
               for k in (2, 3, 4)]
    return np.array([area, center, *central])


def analyze():
    path = ROOT/'data/wind_swe_20081104_fig2.csv'
    left, right, density = np.loadtxt(path, delimiter=',', skiprows=1, unpack=True)
    folder = ROOT/'results'
    folder.mkdir(exist_ok=True)
    fig, (ax, coarse_ax) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True,
                                         constrained_layout=True)
    edges = np.r_[left, right[-1]]
    records = []
    predictions = []
    for count, color in [(1,'#a26337'),(2,'#147777')]:
        params = fit(left, right, density, count)
        fitted = bin_average(left, right, params)
        holdout = np.empty_like(density)
        for k in range(len(left)):
            train = np.arange(len(left)) != k
            other = fit(left[train], right[train], density[train], count)
            holdout[k] = bin_average(left[k:k+1],right[k:k+1],other)[0]
        rms = np.sqrt(np.mean((density-fitted)**2))
        cv_rms = np.sqrt(np.mean((density-holdout)**2))
        for index, (height, center, sigma) in enumerate(params.reshape(-1,3),1):
            records.append(dict(bells=count, component=index, center_kms=center, sigma_kms=sigma,
                                height_cm3=height, rmse_cm3=rms, leave_one_bin_out_rmse_cm3=cv_rms))
        predictions.extend(dict(bells=count,left_kms=a,right_kms=b,measured_cm3=y,
                                fitted_cm3=f,held_out_prediction_cm3=h)
                           for a,b,y,f,h in zip(left,right,density,fitted,holdout))
        v = np.linspace(edges[0],edges[-1],400)
        profile = sum(height*np.exp(-.5*((v-center)/sigma)**2)
                      for height,center,sigma in params.reshape(-1,3))
        ax.plot(v,profile,color=color,label='One bell' if count == 1 else 'Two bells')
    ax.stairs(density,edges,baseline=None,color='#222222',label='Digitized Wind bins',lw=1.7)
    coarse_ax.stairs(density,edges,baseline=None,color='#92999b',label='Original 11 bins')
    coarse_rows = []
    moment_rows = []
    original = profile_moments(left, right, density)
    for group in (2,3):
        a,b,h = coarsen(left,right,density,group)
        coarse = profile_moments(a, b, h)
        for k, (before, after) in enumerate(zip(original, coarse)):
            moment_rows.append(dict(bins_per_group=group, order=k, original=before, grouped=after,
                                    relative_change=abs(after-before)/abs(before)))
        coarse_rows.extend(dict(bins_per_group=group,left_kms=x,right_kms=y,mean_cm3=z)
                           for x,y,z in zip(a,b,h))
        if group == 3:
            coarse_ax.stairs(h,np.r_[a,b[-1]],baseline=None,color='#147777',lw=2.3,
                             label='Adjacent bins grouped in threes')
    ax.set_title('Can one bell describe the shoulder?')
    coarse_ax.set_title('What happens on a coarser grid?')
    ax.set_ylabel('Plotted density (cm⁻³)')
    for panel in (ax,coarse_ax):
        panel.set_xlabel('Velocity along the look direction (km/s)')
        panel.set_ylim(bottom=0)
        panel.spines[['right','top']].set_visible(False)
        panel.legend(fontsize=8,frameon=False)
    fig.savefig(folder/'wind_shoulder.png',dpi=150)
    plt.close(fig)
    write_rows(folder/'wind_spectrum_fits.csv',records)
    write_rows(folder/'wind_bin_predictions.csv',predictions)
    write_rows(folder/'wind_grouped_bins.csv',coarse_rows)
    write_rows(folder/'wind_profile_moments.csv',moment_rows)


if __name__ == '__main__':
    analyze()
