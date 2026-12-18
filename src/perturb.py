"""Test-time perturbations for the robustness study.

All functions take x of shape (N, C, T) and return a perturbed copy. The
perturbation strength is defined relative to each trial's own signal power so
that results are comparable across subjects.
"""
import numpy as np

from common import FS


def trial_power(x):
    """Mean over channels of the per-channel temporal variance, (N, 1, 1)."""
    return x.var(axis=-1).mean(axis=-1)[:, None, None]


def add_white_noise(x, snr_db, rng):
    """Add independent white Gaussian noise at a given SNR (dB)."""
    # SNR = 10 log10(P_x / sigma^2)  =>  sigma = sqrt(P_x / 10^(SNR/10))
    sigma = np.sqrt(trial_power(x) / 10 ** (snr_db / 10.0))
    return x + sigma * rng.standard_normal(x.shape)


def add_baseline_drift(x, ratio, rng, f_range=(0.1, 0.5)):
    """Add slow sinusoidal drift with amplitude `ratio` x trial RMS.

    Frequency and phase are random per trial; the per-channel gain is drawn
    from U(0.5, 1.5) to mimic spatially non-uniform drift.
    """
    n, c, t = x.shape
    time = np.arange(t) / FS
    f = rng.uniform(*f_range, size=(n, 1, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(n, 1, 1))
    gain = rng.uniform(0.5, 1.5, size=(n, c, 1))
    amp = ratio * np.sqrt(trial_power(x))
    return x + amp * gain * np.sin(2 * np.pi * f * time + ph)


def add_channel_dropout(x, n_drop, rng):
    """Zero out `n_drop` random channels per trial (electrode failure)."""
    y = x.copy()
    for i in range(len(y)):
        y[i, rng.choice(y.shape[1], n_drop, replace=False)] = 0.0
    return y