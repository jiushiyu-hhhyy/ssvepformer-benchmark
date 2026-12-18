"""Shared utilities: data loading, preprocessing, and evaluation metrics.

Dataset: Tsinghua Benchmark SSVEP dataset (Wang et al., 2017, IEEE TNSRE).
35 subjects x 40 targets x 6 blocks, 64 channels, 250 Hz, 6 s epochs.
"""
import os
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, iirnotch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "data", "cache_9ch.npy")

FS = 250                       # sampling rate after downsampling (Hz)
N_SUBJ, N_CLS, N_BLK = 35, 40, 6
PRE_STIM = 0.5                 # seconds of pre-stimulus data in each epoch
LATENCY = 0.14                 # visual latency (s), standard for this dataset
START = int((PRE_STIM + LATENCY) * FS)   # first sample used after onset

# 0-based indices of 9 parieto-occipital channels in the 64-ch montage:
# Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2
CH_NAMES = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]
CH_IDX = [47, 53, 54, 55, 56, 57, 60, 61, 62]

# 40 stimulus freqs in the dataset's own target order (8, 9, ..., 15, 8.2, 9.2, ...),
# read from Freq_Phase.mat rather than assumed to be monotonic.
FREQS = np.round(sio.loadmat(os.path.join(ROOT, "data", "Freq_Phase.mat"))
                 ["freqs"].ravel().astype(float), 1)


def bandpass(x, lo=6.0, hi=80.0, fs=FS, order=4):
    """Zero-phase Butterworth band-pass along the last axis."""
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def notch50(x, fs=FS, q=30.0):
    b, a = iirnotch(50.0 / (fs / 2), q)
    return filtfilt(b, a, x, axis=-1)


def build_cache():
    """Load every S*.mat, keep 9 channels, filter, and store as one array.

    Output shape: (35, 40, 6, 9, 1500) float32 (subject, target, block, ch, t).
    """
    out = np.zeros((N_SUBJ, N_CLS, N_BLK, len(CH_IDX), 1500), np.float32)
    for s in range(N_SUBJ):
        m = sio.loadmat(os.path.join(RAW_DIR, f"S{s + 1}.mat"))["data"]
        x = m[CH_IDX]                      # (9, 1500, 40, 6)
        x = np.transpose(x, (2, 3, 0, 1))  # (40, 6, 9, 1500)
        x = notch50(bandpass(x))
        out[s] = x.astype(np.float32)
        print(f"S{s + 1} cached", flush=True)
    np.save(CACHE, out)
    return out


def load_data():
    """Return cached array (35, 40, 6, 9, 1500), building it if needed."""
    if not os.path.exists(CACHE):
        return build_cache()
    return np.load(CACHE, mmap_mode="r")


def get_windows(x, win_s=1.0, offset_s=0.0):
    """Crop a window of `win_s` seconds, starting `offset_s` after latency."""
    a = START + int(offset_s * FS)
    return x[..., a:a + int(win_s * FS)]


def itr_bits_per_min(acc, n=N_CLS, t_sec=1.0):
    """Wolpaw information transfer rate in bits/min.

    t_sec should include the gaze-shift time for a fair online estimate.
    """
    acc = float(np.clip(acc, 1e-9, 1 - 1e-9))
    if acc <= 1.0 / n:
        return 0.0
    b = np.log2(n) + acc * np.log2(acc) + (1 - acc) * np.log2((1 - acc) / (n - 1))
    return b * 60.0 / t_sec


def confusion(y_true, y_pred, n=N_CLS):
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm