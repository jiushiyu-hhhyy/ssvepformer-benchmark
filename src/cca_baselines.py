"""Training-free baselines: standard CCA and filter-bank CCA (FBCCA).

Reference: Chen et al., "Filter bank canonical correlation analysis for
implementing a high-speed SSVEP-based BCI", J. Neural Eng., 2015.
"""
import os
import numpy as np
from scipy.signal import butter, filtfilt
from common import (FS, FREQS, N_SUBJ, N_CLS, N_BLK, ROOT, START,
                    load_data, itr_bits_per_min)

N_HARM = 5
N_BANDS = 5
FB_A, FB_B = 1.25, 0.25          # sub-band weights w_k = k^-a + b
WINDOWS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]


def reference_q(t_len, n_harm=N_HARM):
    """Orthonormal bases of sin/cos references, shape (40, T, 2*n_harm)."""
    t = np.arange(t_len) / FS
    qs = []
    for f in FREQS:
        y = np.concatenate([[np.sin(2 * np.pi * h * f * t),
                             np.cos(2 * np.pi * h * f * t)]
                            for h in range(1, n_harm + 1)]).T
        qs.append(np.linalg.qr(y)[0])
    return np.stack(qs)


def cca_scores(x, q_ref):
    """Max canonical correlation of each trial with each reference.

    x: (n_trials, C, T); q_ref: (40, T, 2H) -> scores (n_trials, 40).
    """
    x = x - x.mean(-1, keepdims=True)
    qx = np.linalg.qr(np.transpose(x, (0, 2, 1)))[0]        # (N, T, C)
    m = np.einsum("ntc,ftk->nfck", qx, q_ref)               # (N, 40, C, 2H)
    return np.linalg.svd(m, compute_uv=False)[..., 0]


def filter_bank(x, n_bands=N_BANDS, hi=80.0):
    """Zero-phase sub-band filtering; band k passes [8k, hi] Hz."""
    outs = []
    for k in range(1, n_bands + 1):
        b, a = butter(4, [8.0 * k / (FS / 2), hi / (FS / 2)], btype="band")
        outs.append(filtfilt(b, a, x, axis=-1))
    return np.stack(outs)                                   # (K, N, C, T)


def run_subject(xs, win_s):
    """xs: (40, 6, C, 1500) of one subject; returns y_true, pred_cca, pred_fb."""
    n_samp = int(win_s * FS)
    x = xs.reshape(-1, *xs.shape[2:])                       # (240, C, 1500)
    y = np.repeat(np.arange(N_CLS), N_BLK)
    fb = filter_bank(x)[..., START:START + n_samp]
    q_ref = reference_q(n_samp)
    s_cca = cca_scores(x[..., START:START + n_samp], q_ref)
    w = (np.arange(1, N_BANDS + 1) ** -FB_A + FB_B)[:, None, None]
    s_fb = sum(w[k] * cca_scores(fb[k], q_ref) ** 2 for k in range(N_BANDS))
    return y, s_cca.argmax(1), s_fb.argmax(1)


def main():
    data = load_data()
    acc = np.zeros((2, len(WINDOWS), N_SUBJ))
    preds = {}
    for wi, win in enumerate(WINDOWS):
        for s in range(N_SUBJ):
            y, p1, p2 = run_subject(np.asarray(data[s]), win)
            acc[0, wi, s], acc[1, wi, s] = (p1 == y).mean(), (p2 == y).mean()
            if win == 1.0:
                preds[s] = (y, p1, p2)
        print(f"win={win:.1f}s  CCA {acc[0, wi].mean():.3f}  "
              f"FBCCA {acc[1, wi].mean():.3f}", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    np.savez(os.path.join(ROOT, "results", "cca_results.npz"),
             acc=acc, windows=np.array(WINDOWS),
             y=np.concatenate([preds[s][0] for s in range(N_SUBJ)]),
             p_cca=np.concatenate([preds[s][1] for s in range(N_SUBJ)]),
             p_fbcca=np.concatenate([preds[s][2] for s in range(N_SUBJ)]))


if __name__ == "__main__":
    main()