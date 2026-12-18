"""Robustness of the training-free baselines (CCA / FBCCA) at a 1 s window.

The perturbations, their random seeds and the analysis window are identical
to those used for the deep models in train.py, so the numbers are directly
comparable. Because the perturbation acts on the analysis window, the filter
bank is applied to the (perturbed) window itself; the clean condition is
recomputed with the same pipeline for consistency.
"""
import os
import json
import numpy as np

from common import FS, N_SUBJ, N_CLS, N_BLK, ROOT, START, load_data
from cca_baselines import (reference_q, cca_scores, filter_bank,
                           N_BANDS, FB_A, FB_B)
from train import conditions

WIN = 1.0


def scores(x, q_ref):
    """CCA and FBCCA score matrices for windows x: (N, C, T)."""
    s_cca = cca_scores(x, q_ref)
    fb = filter_bank(x)
    w = np.arange(1, N_BANDS + 1) ** -FB_A + FB_B
    s_fb = sum(w[k] * cca_scores(fb[k], q_ref) ** 2 for k in range(N_BANDS))
    return s_cca, s_fb


def scores_dropout(x, q_ref):
    """Same as `scores`, but each trial uses only its non-zeroed channels.

    A zeroed electrode would make the QR basis of X rank-deficient, so the
    failed channels are removed trial by trial instead.
    """
    s1 = np.zeros((len(x), N_CLS)); s2 = np.zeros_like(s1)
    for i, xi in enumerate(x):
        keep = np.abs(xi).sum(-1) > 0
        a, b = scores(xi[None, keep], q_ref)
        s1[i], s2[i] = a[0], b[0]
    return s1, s2


def main():
    data = load_data()
    n_samp = int(WIN * FS)
    q_ref = reference_q(n_samp)
    conds = conditions(data.shape[3])
    y = np.repeat(np.arange(N_CLS), N_BLK)
    res = {"cca": {k: {} for k in conds}, "fbcca": {k: {} for k in conds}}
    for s in range(N_SUBJ):
        x = np.asarray(data[s]).reshape(-1, data.shape[3], data.shape[4])
        x = x[..., START:START + n_samp]
        for name, fn in conds.items():
            rng = np.random.default_rng(1000 + s)       # same as train.py
            xp = fn(x, rng)
            f = scores_dropout if name.startswith("drop") else scores
            a, b = f(xp, q_ref)
            res["cca"][name][s] = float((a.argmax(1) == y).mean())
            res["fbcca"][name][s] = float((b.argmax(1) == y).mean())
        print(f"S{s + 1:02d} clean CCA {res['cca']['clean'][s]:.3f} "
              f"FBCCA {res['fbcca']['clean'][s]:.3f}", flush=True)
    for m in ("cca", "fbcca"):
        print(m, {k: round(np.mean(list(v.values())), 4)
                  for k, v in res[m].items()})
    json.dump(res, open(os.path.join(ROOT, "results", "cca_robust.json"), "w"))


if __name__ == "__main__":
    main()