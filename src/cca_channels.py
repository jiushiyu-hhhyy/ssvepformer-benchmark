"""CCA / FBCCA on the same channel subsets as the channel-pruning sweep.

Uses exactly the pipeline of cca_robust.py (1 s window, perturbation applied
to the analysis window, filter bank applied to the perturbed window), so the
numbers line up with the deep-model channel sweep (ch_* runs) and with the
robustness table. Only the clean, 0 dB and -5 dB conditions are evaluated.
"""
import json
import os

import numpy as np

from common import CH_NAMES, FS, N_BLK, N_CLS, N_SUBJ, ROOT, START, load_data
from cca_baselines import reference_q
from cca_robust import WIN, scores
from train import conditions

SUBSETS = {"Oz": ["Oz"],
           "O1OzO2": ["O1", "Oz", "O2"],
           "PO3POzPO4O1OzO2": ["PO3", "POz", "PO4", "O1", "Oz", "O2"],
           "all9": list(CH_NAMES)}
CONDS = ["clean", "snr0", "snr-5"]


def main():
    data = load_data()
    n_samp = int(WIN * FS)
    q_ref = reference_q(n_samp)
    y = np.repeat(np.arange(N_CLS), N_BLK)
    res = {m: {sub: {c: {} for c in CONDS} for sub in SUBSETS}
           for m in ("cca", "fbcca")}
    for sub, names in SUBSETS.items():
        idx = [list(CH_NAMES).index(n) for n in names]
        conds = conditions(len(idx))
        for s in range(N_SUBJ):
            x = np.asarray(data[s])[:, :, idx].reshape(-1, len(idx),
                                                      data.shape[4])
            x = x[..., START:START + n_samp]
            for c in CONDS:
                rng = np.random.default_rng(1000 + s)   # same as train.py
                a, b = scores(conds[c](x, rng), q_ref)
                res["cca"][sub][c][s] = float((a.argmax(1) == y).mean())
                res["fbcca"][sub][c][s] = float((b.argmax(1) == y).mean())
        for m in ("cca", "fbcca"):
            print(sub, m, {c: round(np.mean(list(v.values())), 4)
                           for c, v in res[m][sub].items()}, flush=True)
    json.dump(res, open(os.path.join(ROOT, "results", "cca_channels.json"), "w"))


if __name__ == "__main__":
    main()