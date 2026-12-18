"""Print the summary tables used in the paper (all numbers are seed-averaged).

For every model variant the per-subject accuracy is first averaged over the
three training seeds; statistics are then computed across the 35 subjects
(paired t-test, subject as the unit of analysis).

Usage:  python summarize.py
"""
import os

import numpy as np
from scipy import stats

from common import itr_bits_per_min
from figstyle import RES, SEEDS, seed_mean, load

GAZE = 0.5            # gaze-shift time of the Benchmark paradigm (s)
WIN = 1.0             # data length used for the robustness experiments (s)
CONDS = ["clean", "snr10", "snr5", "snr0", "snr-5", "snr-10",
         "drift0.5", "drift1", "drift2", "drift4", "drop1", "drop2", "drop3"]


def ms(a):
    return f"{a.mean():.4f}±{a.std(ddof=1):.4f}"


def paired(a, b):
    """Return mean difference b-a, t, p and #subjects with b>a."""
    t, p = stats.ttest_rel(b, a)
    return (b - a).mean(), t, p, int((b > a).sum())


def main():
    r = {(tr, at): seed_mean(SEEDS[tr][at]) for tr in ("base", "aug")
         for at in (0, 1)}
    name = {0: "CNN", 1: "SSVEPformer"}

    print("== Accuracy (mean±sd over 35 subjects, 3-seed average) ==")
    print(f"{'cond':9s}" + "".join(f"{name[a]+'/'+t:>24s}"
                                   for t in ("base", "aug") for a in (0, 1)))
    for c in CONDS:
        print(f"{c:9s}" + "".join(f"{ms(r[(t, a)][c]):>24s}"
                                  for t in ("base", "aug") for a in (0, 1)))

    print("\n== Effect of noise augmentation (aug - base), paired over subjects ==")
    for a in (0, 1):
        print(f"-- {name[a]}")
        for c in CONDS:
            d, t, p, k = paired(r[("base", a)][c], r[("aug", a)][c])
            print(f"{c:9s} diff={d:+.4f} t={t:+6.2f} p={p:.2e} better={k}/35")

    print("\n== Effect of attention (attn - CNN), paired over subjects ==")
    for tr in ("base", "aug"):
        print(f"-- {tr}")
        for c in CONDS:
            d, t, p, k = paired(r[(tr, 0)][c], r[(tr, 1)][c])
            print(f"{c:9s} diff={d:+.4f} t={t:+6.2f} p={p:.2e} better={k}/35")

    path = os.path.join(RES, "cca_robust.json")
    if os.path.exists(path):
        from figstyle import load_cca_robust
        cc = load_cca_robust()
        print("\n== CCA / FBCCA under the same perturbations (1 s) ==")
        for c in CONDS:
            if c in cc["cca"]:
                print(f"{c:9s} CCA {ms(cc['cca'][c])}  FBCCA {ms(cc['fbcca'][c])}")
        for tr in ("base", "aug"):
            for a in (0, 1):
                d, t, p, k = paired(cc["fbcca"]["clean"], r[(tr, a)]["clean"])
                print(f"clean {name[a]}/{tr} - FBCCA: diff={d:+.4f} t={t:+.2f}"
                      f" p={p:.2e} better={k}/35")
    else:
        print("\n(cca_robust.json not ready yet)")

    print(f"\n== ITR at {WIN:.1f} s (+{GAZE} s gaze shift), mean±sd over subjects ==")
    cca = np.load(os.path.join(RES, "cca_results.npz"))
    wi = list(np.round(cca["windows"], 2)).index(WIN)
    rows = {"CCA": cca["acc"][0, wi], "FBCCA": cca["acc"][1, wi]}
    for tr in ("base", "aug"):
        for a in (0, 1):
            rows[f"{name[a]}/{tr}"] = r[(tr, a)]["clean"]
    for k, acc in rows.items():
        itr = np.array([itr_bits_per_min(x, 40, WIN + GAZE) for x in acc])
        print(f"{k:18s} acc={ms(acc)}  ITR={itr.mean():6.2f}±{itr.std(ddof=1):5.2f}")

    print("\n== Channel / window sweeps (seed 0, aug, clean & 0 dB) ==")
    for tag in ("ch_Oz", "ch_O1OzO2", "ch_PO3POzPO4O1OzO2", "aug30_attn0",
                "win0.5_attn0", "win0.5_attn1", "aug30_attn1",
                "win1.5_attn0", "win1.5_attn1", "win2.0_attn0", "win2.0_attn1"):
        if os.path.exists(os.path.join(RES, f"{tag}.json")):
            x = load(tag)
            print(f"{tag:20s} clean={x['clean'].mean():.4f} "
                  f"snr0={x['snr0'].mean():.4f} snr-5={x['snr-5'].mean():.4f}")


if __name__ == "__main__":
    main()