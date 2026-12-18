"""Figure: per-subject comparison and confusion matrix (clean, 1 s window).

(a) per-subject accuracy, SSVEPformer (standard training, 3-seed mean) vs
    FBCCA (cca_results.npz, whole-epoch filtering = the stronger baseline);
(b) row-normalised confusion matrix of SSVEPformer (standard training,
    seed 0) pooled over the 35 test subjects, classes sorted by frequency.
Also prints how many errors fall on the +-0.2 Hz neighbours.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

import figstyle as fs
from common import FREQS, N_BLK, N_CLS, N_SUBJ, confusion
from figstyle import C, LABEL, RES, SEEDS, seed_mean


def main():
    fs.setup()
    fb = np.load(os.path.join(RES, "cca_results.npz"))
    wi = int(np.argmin(np.abs(fb["windows"] - 1.0)))
    acc_fb = fb["acc"][1, wi]                                # (35,)
    acc_m = seed_mean(SEEDS["base"][1])["clean"]

    d = json.load(open(os.path.join(RES, SEEDS["base"][1][0] + ".json")))
    y = np.repeat(np.arange(N_CLS), N_BLK)
    cm = sum(confusion(y, np.array(d["preds"][str(s)])) for s in range(N_SUBJ))
    order = np.argsort(FREQS)
    cm = cm[np.ix_(order, order)]
    cmn = cm / cm.sum(1, keepdims=True)
    err = cm.sum() - np.trace(cm)
    nb = sum(cm[i, j] for i in range(N_CLS) for j in (i - 1, i + 1)
             if 0 <= j < N_CLS)
    print(f"errors={err}, on +-0.2 Hz neighbours={nb} ({nb / err:.1%})")
    print(f"better than FBCCA: {(acc_m > acc_fb).sum()}/35")

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.35),
                            gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    exp = np.arange(N_SUBJ) < 8                              # S01-S08
    ax.plot([0, 1], [0, 1], color=C["cca"], lw=0.7, ls="--")
    ax.scatter(acc_fb[~exp], acc_m[~exp], s=14, color=C["former"],
               alpha=0.85, lw=0, label="新手被试 (S09–S35)")
    ax.scatter(acc_fb[exp], acc_m[exp], s=16, facecolor="white",
               edgecolor=C["former"], lw=0.9, label="有经验被试 (S01–S08)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel(LABEL["fbcca"] + " 准确率")
    ax.set_ylabel(LABEL["former"] + " 准确率")
    ax.set_title("(a) 逐被试准确率对比")
    ax.legend(loc="lower right", fontsize=6)
    ax.text(0.04, 0.94, f"{(acc_m > acc_fb).sum()}/35 名被试位于对角线上方",
            fontsize=6, color=C["ink"], va="top")

    ax = axs[1]
    cmap = LinearSegmentedColormap.from_list("w2r", ["#FFFFFF", C["former"]])
    # square-root colour scale so the sparse off-diagonal errors stay visible
    im = ax.imshow(cmn, cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=1),
                   interpolation="nearest")
    ticks = np.arange(0, N_CLS, 5)
    fl = FREQS[order]
    ax.set_xticks(ticks, [f"{fl[i]:.0f}" for i in ticks])
    ax.set_yticks(ticks, [f"{fl[i]:.0f}" for i in ticks])
    ax.set_xlabel("预测频率 (Hz)")
    ax.set_ylabel("真实频率 (Hz)")
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    ax.set_title("(b) SSVEPformer 混淆矩阵（按行归一化）")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6)
    cb.set_ticks([0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.set_label("比例（平方根刻度）", fontsize=6.5)
    cb.outline.set_linewidth(0.5)
    fig.tight_layout(w_pad=0.6)
    fs.save(fig, "fig_confusion")


if __name__ == "__main__":
    main()