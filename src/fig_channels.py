"""Figure: channel pruning (1 s window, noise-augmented models, seed 0).

One panel per test condition (clean, 0 dB, -5 dB): accuracy vs number of
channels. CCA / FBCCA come from cca_channels.json (same window-level pipeline
as the robustness table); the CNN numbers from the ch_* runs and aug30_attn0;
the 9-channel SSVEPformer (aug30_attn1) is shown as a single star.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs
from figstyle import C, LABEL, RES

SUBS = ["Oz", "O1OzO2", "PO3POzPO4O1OzO2", "all9"]
TAGS = ["ch_Oz", "ch_O1OzO2", "ch_PO3POzPO4O1OzO2", "aug30_attn0"]
NCH = np.array([1, 3, 6, 9])
XT = ["1\nOz", "3\nO1/z/2", "6\n+PO3/z/4", "9\n全部"]
PANELS = [("clean", "(a) 无噪"), ("snr0", "(b) SNR = 0 dB"),
          ("snr-5", "(c) SNR = −5 dB")]


def model_curve(cond):
    return np.array([fs.load(t)[cond].mean() for t in TAGS])


def cca_curve(cc, m, cond):
    return np.array([np.mean(list(cc[m][s][cond].values())) for s in SUBS])


def main():
    fs.setup()
    cc = json.load(open(os.path.join(RES, "cca_channels.json")))
    former9 = fs.load("aug30_attn1")
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15), sharey=True)
    for ax, (cond, title) in zip(axs, PANELS):
        for m in ("cca", "fbcca"):
            ax.plot(NCH, cca_curve(cc, m, cond), color=C[m], marker="s",
                    ms=3, label=LABEL[m])
        y = model_curve(cond)
        ax.plot(NCH, y, color=C["cnn"], marker="o", label=LABEL["cnn"])
        for i, (xi, yi) in enumerate(zip(NCH, y)):
            # the first label goes below-right so it clears the y axis
            ax.annotate(f"{yi:.2f}", (xi, yi),
                        xytext=(4, -8) if i == 0 else (-3, 4),
                        textcoords="offset points",
                        ha="left" if i == 0 else "right",
                        fontsize=5.5, color=C["cnn"])
        ax.plot([9], [former9[cond].mean()], color=C["former"], marker="*",
                ms=7, ls="none", label=LABEL["former"] + " (9 通道)")
        ax.set_title(title)
        ax.set_xticks(NCH, XT, fontsize=5.5)
        ax.set_xlim(0.3, 9.7)
        ax.set_xlabel("通道数")
        ax.set_ylim(0, 0.8)
    axs[0].set_ylabel("分类准确率")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=6.5,
               handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.88))
    fs.save(fig, "fig_channels")


if __name__ == "__main__":
    main()