"""Figure: accuracy and ITR vs data length (clean test data).

CCA / FBCCA: cca_results.npz (whole-epoch filtering, 8 window lengths).
Deep models: noise-augmented training, seed 0; 1.0 s = aug30_attn{0,1},
other lengths = win{L}_attn{0,1}. Missing runs are skipped.
ITR uses t = window + 0.5 s gaze shift and is averaged over subjects.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs
from common import itr_bits_per_min
from figstyle import C, LABEL, RES

GAZE = 0.5
MODEL_WINS = [0.5, 1.0, 1.5, 2.0]


def tag(win, attn):
    return f"aug30_attn{attn}" if win == 1.0 else f"win{win}_attn{attn}"


def itr(acc_subj, win):
    return np.mean([itr_bits_per_min(a, 40, win + GAZE) for a in acc_subj])


def model_series(attn):
    ws, acc, it = [], [], []
    for w in MODEL_WINS:
        if not os.path.exists(os.path.join(RES, tag(w, attn) + ".json")):
            continue
        a = fs.load(tag(w, attn))["clean"]
        ws.append(w); acc.append(a.mean()); it.append(itr(a, w))
    return np.array(ws), np.array(acc), np.array(it)


def main():
    fs.setup()
    d = np.load(os.path.join(RES, "cca_results.npz"))
    wins = d["windows"]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.0))
    for i, m in enumerate(("cca", "fbcca")):
        acc = d["acc"][i]                                   # (8, 35)
        axs[0].plot(wins, acc.mean(1), color=C[m], marker="s", ms=3,
                    label=LABEL[m])
        axs[1].plot(wins, [itr(acc[j], w) for j, w in enumerate(wins)],
                    color=C[m], marker="s", ms=3)
    for attn, key in ((0, "cnn"), (1, "former")):
        ws, acc, it = model_series(attn)
        axs[0].plot(ws, acc, color=C[key], marker="o", label=LABEL[key])
        axs[1].plot(ws, it, color=C[key], marker="o")

    axs[0].set_ylabel("分类准确率")
    axs[0].set_ylim(0, 1)
    axs[0].set_title("(a) 准确率")
    axs[1].set_ylabel("ITR (bits/min)")
    axs[1].set_ylim(bottom=0)
    axs[1].set_title("(b) 信息传输率")
    for ax in axs:
        ax.set_xlabel("数据长度 (s)")
        ax.set_xticks([0.2, 0.6, 1.0, 1.5, 2.0])
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=6,
               handlelength=1.8, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.9))
    fs.save(fig, "fig_window")


if __name__ == "__main__":
    main()