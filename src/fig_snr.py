"""Figure: robustness to additive white noise (1 s window, 3-seed average).

(a) accuracy vs SNR for all methods;
(b) effect of noise augmentation (aug - base) with 95% CI over subjects;
(c) effect of the attention module (SSVEPformer - CNN) with 95% CI.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import figstyle as fs
from figstyle import C, LABEL, RES, SEEDS, SNR_KEYS, seed_mean

XT = ["无噪", "10", "5", "0", "−5", "−10"]
X = np.arange(len(SNR_KEYS))


def ci(d):
    """Mean and half-width of the 95% CI of a (35,) vector."""
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), h


def curve(ax, r, color, label, solid, dx=0.0):
    m = np.array([r[k].mean() for k in SNR_KEYS])
    ax.plot(X + dx, m, color=color, ls="-" if solid else "--", marker="o",
            mfc=color if solid else "white", mec=color, mew=0.9, label=label)


def diff_bars(ax, pairs, title):
    w = 0.36
    for j, (lab, col, a, b, hatch) in enumerate(pairs):
        mh = np.array([ci(b[k] - a[k]) for k in SNR_KEYS])
        off = (j - (len(pairs) - 1) / 2) * w
        ax.bar(X + off, mh[:, 0], w * 0.92, yerr=mh[:, 1], color=col,
               alpha=0.9 if hatch is None else 0.35, edgecolor=col, lw=0.6,
               hatch=hatch, error_kw=dict(lw=0.6, capsize=1.5,
                                          ecolor=C["ink"]), label=lab)
    ax.axhline(0, color=C["ink"], lw=0.6)
    ax.set_xticks(X, XT)
    ax.set_xlabel("SNR (dB)")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def main():
    fs.setup()
    r = {(t, a): seed_mean(SEEDS[t][a]) for t in ("base", "aug") for a in (0, 1)}
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.55),
                            gridspec_kw=dict(width_ratios=[1.25, 1, 1]))

    ax = axs[0]
    if os.path.exists(os.path.join(RES, "cca_robust.json")):
        cc = fs.load_cca_robust()
        for m in ("cca", "fbcca"):
            ax.plot(X, [cc[m][k].mean() for k in SNR_KEYS], color=C[m],
                    marker="s", ms=3, label=LABEL[m])
    # small horizontal offsets keep the nearly coincident model curves legible
    curve(ax, r[("base", 0)], C["cnn"], LABEL["cnn"] + "·常规训练", False, -0.06)
    curve(ax, r[("base", 1)], C["former"], LABEL["former"] + "·常规训练", False, 0.06)
    curve(ax, r[("aug", 0)], C["cnn"], LABEL["cnn"] + "·噪声增强", True, -0.06)
    curve(ax, r[("aug", 1)], C["former"], LABEL["former"] + "·噪声增强", True, 0.06)
    ax.axhline(1 / 40, color=C["cca"], lw=0.6, ls=":")
    ax.text(X[0] - 0.15, 1 / 40 + 0.012, "随机水平 (1/40)", ha="left",
            fontsize=6, color=C["cca"])
    ax.set_xticks(X, XT)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("分类准确率")
    ax.set_ylim(0, 0.85)
    ax.set_title("(a) 准确率随噪声强度的变化")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=6.5,
               handlelength=2.4, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))

    diff_bars(axs[1], [(LABEL["cnn"], C["cnn"], r[("base", 0)], r[("aug", 0)], None),
                       (LABEL["former"], C["former"], r[("base", 1)],
                        r[("aug", 1)], None)],
              "(b) 噪声增强的效果（增强−常规）")
    axs[1].set_ylabel("准确率差值")
    axs[1].legend(loc="upper left", fontsize=6)

    diff_bars(axs[2], [("常规训练", C["former"], r[("base", 0)], r[("base", 1)], "////"),
                       ("噪声增强", C["former"], r[("aug", 0)], r[("aug", 1)], None)],
              "(c) 注意力的效果（SSVEPformer−CNN）")
    axs[2].set_ylabel("准确率差值")
    axs[2].legend(loc="lower left", fontsize=6)

    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.86))
    fs.save(fig, "fig_snr")


if __name__ == "__main__":
    main()