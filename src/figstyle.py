"""Shared figure style and result loaders for all paper figures.

One palette is used throughout the paper so that a method keeps the same
colour in every figure:
  CCA (grey), FBCCA (blue), CNN-only (teal), SSVEPformer (vermilion).
Noise-augmented training is drawn with solid lines / filled markers and
standard training with dashed lines / hollow markers.
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from common import N_SUBJ, ROOT

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)

C = {
    "cca": "#8C96A3",
    "fbcca": "#3B6EA8",
    "cnn": "#2A9D8F",
    "former": "#D1495B",
    "light": "#E9ECEF",
    "ink": "#22262B",
}
LABEL = {"cca": "CCA", "fbcca": "FBCCA", "cnn": "CNN (无注意力)",
         "former": "SSVEPformer"}
SNRS = [None, 10, 5, 0, -5, -10]          # None = clean
SNR_KEYS = ["clean", "snr10", "snr5", "snr0", "snr-5", "snr-10"]
SEEDS = {"aug": {0: ["aug30_attn0", "aug30_attn0_s1", "aug30_attn0_s2"],
                 1: ["aug30_attn1", "aug30_attn1_s1", "aug30_attn1_s2"]},
         "base": {0: ["full30_noattn", "full30_attn0_s1", "full30_attn0_s2"],
                  1: ["full30_attn", "full30_attn1_s1", "full30_attn1_s2"]}}


def setup():
    mpl.rcParams.update({
        "font.family": ["Times New Roman", "Songti SC"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9DDE2",
        "grid.linewidth": 0.4,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    })


def load(tag):
    """Result json -> {condition: (35,) per-subject accuracy}."""
    d = json.load(open(os.path.join(RES, f"{tag}.json")))
    return {c: np.array([v[str(s)] for s in range(N_SUBJ)])
            for c, v in d["acc"].items()}


def meta(tag):
    d = json.load(open(os.path.join(RES, f"{tag}.json")))
    return d["n_params"], d["latency_ms"]


def seed_mean(tags):
    """Average per-subject accuracy over seeds -> {condition: (35,)}."""
    rs = [load(t) for t in tags if os.path.exists(os.path.join(RES, f"{t}.json"))]
    return {c: np.mean([r[c] for r in rs], axis=0) for c in rs[0]}


def load_cca_robust():
    d = json.load(open(os.path.join(RES, "cca_robust.json")))
    return {m: {c: np.array([v[str(s)] for s in range(N_SUBJ)])
                for c, v in d[m].items()} for m in d}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("saved", name)
