"""SSVEPformer-style model and frequency-domain feature extraction.

Reference: J. Chen, Y. Zhang, Y. Pan, P. Xu, C. Guan, "A Transformer-based
deep neural network model for SSVEP classification", Neural Networks, 164,
521-534, 2023 (doi:10.1016/j.neunet.2023.04.045). This is an independent
re-implementation: complex-spectrum input -> channel combination ->
CNN module along frequency -> Transformer encoder -> classifier.
"""
import numpy as np
import torch
import torch.nn as nn

from common import FS

N_FFT = 1000                     # zero-padded FFT length -> 0.25 Hz resolution
F_LO, F_HI = 8.0, 48.0           # keep fundamentals and up to ~3rd harmonic


def fft_features(x, n_fft=N_FFT, f_lo=F_LO, f_hi=F_HI):
    """Complex spectrum of each trial as real/imag channels.

    x: (N, C, T) -> (N, 2C, F) float32, scaled per trial to unit std.
    """
    spec = np.fft.rfft(x, n=n_fft, axis=-1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / FS)
    keep = (freqs >= f_lo) & (freqs < f_hi)
    spec = spec[..., keep]
    feat = np.concatenate([spec.real, spec.imag], axis=1)
    feat = feat / (feat.std(axis=(1, 2), keepdims=True) + 1e-8)
    return feat.astype(np.float32)


class ConvBlock(nn.Module):
    """Residual 1-D convolution along the frequency axis (CNN module)."""

    def __init__(self, d, k=31, p=0.25):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(d, d, k, padding=k // 2, groups=1),
            nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(p))

    def forward(self, x):
        return x + self.body(x)


class SSVEPformer(nn.Module):
    """in: (B, 2C, F) -> logits (B, n_cls).

    attn=False drops the Transformer encoder (CNN-only ablation).
    """

    def __init__(self, n_ch=9, n_freq=160, n_cls=40, d=64, depth=2,
                 heads=4, k=31, p=0.25, attn=True, r=4):
        super().__init__()
        self.embed = nn.Sequential(                 # channel combination
            nn.Conv1d(2 * n_ch, d, 1), nn.BatchNorm1d(d), nn.GELU(),
            nn.Dropout(p))
        self.cnn = nn.Sequential(ConvBlock(d, k, p), ConvBlock(d, k, p))
        self.attn = attn
        if attn:
            self.pos = nn.Parameter(torch.zeros(1, n_freq, d))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d, heads, dim_feedforward=2 * d, dropout=p,
                activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, depth)
        # Frequency position carries the class identity, so it must not be
        # averaged away: reduce d per position, then flatten (F * r) -> logits.
        self.reduce = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, r), nn.GELU())
        self.head = nn.Sequential(
            nn.Dropout(p), nn.Linear(n_freq * r, n_cls))

    def forward(self, x):
        h = self.cnn(self.embed(x))                 # (B, d, F)
        h = h.transpose(1, 2)                       # (B, F, d)
        if self.attn:
            h = self.enc(h + self.pos)
        return self.head(self.reduce(h).flatten(1))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)