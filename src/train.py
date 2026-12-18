"""Cross-subject training / evaluation of SSVEPformer variants.

Protocol: subject-wise K-fold (default 5 folds, 7 unseen test subjects each).
Training samples are random crops of the 5 s stimulation period; test windows
always start at the same point (stimulus onset + 140 ms latency).
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (FS, N_SUBJ, N_CLS, N_BLK, ROOT, START, CH_NAMES,
                    load_data)
from models import SSVEPformer, n_params, F_LO, F_HI
import perturb as P

STIM_END = int(5.5 * FS)       # epoch = 0.5 s pre-stimulus + 5 s stimulation


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", required=True)
    a.add_argument("--win", type=float, default=1.0)
    a.add_argument("--chans", default="all")
    a.add_argument("--attn", type=int, default=1)
    a.add_argument("--d", type=int, default=64)
    a.add_argument("--depth", type=int, default=2)
    a.add_argument("--k", type=int, default=31)
    a.add_argument("--p", type=float, default=0.25)
    a.add_argument("--r", type=int, default=4)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--bs", type=int, default=128)
    a.add_argument("--folds", default="0,1,2,3,4")
    a.add_argument("--aug_noise", type=int, default=0)
    a.add_argument("--seed", type=int, default=0)
    return a.parse_args()


def dft_mats(t_len, dev):
    """Zero-padded DFT (0.25 Hz bins) as two matrices, equal to rfft(n=1000)."""
    f = np.arange(F_LO, F_HI, 0.25)
    t = np.arange(t_len) / FS
    ang = 2 * np.pi * f[None, :] * t[:, None]
    c = torch.tensor(np.cos(ang), dtype=torch.float32, device=dev)
    s = torch.tensor(-np.sin(ang), dtype=torch.float32, device=dev)
    w = torch.tensor(2 * np.pi * f / FS, dtype=torch.float32, device=dev)
    return c, s, w


def featurize(x, mats, st):
    """x: (B, C, T) -> (B, 2C, F) normalised real/imag spectrum.

    `st` (B,) is the epoch sample index at which each window starts. The
    spectrum is rotated so its phase is referenced to the epoch origin
    instead of the window start. SSVEP phase is locked to the stimulus, so
    this keeps training crops (random start) consistent with test windows.
    """
    re, im = x @ mats[0], x @ mats[1]
    th = (mats[2][None, :] * st[:, None])[:, None, :]       # (B, 1, F)
    co, si = torch.cos(th), torch.sin(th)
    z = torch.cat([re * co + im * si, im * co - re * si], dim=1)
    return z / (z.std(dim=(1, 2), keepdim=True) + 1e-8)


def train_fold(args, X, y, dev, mats, n_ch, n_freq):
    """X: (N, C, 1500) tensor on dev; y: (N,) tensor."""
    model = SSVEPformer(n_ch, n_freq, N_CLS, args.d, args.depth, 4, args.k,
                        args.p, bool(args.attn), args.r).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * (len(X) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    t_len = int(args.win * FS)
    ar = torch.arange(t_len, device=dev)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X), device=dev)
        tot = 0.0
        for i in range(len(X) // args.bs):
            ib = perm[i * args.bs:(i + 1) * args.bs]
            st = torch.randint(START, STIM_END - t_len + 1, (len(ib),), device=dev)
            gi = (st[:, None, None] + ar[None, None, :]).expand(-1, n_ch, -1)
            xb = torch.gather(X[ib], 2, gi)
            if args.aug_noise:
                snr = torch.empty(len(ib), 1, 1, device=dev).uniform_(-10, 5)
                keep = (torch.rand(len(ib), 1, 1, device=dev) < 0.5).float()
                sig = (xb.var(-1).mean(-1)[:, None, None] / 10 ** (snr / 10)).sqrt()
                xb = xb + keep * sig * torch.randn_like(xb)
            loss = F.cross_entropy(model(featurize(xb, mats, st.float())), y[ib],
                                   label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if (ep + 1) % 5 == 0:
            print(f"    ep {ep + 1:3d} loss {tot / (len(X) // args.bs):.3f}", flush=True)
    return model


@torch.no_grad()
def predict(model, x, mats, dev):
    model.eval()
    out = []
    for i in range(0, len(x), 256):
        xb = torch.tensor(x[i:i + 256], dtype=torch.float32, device=dev)
        st = torch.full((len(xb),), float(START), device=dev)
        out.append(model(featurize(xb, mats, st)).argmax(1).cpu())
    return torch.cat(out).numpy()


def conditions(n_ch):
    c = {"clean": lambda x, r: x}
    for s in (10, 5, 0, -5, -10):
        c[f"snr{s}"] = lambda x, r, s=s: P.add_white_noise(x, s, r)
    for q in (0.5, 1, 2, 4):
        c[f"drift{q}"] = lambda x, r, q=q: P.add_baseline_drift(x, q, r)
    for m in (1, 2, 3):
        if m < n_ch:
            c[f"drop{m}"] = lambda x, r, m=m: P.add_channel_dropout(x, m, r)
    return c


def main():
    args = get_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ch = list(range(len(CH_NAMES))) if args.chans == "all" else \
        [CH_NAMES.index(c) for c in args.chans.split(",")]
    n_ch, t_len = len(ch), int(args.win * FS)
    data = np.asarray(load_data())[:, :, :, ch]          # (35,40,6,C,1500)
    labels = np.tile(np.repeat(np.arange(N_CLS), N_BLK), (N_SUBJ, 1))
    mats = dft_mats(t_len, dev)
    n_freq = mats[0].shape[1]
    folds = np.array_split(np.random.RandomState(0).permutation(N_SUBJ), 5)
    conds = conditions(n_ch)
    res = {k: {} for k in conds}                          # cond -> subj -> acc
    extra = {"args": vars(args), "preds": {}}
    for f in [int(v) for v in args.folds.split(",")]:
        te = folds[f]; tr = np.setdiff1d(np.arange(N_SUBJ), te)
        flat = lambda s: data[s].reshape(-1, n_ch, data.shape[-1])
        Xtr = torch.tensor(flat(tr), device=dev)
        ytr = torch.tensor(labels[tr].reshape(-1), device=dev)
        print(f"[{args.tag}] fold {f} test subjects {sorted(te + 1)}", flush=True)
        t0 = time.time()
        model = train_fold(args, Xtr, ytr, dev, mats, n_ch, n_freq)
        print(f"  trained in {time.time() - t0:.0f}s", flush=True)
        for s in te:
            x = data[s].reshape(-1, n_ch, data.shape[-1])[..., START:START + t_len]
            y = labels[s]
            for name, fn in conds.items():
                rng = np.random.default_rng(1000 + s)
                p = predict(model, fn(x, rng).astype(np.float32), mats, dev)
                res[name][int(s)] = float((p == y).mean())
                if name == "clean":
                    extra["preds"][int(s)] = p.tolist()
        print("  clean acc: %.3f" % np.mean([res["clean"][int(s)] for s in te]),
              flush=True)
    # CPU latency for one trial
    cpu_m = model.to("cpu").eval()
    xb = torch.randn(1, 2 * n_ch, n_freq)
    with torch.no_grad():
        for _ in range(10): cpu_m(xb)
        t0 = time.time()
        for _ in range(200): cpu_m(xb)
    extra["latency_ms"] = (time.time() - t0) / 200 * 1000
    extra["n_params"] = n_params(model)
    out = os.path.join(ROOT, "results", f"{args.tag}.json")
    json.dump({"acc": res, **extra}, open(out, "w"))
    print(f"saved {out}  params={extra['n_params']}  latency={extra['latency_ms']:.2f}ms")


if __name__ == "__main__":
    main()
