"""Fit radial displacements from paired perturbations and matched predictions."""

import torch
import numpy as np
from torch.nn import functional as F
from .scr import Refine, A, descriptors, crops, surface, features


def xmatch(m, g):
    n = int(m.max()) + 1
    I = np.bincount(
        (g.ravel().astype("i4") * n + m.ravel()).astype("i4"),
        minlength=n * (int(g.max()) + 1),
    ).reshape(-1, n)
    u = I.sum(1)[:, None] + I.sum(0)[None, :] - I
    z = I / u.clip(min=1)
    z[0] = 0
    z[:, 0] = 0
    return z, I.sum(0), I.sum(1)


def ref(m, g):
    z, a, b = xmatch(m, g)
    id = np.flatnonzero(a[1:]) + 1
    return id, z[:, id].argmax(0), z[:, id].max(0), a, b, z


def batch(x, n=256):
    return torch.arange(len(x), device="cuda").split(n)


def samples(d, truth):
    masks = d["gt"] if truth else d["mask"]
    desc = descriptors(masks, 1800)
    info = []
    if not truth:
        for m, gt in zip(masks, d["gt"]):
            ids, t, v, a, b, z = ref(m, gt)
            ok = a[ids] <= 1800
            info.append(np.stack([t, v * (z.argmax(1)[t] == ids)], 1)[ok])
        info = np.concatenate(info)
        keep = info[:, 1] > 0.5
        desc = desc[keep]
        info = info[keep]
    if not len(desc):
        raise ValueError("No eligible nuclei for SCR fitting")
    rows = torch.tensor(desc, device="cuda")
    m = torch.tensor(masks.astype("i4"), device="cuda")
    gt = torch.tensor(d["gt"], device="cuda")
    rgb = torch.tensor(d["rgb"], device="cuda")
    out = []
    for ix in batch(desc, 512):
        im, mask, idx, vis = crops(rgb, m, rows[ix])
        c = rows[ix, 4:6]
        r, s = surface(mask == 1, c)
        ok = (s > 0) & (r > 1.5) & (r < 21)
        if truth:
            out.append((im, c, r, ok))
        else:
            tar = torch.as_tensor(info, device="cuda", dtype=torch.float32)[ix]
            rgt, conf = surface((gt[idx] == tar[:, 0, None, None]) & vis, c)
            y = (rgt - r).clamp(-3, 3)
            valid = ok & (conf > 0) & (rgt < 21.5) & (rgt > 1.0)
            out.append((features(im, c, r), y, valid, tar[:, 1]))
    return [torch.cat(t) for t in zip(*out)]


def synth(t):
    """Perturb each boundary in opposite directions with the same angular noise."""
    img, center, r, ok = t
    theta = torch.arange(A, device="cuda") * (2 * torch.pi / A)
    basis = torch.stack(
        [torch.ones_like(theta)]
        + [v for k in [1, 2, 3, 4] for v in [(k * theta).cos(), (k * theta).sin()]]
    )
    amp = torch.tensor(
        [0.77, 0.62, 0.62, 0.38, 0.38, 0.28, 0.28, 0.2, 0.2], device="cuda"
    )
    pairs = []
    for j in range(3):
        offset = (torch.randn(len(r), 9, device="cuda") * amp) @ basis
        gain = (r.mean(1, keepdim=True) / 9).sqrt().clamp(0.75, 1.3)
        d = (offset * gain + 0.22 * torch.randn_like(r)).clamp(-2.95, 2.95)
        sets = []
        for sign in [1, -1]:
            t = (r + sign * d).clamp(1, 22)
            x = torch.cat([features(img[i], center[i], t[i]) for i in batch(r, 512)])
            sets.append((x, r - t, ok))
        pairs.append(tuple(torch.stack(z, 1) for z in zip(*sets)))
    return [torch.cat(z) for z in zip(*pairs)]


def fit(inputs, seed, epochs):
    torch.manual_seed(seed)
    (xx, yy, valid), (x, y, ok, iou) = inputs
    if not torch.all(iou > 0.5):
        raise ValueError("Invalid SCR training pair")
    net = Refine().cuda()
    net.mu.copy_(xx.mean((0, 1, 2)))
    net.sd.copy_(xx.std((0, 1, 2)).clamp_min(0.01))
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.006, weight_decay=0.002, fused=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0001)

    def H(z):
        return F.smooth_l1_loss(z, torch.zeros_like(z), beta=0.45, reduction="none")

    for ep in range(epochs):
        for i in torch.randperm(len(xx), device="cuda").split(768):
            j = torch.randint(len(x), (len(i),), device="cuda")
            z = net(torch.cat([xx[i, 0], xx[i, 1], x[j]]))
            one, two, real = z.chunk(3)
            a = one - yy[i, 0]
            b = two - yy[i, 1]
            sim = ((H(a) + H(b) + 0.30 * H(a - b)) * valid[i, 0]).mean() * 0.5
            err = (H(real - y[j]) * ok[j]).mean(1)
            loss = sim + err.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        sched.step()
    return net.cpu().state_dict()


def train_scr(data, records, seed, epochs):
    ids = records["ids"]
    d = dict(
        mask=records["pred"],
        rgb=np.stack([data.read_image(i) for i in ids]),
        gt=np.stack([data.read_target(i)[0] for i in ids]).astype("int32"),
    )
    torch.manual_seed(seed)
    return fit((synth(samples(d, True)), samples(d, False)), seed, epochs)
