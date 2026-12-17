"""Radial sampling and scale-aware boundary updates."""

import math
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F


def describe(mask):
    y, x = np.nonzero(mask)
    v = mask[y, x]
    size = np.bincount(v)
    ids = np.flatnonzero(size)
    count = size[ids]
    ctr = np.column_stack([np.bincount(v, weights=p)[ids] / count for p in (y, x)])
    return ids, count, ctr


A = 24
S = 24


def grid(center, r):
    angle = torch.arange(A, device=r.device) * (2 * math.pi / A)
    unit = torch.stack((angle.cos(), angle.sin()), -1)
    return (
        center.flip(1)[:, None, None, :] + 0.5 + unit[None, :, None] * r[..., None]
    ) / (S - 0.5)


def sample(z, center, r):
    return F.grid_sample(z, grid(center, r), padding_mode="border", align_corners=True)


def surface(mask, center):
    prob = sample(
        mask.float()[:, None],
        center,
        torch.arange(0.25, S - 0.2, 0.5, device=mask.device)[None, None, :],
    )[:, 0]
    fit = (2 * prob - 1).cumsum(-1)
    score, idx = fit.max(-1)
    return 0.5 * (idx + 1).float(), score


def features(rgb, center, r):
    # Chromatic and luminance profiles, calibrated against this nucleus and local surroundings.
    dist = torch.arange(-4.5, 5.0, 1.0, device=r.device)
    z = sample(rgb, center, (r[..., None] + dist).clamp_min(0)).permute(0, 2, 3, 1)
    lum = z.mean(-1)
    purple = z[:, :, :, 2] - z[:, :, :, 0] * 0.5 - z[:, :, :, 1] * 0.5
    lo = lum[:, :, :3].mean(2)
    hi = lum[:, :, 7:].mean(2)
    ref = lo.mean(1, keepdim=True)
    contrast = (hi - lo).abs().mean(1, keepdim=True).clamp_min(0.075)
    scaled = (lum - ref[..., None]) / contrast[..., None]
    geom = torch.stack(
        [
            (r / 10),
            r - r.mean(1, keepdim=True),
            r - 0.5 * (r.roll(-1, 1) + r.roll(1, 1)),
            r - 0.5 * (r.roll(-2, 1) + r.roll(2, 1)),
            lo,
            hi,
        ],
        2,
    )
    return torch.cat(
        [
            scaled,
            lum.diff(dim=2),
            purple,
            geom,
            z[:, :, 2:5].mean(2),
            z[:, :, 5:8].mean(2),
        ],
        dim=2,
    )


class Refine(nn.Module):
    def __init__(self, d=41, h=16):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.enc = nn.Linear(d, h)
        self.read = nn.Linear(3 * h, 1)

    def forward(self, x):
        z = F.silu(self.enc((x - self.mu) / self.sd))
        local = 0.5 * (z.roll(1, 1) + z.roll(-1, 1))
        return 3 * torch.tanh(
            self.read(
                torch.cat([z, local, z.mean(1, keepdim=True).expand_as(z)], 2)
            ).squeeze(-1)
            / 3
        )


def crops(images, masks, rows):
    i, pid, cy, cx = rows[:, :4].long().unbind(1)
    yy = cy[:, None, None] + torch.arange(-S, S, device=i.device)[None, :, None]
    xx = cx[:, None, None] + torch.arange(-S, S, device=i.device)[None, None, :]
    valid = (yy >= 0) & (yy < 256) & (xx >= 0) & (xx < 256)
    idx = i[:, None, None], yy.clamp(0, 255), xx.clamp(0, 255)
    seg = masks[idx]
    mask = torch.where(
        ~valid, 3, torch.where(seg == pid[:, None, None], 1, torch.where(seg > 0, 2, 0))
    )
    rgb = images[idx].permute(0, 3, 1, 2).float() / 255
    return rgb, mask, idx, valid


def descriptors(masks, limit):
    rows = []
    for j, m in enumerate(masks):
        ids, a, c = describe(m)
        keep = a <= limit
        ctr = c[keep]
        base = np.rint(ctr)
        rows.append(
            np.column_stack(
                [np.full(len(ctr), j), ids[keep], base, ctr - base, a[keep]]
            )
        )
    return np.concatenate(rows).astype("f")


def shifts(mask, center, r, d):
    # Edit only a crossed interface. The source masks own all occupied pixels.
    yy, xx = torch.meshgrid(*[torch.arange(-S, S, device=r.device)] * 2, indexing="ij")
    dy = yy - center[:, 0, None, None]
    dx = xx - center[:, 1, None, None]
    rad = (dy * dy + dx * dx).sqrt()
    ang = torch.atan2(dy, dx) * (A / (2 * math.pi))
    j = ang.floor().long()
    f = ang - j

    def interp(x):
        i = torch.arange(len(x), device=x.device)[:, None, None]
        return (1 - f) * x[i, j % A] + f * x[i, (j + 1) % A]

    signed = interp(r) - rad
    delta = interp(d)
    end = signed + delta
    add = (mask == 0) & (signed <= 0) & (end > 0)
    drop = (mask == 1) & (signed > 0) & (end <= 0)
    return torch.where(
        drop, -1, torch.where(add, end.contiguous().view(torch.int32), 0)
    )
