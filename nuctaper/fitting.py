"""Fit the instance classifiers, quality head and SCR on the labeled partition only."""

import math
from collections import defaultdict
import torch
import numpy as np
from torch.nn import functional as F
from .metrics import match, mode_types
from .fit_scr import train_scr
from .readout import orbit, instance_core_mask
from .geometry import decode_open3
from .training import rgb_tensor


def embedding_batches(model, data, ids):
    for j in range(0, len(ids), 8):
        group = ids[j : j + 8]
        outputs = model(
            rgb_tensor(data, group, "cuda"), return_features=True, return_tokens=True
        )
        logits = outputs["nuclei_binary_map"].diff(dim=1)[:, 0].cpu().numpy()
        hv = outputs["hv_map"].cpu().numpy()
        for i, key in enumerate(group):
            yield key, logits[i], hv[i], (outputs["features"][i], outputs["tokens"][i])


def centroid_features(feat, token, inst):
    p = np.flatnonzero(instance_core_mask(inst).ravel())
    ids, inv, counts = np.unique(
        inst.ravel()[p], return_inverse=True, return_counts=True
    )
    all_ids, first = np.unique(inst, return_index=True)
    missing = (all_ids > 0) & ~np.isin(all_ids, ids)
    if missing.any():
        p = np.concatenate((p, first[missing]))
        ids, inv, counts = np.unique(
            inst.ravel()[p], return_inverse=True, return_counts=True
        )
    if not len(ids):
        return ids, feat.new_empty((0, feat.shape[0] + token.shape[0]))
    device = feat.device
    index = torch.as_tensor(inv, device=device)
    points = torch.as_tensor(p, device=device)
    denom = torch.as_tensor(counts, device=device, dtype=feat.dtype)[:, None]
    sums = feat.new_zeros((len(ids), feat.shape[0]))
    sums.index_add_(0, index, feat.flatten(1).index_select(1, points).T)
    r, c = np.divmod(p, inst.shape[1])
    n = token.shape[1] * token.shape[2]
    tr, tc = r // 16, c // 16
    weights = np.bincount(inv * n + tr * token.shape[2] + tc, minlength=len(ids) * n)
    weights = torch.as_tensor(
        weights.reshape(len(ids), n), device=device, dtype=feat.dtype
    )
    return ids, torch.cat((sums / denom, (weights / denom) @ token.flatten(1).T), 1)


def crop(rgb, inst):
    yy, xx = np.where(inst > 0)
    ids, inv, cnt = np.unique(inst[yy, xx], return_inverse=True, return_counts=True)
    cy = np.bincount(inv, weights=yy) / cnt
    cx = np.bincount(inv, weights=xx) / cnt
    dy, dx = np.mgrid[-16:16, -16:16]
    y = np.rint(cy).astype(int)[:, None, None] + dy
    x = np.rint(cx).astype(int)[:, None, None] + dx
    ok = (y >= 0) & (x >= 0) & (y < 256) & (x < 256)
    y, x = y.clip(0, 255), x.clip(0, 255)
    m = inst[y, x]
    context = np.where(
        ~ok, 3, np.where(m == ids[:, None, None], 1, np.where(m > 0, 2, 0))
    )
    centers = np.column_stack((cy - np.rint(cy), cx - np.rint(cx))).astype("f")
    return dict(
        rgb=rgb[y, x],
        mask=context.astype("uint8"),
        centers=centers,
        area=cnt.astype("i4"),
    )


@torch.no_grad()
def collect(m, data, ids):
    rows = defaultdict(list)
    predlist = []
    totals = []

    def add(inst, view, lab, wt, iou):
        p, v = centroid_features(*tiles, inst)
        assert len(p) == len(lab)
        if not len(p):
            return
        z = crop(rgb, inst)
        z["orbit"] = (
            orbit(
                torch.as_tensor(z["rgb"], device="cuda").permute(0, 3, 1, 2).float()
                / 255
            )
            .cpu()
            .numpy()
        )
        z.update(
            id=p,
            feat=v.cpu().numpy(),
            lab=lab,
            wt=wt,
            iou=iou,
            view=np.full(len(p), view),
            tile=np.full(len(p), j),
        )
        for k, x in z.items():
            rows[k].append(x)

    for j, (idx, lg, hv, tiles) in enumerate(embedding_batches(m, data, ids)):
        rgb = data.read_image(idx)
        inst = decode_open3(lg, hv)
        predlist.append(inst)
        gt, typ, valid, _ = data.read_target(idx)
        keep, lab, iou, counts, raw = match(gt, inst, valid, typ, 5)
        assert valid.all() and np.array_equal(keep, np.arange(len(lab)))
        totals.append(counts)
        add(inst, 0, lab, np.where(lab > 0, 0.5, 0).astype("f"), iou)
        y = mode_types(gt, typ, 5)[np.unique(gt[gt > 0])]
        w = np.ones(len(y), "f")
        w[raw[3]] = 0.5
        add(gt, 1, y, w, np.ones(len(y), "f"))
        if (j + 1) % 500 == 0:
            print("eval", j + 1, len(ids), flush=True)
    d = {k: np.concatenate(v) for k, v in rows.items()}
    d.update(ids=ids, truth=np.array(totals))
    if predlist:
        d["pred"] = np.array(predlist)
    return d


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def feature(d, k):
    x = d["feat"][:, 64:]
    if k == "token":
        return x
    return np.column_stack((x, d["feat"][:, :64] if k == "dense" else d[k]))


def linear(d, klist, quality, seed, steps=100):
    choose = (d["view"] == 0) if quality else d["lab"] > 0
    y = tensor(d["iou"][choose] if quality else d["lab"][choose].astype("int64") - 1)
    wt = tensor(d["wt"][choose])
    D = 1 if quality else d["truth"].shape[1]
    L = len(y)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    init = torch.nn.Linear(384, D)
    xx = []
    stats = []
    for k in klist:
        x = tensor(feature(d, k)[choose])
        m = x.mean(0)
        sd = x.std(0).clamp_min(1e-6)
        stats.append((m, sd))
        xx.append((x - m) / sd)
    dim = max(e.shape[1] for e in xx)
    X = torch.stack([F.pad(e, (0, dim - e.shape[1])) for e in xx])
    del xx
    B = len(klist)
    W = torch.nn.Parameter(
        F.pad(init.weight.detach(), (0, dim - 384)).repeat(B, 1, 1).cuda()
    )
    bias = torch.nn.Parameter(init.bias.detach().repeat(B, 1, 1).cuda())
    opt = torch.optim.AdamW([W, bias], lr=1e-3, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-6)
    for ep in range(steps):
        for ix in tensor(rng.permutation(L)).tensor_split(math.ceil(L / 256)):
            z = torch.bmm(X.index_select(1, ix), W.transpose(1, 2)) + bias
            if quality:
                loss = F.binary_cross_entropy_with_logits(
                    z[:, :, 0], y[ix].expand(B, -1), reduction="sum"
                ) / len(ix)
            else:
                ce = F.cross_entropy(z.flatten(0, 1), y[ix].repeat(B), reduction="none")
                loss = (ce.view(B, -1) * wt[ix]).mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    assert torch.isfinite(W).all()
    return {
        k: dict(
            W=W[j, :, : len(m)].detach().cpu().clone(),
            b=bias[j].detach().cpu().clone(),
            mu=m.cpu(),
            sd=s.cpu(),
        )
        for j, (k, (m, s)) in enumerate(zip(klist, stats))
    }


def fit(model, data, ids, seed=42, epochs=100):
    d = collect(model.eval(), data, ids)
    if not np.any((d["view"] == 0) & (d["lab"] > 0)):
        raise ValueError(
            "No matched training masks. Check checkpoint and annotation alignment."
        )
    state = train_scr(data, d, seed, epochs)
    heads = linear(d, ["token", "orbit"], False, seed, epochs)
    heads.update(linear(d, ["dense"], True, seed, epochs))
    areas = d["area"][d["view"] == 0]
    return dict(
        heads=heads,
        scr=state,
        limit=float(np.quantile(areas, 0.25)),
        ratio=float(d["truth"].sum() / len(areas)),
    )
