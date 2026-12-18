"""Supervised teacher and shared student with two-view foreground supervision."""

import time
from argparse import Namespace
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage
from scipy.ndimage import center_of_mass
from .geometry import PostConfig, watershed_maps
from .metrics import _inter_area_matrix
from .readout import instance_core_mask


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dino(model, path="vit256_small_dino.pth", freeze=True, verbose=True):
    # Older DINO archives include the training arguments and NumPy scalars.
    scalar = (
        np._core.multiarray.scalar
        if hasattr(np, "_core")
        else np.core.multiarray.scalar
    )
    allowed = [
        Namespace,
        np.dtype,
        (scalar, "numpy.core.multiarray.scalar"),
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        sd = torch.load(path, map_location="cpu", weights_only=True)["teacher"]
    clean = {}
    for k, v in sd.items():
        kk = k.replace("module.", "").replace("backbone.", "")
        if kk.startswith("head."):
            continue
        clean[kk] = v
    enc_sd = (
        model.cellvit.encoder.state_dict()
        if hasattr(model, "cellvit")
        else model.encoder.state_dict()
    )
    matched, hard_missing = {}, []
    for k, v in enc_sd.items():
        if k in clean and clean[k].shape == v.shape:
            matched[k] = clean[k]
        elif not k.startswith("head."):
            hard_missing.append(k)
    if hard_missing:
        raise RuntimeError(f"[load_dino] Missing encoder tensors: {hard_missing[:20]}")
    enc = model.cellvit.encoder if hasattr(model, "cellvit") else model.encoder
    enc.load_state_dict(matched, strict=False)
    if freeze:
        for p in enc.parameters():
            p.requires_grad = False
    if verbose:
        print(f"[load_dino] Loaded {len(matched)}/{len(enc_sd)} encoder tensors")
    return model


def dominant_types(inst, type_map):
    flat_inst = inst.ravel()
    flat_type = type_map.ravel()
    max_id = int(inst.max())
    if max_id == 0:
        return np.zeros(1, np.int64)
    counts = np.zeros((max_id + 1, 6), np.int64)
    np.add.at(counts, (flat_inst, flat_type), 1)
    counts[:, 0] = 0
    return counts.argmax(axis=1)


def instance_type_loss(logits, inst_map, type_by_id_np):
    """Mean class probability within each instance core."""
    device = logits.device
    type_by_id = torch.from_numpy(type_by_id_np).long().to(device)
    inst_map_np = inst_map.cpu().numpy()
    core = instance_core_mask(inst_map_np)
    core_map = np.where(core, inst_map_np, 0)
    inst_map = torch.from_numpy(core_map).long().to(device)
    pixel_type = type_by_id[inst_map]
    valid = (inst_map > 0) & (pixel_type > 0)
    if not valid.any():
        return None, None
    ids, index = torch.unique(inst_map[valid], return_inverse=True)
    gt_type = type_by_id[ids]  # 1..5
    prob_valid = logits[1:].softmax(dim=0)[:, valid]
    num_types = prob_valid.shape[0]
    per_inst_sum = prob_valid.new_zeros(ids.numel(), num_types).scatter_add(
        0, index[:, None].expand(-1, num_types), prob_valid.T
    )
    per_inst_n = torch.bincount(index, minlength=ids.numel()).float()
    per_inst_mean = per_inst_sum / per_inst_n.clamp_min(1)[:, None]
    gt_idx = gt_type - 1
    per_inst_loss = (
        -per_inst_mean[torch.arange(ids.numel(), device=device), gt_idx]
        .clamp_min(1e-6)
        .log()
    )
    per_inst_type = gt_type
    return per_inst_loss, per_inst_type


def get_bounding_box(img):
    rows = np.any(img, axis=1)
    cols = np.any(img, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return rmin, rmax, cmin, cmax


def gen_instance_hv_map(inst_map):
    """Normalized horizontal and vertical offsets from instance centroids."""
    orig = inst_map.copy()
    H, W = orig.shape[:2]
    x_map = np.zeros((H, W), np.float32)
    y_map = np.zeros((H, W), np.float32)

    inst_list = list(np.unique(orig))
    if 0 in inst_list:
        inst_list.remove(0)
    for inst_id in inst_list:
        inst = np.array(orig == inst_id, np.uint8)
        rmin, rmax, cmin, cmax = get_bounding_box(inst)
        rmin = max(rmin - 2, 0)
        cmin = max(cmin - 2, 0)
        rmax = min(rmax + 2, H)
        cmax = min(cmax + 2, W)
        inst_crop = inst[rmin:rmax, cmin:cmax]
        if inst_crop.shape[0] < 2 or inst_crop.shape[1] < 2:
            continue
        com = center_of_mass(inst_crop)
        cy = int(com[0] + 0.5)
        cx = int(com[1] + 0.5)
        xr = np.arange(1, inst_crop.shape[1] + 1) - cx
        yr = np.arange(1, inst_crop.shape[0] + 1) - cy
        xx, yy = np.meshgrid(xr, yr)
        xx[inst_crop == 0] = 0
        yy[inst_crop == 0] = 0
        xx = xx.astype(np.float32)
        yy = yy.astype(np.float32)
        negx = xx[xx < 0]
        if negx.size:
            xx[xx < 0] /= -negx.min()
        posx = xx[xx > 0]
        if posx.size:
            xx[xx > 0] /= posx.max()
        negy = yy[yy < 0]
        if negy.size:
            yy[yy < 0] /= -negy.min()
        posy = yy[yy > 0]
        if posy.size:
            yy[yy > 0] /= posy.max()
        x_map[rmin:rmax, cmin:cmax][inst_crop > 0] = xx[inst_crop > 0]
        y_map[rmin:rmax, cmin:cmax][inst_crop > 0] = yy[inst_crop > 0]

    return np.stack([x_map, y_map], axis=0)  # (2,H,W)


def match_masks(gt, pred):
    inter, gt_area, pred_area = _inter_area_matrix(gt, pred)
    union = gt_area[:, None] + pred_area[None, :] - inter
    iou = inter / np.maximum(union, 1e-8)
    g, p = np.where(iou > 0.5)
    return g + 1, p + 1, iou[g, p], pred_area


def atomic_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def rgb_tensor(data, ids, device, rng=None):
    x = np.stack([data.read_image(i).transpose(2, 0, 1) for i in ids])
    x = torch.as_tensor(x, device=device).float() / 255
    if rng is not None:
        contrast = torch.as_tensor(
            rng.uniform(0.9, 1.1, (len(ids), 3, 1, 1)), device=device, dtype=x.dtype
        )
        shift = torch.as_tensor(
            rng.uniform(-0.05, 0.05, (len(ids), 3, 1, 1)), device=device, dtype=x.dtype
        )
        x = (x * contrast + shift).clamp(0, 1)
    return x


def masked(value, valid):
    valid = valid.expand_as(value)
    return (value * valid).sum() / valid.sum().clamp_min(1)


def pack_supervision(data, ids):
    targets = {}
    for i in ids:
        inst, typ, valid, _ = data.read_target(i)
        hv = gen_instance_hv_map(inst)
        targets[i] = inst, typ, valid, hv
    return targets


@torch.inference_mode()
def pseudo_cache(teacher, data, ids, out, batch):
    """Class-free matched views, using no targets from the unlabelled pool."""
    if not ids:
        raise ValueError("A foreground cache requires a nonempty pool")
    path = out / "pseudo_core.npy"
    if path.exists():
        cache = np.load(path, mmap_mode="r")
        if cache.shape != (len(ids), 256, 256):
            raise ValueError(f"Invalid pseudo cache shape: {cache.shape}")
        return cache
    tmp = out / "pseudo_core.part.npy"
    cache = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint8, shape=(len(ids), 256, 256)
    )
    device = next(teacher.parameters()).device
    cfg = PostConfig(hv_threshold=0.40)
    teacher.eval()
    for start in range(0, len(ids), batch):
        group = ids[start : start + batch]
        x = rgb_tensor(data, group, device)
        first, second = teacher(x), teacher(x.flip(-1))
        p0 = first["nuclei_binary_map"].diff(dim=1).sigmoid()[:, 0].cpu().numpy()
        p1 = (
            second["nuclei_binary_map"]
            .diff(dim=1)
            .sigmoid()[:, 0]
            .flip(-1)
            .cpu()
            .numpy()
        )
        h0 = first["hv_map"].tanh().cpu().numpy()
        h1 = second["hv_map"].tanh().flip(-1).cpu().numpy()
        h1[:, 0] *= -1
        for j, (p, q, h, k) in enumerate(zip(p0, p1, h0, h1)):
            a, b = watershed_maps(p, h, cfg), watershed_maps(q, k, cfg)
            g, pred, _, _ = match_masks(a, b)
            core = np.zeros(p.shape, bool)
            for ga, pb in zip(g, pred):
                overlap = (a == ga) & (b == pb)
                eroded = ndimage.binary_erosion(overlap)
                core |= eroded if eroded.any() else overlap
            cache[start + j] = core & (p >= 0.55) & (q >= 0.55)
        if (start // batch) % 100 == 0:
            print(f"  pseudo {start}/{len(ids)}", flush=True)
    cache.flush()
    del cache
    tmp.replace(path)
    return np.load(path, mmap_mode="r")


def training_batches(ids, pool, rng, batch_size, paired=None):
    """Yield input IDs, supervised prefix length and indices into the core cache."""
    half = max(batch_size // 2, 1)
    if paired is None:
        order = rng.permutation(ids).tolist()
        for start in range(0, len(order), half):
            lab = order[start : start + half]
            need = batch_size - len(lab)
            extra = rng.choice(len(pool), need, replace=len(pool) < need) if pool else []
            yield lab + [pool[i] for i in extra], len(lab), extra
        return

    anchors, complement, rank = paired
    width = batch_size - 1
    if width < 1 or len(complement) < width or not anchors:
        raise ValueError("Insufficient tiles for a paired batch")
    if pool and pool != complement:
        raise ValueError("Core cache order must match the sampling pool")
    steps = (len(complement) + width - 1) // width
    repeats = (steps + len(anchors) - 1) // len(anchors)
    stream = np.concatenate([rng.permutation(anchors) for _ in range(repeats)])
    perm = rng.permutation(len(complement))
    groups = np.resize(perm, steps * width).reshape(steps, width)
    for anchor, group in zip(stream, groups):
        # Keep the supervised prefix aligned with the seeded label order.
        extra = group[np.argsort(rank[group])]
        batch = [int(anchor)] + [complement[i] for i in extra]
        yield batch, 1 + int((rank[extra] < len(ids)).sum()), extra


def train(
    model, data, ids, out, name, seed, epochs, device, *,
    pseudo=None, batch_size=4, paired=None, student=False
):
    finished, partial = out / f"{name}.pth", out / f"{name}_resume.pth"
    if finished.exists():
        model.load_state_dict(
            torch.load(finished, map_location="cpu", weights_only=True)["model"]
        )
        return model.eval()
    targets = pack_supervision(data, ids)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
    start = 0
    if partial.exists():
        saved = torch.load(partial, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        start = saved["epoch"] + 1
    unlab, pseudo_maps = pseudo if pseudo is not None else ([], None)
    amp = torch.device(device).type == "cuda" and (student or len(unlab) > 0)
    for ep in range(start, epochs):
        t0 = time.perf_counter()
        model.train()
        rng = np.random.default_rng(np.random.SeedSequence([seed, ep]))
        batch_losses = []
        for batch, n, extra in training_batches(ids, unlab, rng, batch_size, paired):
            lab = batch[:n]
            x = rgb_tensor(data, batch, device, rng)
            inst, typ, valid, hv = zip(*(targets[k] for k in lab))
            gt_fg = torch.as_tensor(np.stack(inst)[:, None] > 0, device=device).float()
            valid_t = torch.as_tensor(np.stack(valid)[:, None], device=device)
            hv_fg = valid_t & (gt_fg > 0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out_map = model(x)
            out_map = {
                k: v.float() if torch.is_tensor(v) else v for k, v in out_map.items()
            }
            fg = out_map["nuclei_binary_map"].diff(dim=1)
            pred_hv = out_map["hv_map"][:n].tanh()
            gt_hv = torch.as_tensor(np.stack(hv), device=device)
            hv_loss = masked((pred_hv - gt_hv).square(), hv_fg)
            dx = (pred_hv[:, 0, :, 1:] - pred_hv[:, 0, :, :-1]) - (
                gt_hv[:, 0, :, 1:] - gt_hv[:, 0, :, :-1]
            )
            dy = (pred_hv[:, 1, 1:, :] - pred_hv[:, 1, :-1, :]) - (
                gt_hv[:, 1, 1:, :] - gt_hv[:, 1, :-1, :]
            )
            grad = (
                masked(dx.square(), hv_fg[:, 0, :, 1:] & hv_fg[:, 0, :, :-1])
                + masked(dy.square(), hv_fg[:, 0, 1:, :] & hv_fg[:, 0, :-1, :])
            ) / 2
            pred = fg[:n].sigmoid() * valid_t
            tgt = gt_fg * valid_t
            loss = (
                masked(
                    F.binary_cross_entropy_with_logits(fg[:n], gt_fg, reduction="none"),
                    valid_t,
                )
                + 1
                - (2 * (pred * tgt).sum() + 1) / (pred.sum() + tgt.sum() + 1)
                + hv_loss
                + 0.5 * grad
            )
            losses = []
            for j in range(n):
                clean_inst = np.where(valid[j], inst[j], 0)
                gt_type = dominant_types(clean_inst, np.where(valid[j], typ[j], 0))
                per_inst, _ = instance_type_loss(
                    out_map["nuclei_type_map"][j],
                    torch.as_tensor(clean_inst, device=device, dtype=torch.long),
                    gt_type,
                )
                if per_inst is not None:
                    losses.append(per_inst)
            if losses:
                loss = loss + torch.cat(losses).mean()
            if len(extra) and pseudo_maps is not None:
                confident = torch.as_tensor(
                    np.asarray(pseudo_maps[extra])[:, None] > 0, device=device
                )
                # B is the final slice even when all inputs have dense labels.
                b_logits = fg[-len(extra):]
                loss = loss + min(ep / 5, 1) * masked(F.softplus(-b_logits), confident)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            batch_losses.append(loss.detach())
        sched.step()
        mean_loss = torch.stack(batch_losses).mean().item()
        print(
            f"[{name}] epoch={ep + 1}/{epochs} loss={mean_loss:.4f} secs={time.perf_counter() - t0:.1f}",
            flush=True,
        )
        atomic_save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
            },
            partial,
        )
    atomic_save({"model": model.state_dict()}, finished)
    partial.unlink(missing_ok=True)
    return model.eval()
