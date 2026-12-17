"""Instance classification, quality scoring and scale-aware contour refinement."""

from pathlib import Path
import numpy as np
import torch
import cv2
from .scr import Refine, describe, descriptors, crops, surface, features, shifts, S


def instance_core_mask(inst):
    """Four-neighbor interior with a fallback for each empty core."""
    padded = np.pad(inst, 1, mode="constant", constant_values=0)
    core = (
        (inst > 0)
        & (inst == padded[:-2, 1:-1])
        & (inst == padded[2:, 1:-1])
        & (inst == padded[1:-1, :-2])
        & (inst == padded[1:-1, 2:])
    )
    has_core = np.bincount(inst[core], minlength=int(inst.max()) + 1) > 0
    return (inst > 0) & (core | ~has_core[inst])


def orbit(rgb):
    v = rgb[:, :, 8:24, 8:24]
    a = (v + v.flip(-1) + v.flip(-2) + v.flip((-1, -2))) * 0.25
    a = (a + a.transpose(2, 3)) * 0.5
    i, j = torch.triu_indices(8, 8, device=v.device)
    return a[:, :, i, j].flatten(1)


def commit(inst, drop, add):
    proposal = inst.copy()
    if not len(drop) and not len(add):
        return proposal
    if len(drop):
        proposal[drop[:, 1], drop[:, 2]] = 0
    if len(add):
        y, x, label, priority = add[:, 1:].T
        key = y * inst.shape[1] + x
        if len(key) == len(np.unique(key)):
            proposal[y, x] = label
        else:
            # Highest positive radial depth wins.
            order = np.argsort(priority, kind="stable")
            proposal[y[order], x[order]] = label[order]
    # Check only altered IDs. An ROI around changed pixels alone may miss
    # disconnected remnants, so use joint object boxes.
    from scipy import ndimage as ndi

    boxes = ndi.find_objects(np.maximum(inst, proposal))
    touched = np.unique(np.r_[drop[:, 3], add[:, 3]])
    for k in touched:
        box = boxes[k - 1]
        comp = proposal[box] == k
        if (
            comp.sum() < 5
            or cv2.connectedComponents(comp.view(np.uint8), connectivity=8)[0] > 2
        ):
            proposal[box][comp] = 0
            proposal[box][inst[box] == k] = k
    return proposal


class FrozenReadout:
    def __init__(self, fold_file, device="cuda"):
        state = torch.load(Path(fold_file), weights_only=True, map_location=device)
        if "scr" not in state:
            raise ValueError(
                "Missing SCR state. Combine archived files with scripts/pack_heads.py."
            )
        self.net = Refine().to(device)
        self.net.load_state_dict(state["scr"])
        self.net.eval().requires_grad_(False)
        self.reference = float(state["limit"])
        if not np.isfinite(self.reference) or self.reference <= 0:
            raise ValueError("Invalid reference area")
        self.cutoff = 1800
        self.ratio = state["ratio"]
        self.heads = state["heads"]
        if self.heads["orbit"]["W"].shape[0] != 5:
            raise ValueError("Requires a PanNuke model")

    def linear(self, k, v):
        h = self.heads[k]
        return ((v - h["mu"]) / h["sd"]) @ h["W"].T + h["b"]


def core_features(pair, mask, ids, dense):
    feat, tokens = pair
    pos = np.flatnonzero(instance_core_mask(mask))
    lut = np.full(int(ids[-1]) + 1, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    rev = lut[mask.ravel()[pos]]
    n = np.bincount(rev, minlength=len(ids))
    if (n == 0).any():
        raise RuntimeError("Missing or changed instance after SCR")
    tid = (pos // 4096) * 16 + (pos % 256) // 16
    weights = np.bincount(rev * 256 + tid, minlength=len(ids) * 256).reshape(-1, 256)
    mat = torch.as_tensor(weights, dtype=tokens.dtype, device=tokens.device)
    count = torch.as_tensor(n, dtype=feat.dtype, device=feat.device)[:, None]
    pooled = (mat / count) @ tokens.flatten(1).T
    if not dense:
        return pooled, None
    index = torch.as_tensor(rev, device=feat.device)
    pts = torch.as_tensor(pos, device=feat.device)
    x = feat.new_zeros((len(ids), feat.shape[0]))
    x.index_add_(0, index, feat.flatten(1).index_select(1, pts).T)
    return pooled, torch.cat((pooled, x / count), 1)


class FastReadout(FrozenReadout):
    def __init__(self, file, graphs=True, device="cuda"):
        super().__init__(file, device)
        self.device = self.net.mu.device
        self.graphs = graphs and self.device.type == "cuda"
        self.cache = {}
        self.chunk = 128

    def calibrate(self, raw, r, rows):
        return raw + 0.55 * (1 - rows[:, 6, None] / self.reference).clamp_min(0)

    def _propose(self, images, masks, rows):
        rgb, mask, _, _ = crops(images, masks, rows)
        c = rows[:, 4:6]
        r, ok = surface(mask == 1, c)
        raw = self.net(features(rgb, c, r))
        d = torch.where(
            (ok > 0) & (r < 21.5) & (r > 1), self.calibrate(raw, r, rows), 0.0
        )
        return shifts(mask, c, r, d)

    def _graph(self, rgb, masks, rows):
        if not self.graphs:
            return self._propose(rgb, masks, rows)
        n = len(rows)
        bucket = max(8, 1 << ((n - 1).bit_length()))
        key = (len(masks), bucket)
        if key not in self.cache:
            x = torch.empty_like(rgb)
            m = torch.empty_like(masks)
            desc = rows.new_zeros((bucket, 7))
            x.copy_(rgb)
            m.copy_(masks)
            desc[:n].copy_(rows)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._propose(x, m, desc)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                result = self._propose(x, m, desc)
            self.cache[key] = (graph, x, m, desc, result)
        graph, x, m, desc, result = self.cache[key]
        x.copy_(rgb)
        m.copy_(masks)
        desc[:n].copy_(rows)
        graph.replay()
        return result[:n]

    def _edit(self, images, masks, entries):

        rows = descriptors(masks, self.cutoff)
        if not len(rows):
            return masks
        rgb = torch.as_tensor(np.asarray(images), device=self.device)
        mm = torch.as_tensor(np.asarray(masks, dtype="i4"), device=self.device)
        desc = torch.as_tensor(rows, device=self.device)
        pieces = [self._graph(rgb, mm, b).clone() for b in desc.split(self.chunk)]
        flags = torch.cat(pieces).cpu().numpy()
        u, y, x = np.nonzero(flags)
        tile, pid, cy, cx = rows[u, :4].astype(np.int64).T
        v = flags[u, y, x]
        act = np.column_stack((tile, cy + y - S, cx + x - S, pid, v))
        return [
            commit(m, act[(tile == j) & (v < 0)], act[(tile == j) & (v > 0)])
            for j, m in enumerate(masks)
        ]

    @torch.inference_mode()
    def batch(self, images, masks, maps, mode="system_scr"):
        if mode not in {"system", "system_scr"}:
            raise ValueError(mode)
        if not (len(images) == len(masks) == len(maps)):
            raise ValueError("Input batch lengths differ")
        if not len(masks):
            return []
        for img, mask in zip(images, masks):
            if (
                img.shape != (256, 256, 3)
                or img.dtype != np.uint8
                or mask.shape != (256, 256)
                or mask.min() < 0
                or mask.max() > 8191
            ):
                raise ValueError("Requires 256 x 256 RGB and local nonnegative IDs")
        entries = [describe(m) for m in masks]
        patches, records = [], []
        d = np.arange(-8, 8)
        for img, m, pair, (ids, _, ctr) in zip(images, masks, maps, entries):
            if not len(ids):
                records.append(None)
                continue
            tok, features = core_features(pair, m, ids, True)
            records.append((tok, features))
            y, x = np.rint(ctr).astype(int).T
            patches.append(
                img[
                    (y[:, None, None] + d[None, :, None]).clip(0, 255),
                    (x[:, None, None] + d[None, None, :]).clip(0, 255),
                ]
            )
        if not patches:
            return [(m.copy(), {}) for m in masks]
        patch = torch.as_tensor(np.concatenate(patches), device=self.device)
        # Align the 16-pixel crop with the center of the 32-pixel training patch.
        patch = torch.nn.functional.pad(patch.permute(0, 3, 1, 2), (8, 8, 8, 8))
        color = orbit(patch.float() / 255)
        tokens = torch.cat([p[0] for p in records if p is not None])
        label = self.linear("orbit", torch.cat((tokens, color), 1)).argmax(1) + 1
        edited = masks if mode == "system" else self._edit(images, masks, entries)
        dense = torch.cat([p[1] for p in records if p is not None])
        q = self.linear("dense", dense).flatten().sigmoid()
        values = torch.stack((label.float(), q), 1).cpu().numpy()
        answer, start = [], 0
        for new, (ids, _, _) in zip(edited, entries):
            if not len(ids):
                answer.append((new.copy(), {}))
                continue
            pred, score = values[start : start + len(ids)].T
            start += len(ids)
            k = (
                1
                + (
                    np.sort(score)[::-1].cumsum()
                    / (self.ratio * len(ids) + np.arange(1, len(ids) + 1))
                ).argmax()
            )
            order = np.argsort(-score, kind="stable")[:k]
            lut = np.zeros(int(ids[-1]) + 1, dtype=new.dtype)
            lut[ids[order]] = ids[order]
            answer.append((lut[new], {int(ids[j]): int(pred[j]) for j in order}))
        return answer
