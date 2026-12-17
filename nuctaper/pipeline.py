"""Tile inference and per-fold evaluation."""

import numpy as np
import torch
from .model import NucTaper
from .readout import FastReadout
from .geometry import decode_open3
from .metrics import match, metrics

MODES = ("system_scr", "system")


class Predictor:
    def __init__(self, geometry, heads, device="cpu", graphs=False):
        self.model = NucTaper.load(geometry, device)
        self.head = FastReadout(heads, graphs, device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, images, mode="system_scr"):
        if not len(images):
            return []
        rgb = np.ascontiguousarray(images)
        if rgb.shape != (len(images), 256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB tiles, shape (B,256,256,3)")
        x = (
            torch.as_tensor(
                np.ascontiguousarray(rgb.transpose(0, 3, 1, 2)), device=self.device
            ).float()
            / 255
        )
        out = self.model(x, return_features=True, return_tokens=True)
        logit = out["nuclei_binary_map"].diff(dim=1)[:, 0].cpu().numpy()
        hv = out["hv_map"].cpu().numpy()
        masks = [decode_open3(l, h) for l, h in zip(logit, hv)]
        return self.head.batch(
            rgb, masks, list(zip(out["features"], out["tokens"])), mode
        )


def evaluate(predict, data, ids, mode="system_scr", batch=8):
    records = []
    for j in range(0, len(ids), batch):
        group = ids[j : j + batch]
        outputs = predict([data.read_image(k) for k in group], mode)
        for k, (mask, types) in zip(group, outputs):
            gt, typ, valid, _ = data.read_target(k)
            _, lab, iou, truth, _ = match(gt, mask, valid, typ, 5)
            pred = np.asarray(
                [types[int(t)] for t in np.unique(mask[mask > 0])], dtype=int
            )
            records.append((lab, iou, truth, pred))
    labs, ious, totals, classes = zip(*records)
    d = dict(
        lab=np.concatenate(labs),
        iou=np.concatenate(ious),
        truth=np.stack(totals),
        tile=np.repeat(np.arange(len(ids)), list(map(len, labs))),
    )
    return dict(tiles=len(ids), mode=mode, **metrics(d, np.concatenate(classes)))
