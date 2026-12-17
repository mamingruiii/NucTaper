"""Open3 watershed. Use logits and raw horizontal/vertical fields."""

from dataclasses import dataclass
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.segmentation import watershed


@dataclass(frozen=True)
class PostConfig:
    fg_threshold: float = 0.5
    hv_threshold: float = 0.45
    foreground_min_size: int = 10
    marker_min_size: int = 10
    ksize: int = 21
    seed_mode: str = "open3"


def probability(logit):
    return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))


def size_filter(labels, minimum):
    keep = np.bincount(labels.ravel()) >= minimum
    keep[0] = False
    return labels * keep[labels]


def seeds(raw, kernel, minimum):
    opened = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return size_filter(ndi.label(opened)[0], minimum)


def decode_open3(logit, hv, cfg=PostConfig()):
    if cfg.seed_mode != "open3":
        raise ValueError("NucTaper requires the matched open3 configuration.")
    return watershed_maps(
        probability(logit).astype(np.float32), np.tanh(hv).astype(np.float32), cfg
    )


def watershed_maps(prob, fields, cfg):
    raw_fg = prob >= cfg.fg_threshold
    fg = size_filter(ndi.label(raw_fg)[0], cfg.foreground_min_size) > 0

    def normalize(a):
        return cv2.normalize(a, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    h = 1 - normalize(
        cv2.Sobel(normalize(fields[0]), cv2.CV_64F, 1, 0, ksize=cfg.ksize)
    )
    v = 1 - normalize(
        cv2.Sobel(normalize(fields[1]), cv2.CV_64F, 0, 1, ksize=cfg.ksize)
    )
    overall = np.maximum(np.maximum(h, v) - (~fg).astype(np.int32), 0)
    dist = -cv2.GaussianBlur((1 - overall) * fg, (3, 3), 0)
    raw = ndi.binary_fill_holes(fg & (overall < cfg.hv_threshold))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    marker = seeds(raw, kernel, cfg.marker_min_size)
    return watershed(dist, markers=marker, mask=fg).astype(np.int32)
