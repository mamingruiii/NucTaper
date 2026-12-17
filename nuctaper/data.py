"""PanNuke fold order and lossless conversion from the five instance channels."""

from pathlib import Path
import json
import numpy as np

SIZES = (2656, 2523, 2722)
CLASSES = ("neoplastic", "inflammatory", "connective", "dead", "epithelial")


def fold_ids(fold):
    if fold not in (1, 2, 3):
        raise ValueError("fold must be 1, 2 or 3")
    return list(range(sum(SIZES[: fold - 1]), sum(SIZES[:fold])))


BUDGETS = (5, 10, 25, 50, 100)


def labeled_subset(cfg, percent):
    """Nested prefixes of one seeded permutation, as in the PanNuke study."""
    if percent not in BUDGETS:
        raise ValueError(f"Expected a budget in {BUDGETS}")
    train = fold_ids(cfg["train_fold"])
    order = np.random.default_rng(cfg["seed"]).permutation(train)
    n = max(round(len(train) * percent / 100), 1)
    return sorted(order[:n].tolist())


def split(path, budget=None):
    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    train = fold_ids(cfg["train_fold"])
    labels = cfg["labeled_ids"]
    test = fold_ids(cfg["test_fold"])
    if (
        not labels
        or len(set(labels)) != len(labels)
        or not set(labels) <= set(train)
        or set(train) & set(test)
    ):
        raise ValueError("Invalid labeled subset or overlapping folds")
    if budget is not None:
        if sorted(labels) != labeled_subset(cfg, 5):
            raise ValueError("Budget expansion requires the seeded 5% base configuration")
        labels = labeled_subset(cfg, budget)
        cfg["labeled_ids"] = labels
    return cfg, labels, sorted(set(train) - set(labels)), test


def convert_mask(channels):
    if (
        channels.ndim != 3
        or channels.shape[:2] != (256, 256)
        or channels.shape[2] not in (5, 6)
    ):
        raise ValueError(
            "Expected a 256 x 256 mask with five instance channels and optional background"
        )
    inst = np.zeros((256, 256), np.int32)
    typ = np.zeros_like(inst, dtype=np.uint8)
    for i in range(5):
        v = channels[..., i]
        fg = v > 0
        if np.any(fg & (inst != 0)):
            raise ValueError("Overlapping foreground classes")
        if fg.any():
            inst[fg] = inst.max() + 1 + np.unique(v[fg], return_inverse=True)[1]
            typ[fg] = i
    return inst, typ


def prepare(images, masks, fold, root):
    x = np.load(images, mmap_mode="r", allow_pickle=False)
    y = np.load(masks, mmap_mode="r", allow_pickle=False)
    if x.shape != (SIZES[fold - 1], 256, 256, 3) or len(x) != len(y):
        raise ValueError("Check image dimensions and fold order")
    dest = Path(root) / f"fold{fold}"
    dest.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(x):
        inst, typ = convert_mask(y[i])
        path = dest / f"{i}.npz"
        with path.open("xb") as file:
            np.savez_compressed(file, he=rgb.astype(np.uint8), inst=inst, type=typ)


class PanNuke:
    num_types = 5

    def __init__(self, root):
        self.paths = [
            Path(root) / f"fold{fold}" / f"{i}.npz"
            for fold, n in enumerate(SIZES, 1)
            for i in range(n)
        ]

    def read_image(self, i):
        with np.load(self.paths[i], allow_pickle=False) as f:
            return f["he"].astype(np.uint8)

    def read_target(self, i):
        with np.load(self.paths[i], allow_pickle=False) as f:
            inst = f["inst"].astype(np.int32)
            typ = np.where(inst > 0, f["type"].astype(np.int32) + 1, 0)
        if np.any(inst < 0) or np.any(typ > 5) or np.any((inst > 0) & (typ < 1)):
            raise ValueError(f"Invalid labels in tile {i}")
        return inst, typ, np.ones_like(inst, dtype=bool), {}
