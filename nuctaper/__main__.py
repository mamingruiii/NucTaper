"""Command line entry points for the NucTaper PanNuke experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image
from .data import BUDGETS, PanNuke, prepare, split, fold_ids, labeled_subset
from .pipeline import Predictor, MODES, evaluate


def training_plan(cfg, lab, unlab, budget, protocol, core):
    if protocol == "paper":
        if core != "auto":
            raise ValueError("--core on/off is only available with --protocol paired")
        return lab, unlab, None
    a = labeled_subset(cfg, BUDGETS[0])
    order = np.random.default_rng(cfg["seed"]).permutation(fold_ids(cfg["train_fold"]))
    if set(order[:len(lab)]) != set(lab) or not set(a).issubset(lab):
        raise ValueError("Expected nested label sets from the configured seed")
    b = sorted(set(order.tolist()) - set(a))
    rank = np.argsort(order)[np.array(b) - order.min()]
    return a, b if core != "off" else [], (a, b, rank)


def shared_cores(folder, record, anchors, pool):
    """Validate the shared foreground cache against the teacher split."""
    src = json.loads((folder / "run.json").read_text(encoding="utf8"))
    expected = dict(record["config"], labeled_ids=anchors)
    if (
        src.get("config") != expected
        or src.get("protocol") != "paired"
        or src.get("sampler") != record["sampler"]
        or not src.get("core")
        or any(src.get(k) != record[k] for k in ("epochs", "encoder_sha256", "root"))
    ):
        raise ValueError("Core source must be a matching teacher split")
    path = folder / "pseudo_core.npy"
    cache = np.load(path, mmap_mode="r", allow_pickle=False)
    if cache.shape != (len(pool), 256, 256) or cache.dtype != np.uint8:
        raise ValueError("Invalid paired core cache")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return cache, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(prog="python -m nuctaper")
    commands = parser.add_subparsers(dest="cmd", required=True)
    prep = commands.add_parser(
        "prepare", help="Convert one PanNuke fold to RGB and instance tiles"
    )
    prep.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    for key in ("images", "masks", "data"):
        prep.add_argument("--" + key, required=True, type=Path)
    for action in ("train", "fit", "evaluate", "predict"):
        p = commands.add_parser(action)
        if action != "predict":
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--budget", type=int, choices=BUDGETS,
                           help="Expand the seeded 5%% config to a nested label budget")
            p.add_argument("--data", type=Path, required=True)
        if action != "train":
            p.add_argument("--geometry", type=Path, required=True)
        if action in ("predict", "evaluate"):
            p.add_argument("--heads", type=Path, required=True)
            p.add_argument("--mode", choices=MODES, default="system_scr")
            p.add_argument(
                "--device",
                choices=["cpu", "cuda"],
                default="cuda" if torch.cuda.is_available() else "cpu",
            )
            p.add_argument(
                "--graphs", action="store_true", help="Use CUDA graphs for SCR"
            )
        else:
            p.add_argument("--epochs", type=int, default=100)
        if action == "predict":
            p.add_argument("--image", type=Path, required=True)
        if action == "train":
            p.add_argument("--dino", type=Path, required=True)
            p.add_argument("--protocol", choices=["paper", "paired"], default="paper")
            p.add_argument("--core", choices=["auto", "on", "off"], default="auto")
            p.add_argument("--cores-from", type=Path,
                           help="Reuse foreground targets from the same teacher split")
        if action == "evaluate":
            p.add_argument("--batch", type=int, default=8)
        p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if a.cmd == "prepare":
        return prepare(a.images, a.masks, a.fold, a.data)
    if a.cmd != "predict":
        cfg, lab, unlab, test = split(a.config, a.budget)
        data = PanNuke(a.data)
        seed = cfg["seed"]
        run = {}
        if a.cmd in ("fit", "evaluate"):
            metadata = a.geometry.parent / "run.json"
            if metadata.exists():
                run = json.loads(metadata.read_text(encoding="utf8"))
                if run["config"] != cfg:
                    parser.error("Geometry and config differ. Check the fold and --budget.")
    if a.cmd in ("train", "fit"):
        from .training import set_seed, load_dino, train, pseudo_cache, atomic_save
        from .model import NucTaper

        if a.epochs < 1:
            parser.error("epochs must be positive")
        if not torch.cuda.is_available():
            parser.error("Training requires CUDA")
        if a.cmd == "fit":
            from .fitting import fit

            if a.out.exists():
                raise FileExistsError(a.out)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            state = fit(NucTaper.load(a.geometry, "cuda"), data, lab, seed, a.epochs)
            atomic_save(state, a.out)
            return
        if not torch.cuda.is_bf16_supported():
            parser.error("Student training requires CUDA BF16")
        teacher_ids, pool, paired = training_plan(
            cfg, lab, unlab, a.budget, a.protocol, a.core
        )
        a.out.mkdir(parents=True, exist_ok=True)
        meta = a.out / "run.json"
        record = dict(
            config=cfg,
            epochs=a.epochs,
            root=str(a.data.resolve()),
            encoder_sha256=hashlib.sha256(a.dino.read_bytes()).hexdigest(),
        )
        record.update(
            protocol=a.protocol,
            budget=a.budget,
            core=bool(pool),
            teacher_tiles=len(teacher_ids) if pool else 0,
            student_precision="bf16",
            student_steps_per_epoch=(len(paired[1]) + 2) // 3 if paired else (len(lab) + 1) // 2,
        )
        if paired is not None:
            record["sampler"] = "anchor_pool"
        if a.cores_from is not None:
            if paired is None or not pool:
                parser.error("--cores-from requires paired training with cores enabled")
            cache, digest = shared_cores(a.cores_from, record, teacher_ids, pool)
            record.update(source_core_sha256=digest)
        if meta.exists():
            previous = json.loads(meta.read_text(encoding="utf8"))
            if "protocol" not in previous and unlab and paired is None and a.budget is None:
                # Only original mixed runs have the same precision and sampler.
                legacy = {k: record[k] for k in ("config", "epochs", "root", "encoder_sha256")}
                if legacy == previous:
                    previous = record
            if previous != record:
                raise ValueError(
                    "Use a new run directory when changing the training configuration"
                )
        else:
            if any(a.out.iterdir()):
                raise ValueError("Start training in an empty folder")
            meta.write_text(json.dumps(record, indent=2), encoding="utf8")

        def new_model():
            set_seed(seed)
            return load_dino(NucTaper().cuda(), a.dino)

        pseudo = None
        if a.cores_from is not None:
            pseudo = pool, cache
        elif pool:
            teacher = train(
                new_model(), data, teacher_ids, a.out, "shared_labeled", seed, a.epochs, "cuda"
            )
            pseudo = pool, pseudo_cache(teacher, data, pool, a.out, 4)
            del teacher
        train(
            new_model(),
            data,
            lab,
            a.out,
            "shared_ssl",
            seed,
            a.epochs,
            "cuda",
            pseudo=pseudo,
            paired=paired,
            student=True,
        )
        return
    pred = Predictor(a.geometry, a.heads, a.device, a.graphs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "evaluate":
        if a.batch < 1:
            parser.error("batch must be positive")
        scores = evaluate(pred, data, test, a.mode, a.batch)
        scores.update(
            budget=a.budget if a.budget is not None else run.get("budget"),
            protocol=run.get("protocol"),
            core=run.get("core"),
        )
        result = json.dumps(dict(test_fold=cfg["test_fold"], **scores), indent=2)
        a.out.write_text(result + "\n", encoding="utf8")
        print(result)
    else:
        with Image.open(a.image) as file:
            rgb = np.asarray(file.convert("RGB"))
        mask, table = pred([rgb], a.mode)[0]
        lookup = np.zeros(int(mask.max()) + 1, dtype=np.uint8)
        for k, label in table.items():
            lookup[k] = label
        with a.out.open("wb") as f:
            np.savez_compressed(f, inst=mask, type_map=lookup[mask])
        print(f"Retained {len(table)} nuclei")


if __name__ == "__main__":
    main()
