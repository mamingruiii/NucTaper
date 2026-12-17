"""Command line entry points for the NucTaper PanNuke experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import cv2
from PIL import Image
from .data import PanNuke, prepare, split
from .pipeline import Predictor, MODES, evaluate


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
        if action == "evaluate":
            p.add_argument("--batch", type=int, default=8)
        p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if a.cmd == "prepare":
        return prepare(a.images, a.masks, a.fold, a.data)
    if a.cmd != "predict":
        cfg, lab, unlab, test = split(a.config)
        data = PanNuke(a.data)
        seed = cfg["seed"]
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
        a.out.mkdir(parents=True, exist_ok=True)
        meta = a.out / "run.json"
        record = dict(
            config=cfg,
            epochs=a.epochs,
            root=str(a.data.resolve()),
            encoder_sha256=hashlib.sha256(a.dino.read_bytes()).hexdigest(),
        )
        if meta.exists():
            if json.loads(meta.read_text(encoding="utf8")) != record:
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

        teacher = train(
            new_model(), data, lab, a.out, "shared_labeled", seed, a.epochs, "cuda"
        )
        cache = pseudo_cache(teacher, data, unlab, a.out, 4)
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
            pseudo=(unlab, cache),
        )
        return
    pred = Predictor(a.geometry, a.heads, a.device, a.graphs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "evaluate":
        if a.batch < 1:
            parser.error("batch must be positive")
        scores = evaluate(pred, data, test, a.mode, a.batch)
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
