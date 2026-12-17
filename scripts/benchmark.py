"""Measure steady-state latency on preloaded PanNuke tiles."""

import argparse
import json
import time
from statistics import median
from pathlib import Path
import cv2
import torch
from nuctaper.data import PanNuke, split
from nuctaper.pipeline import Predictor, MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "config", "geometry", "heads"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--mode", choices=MODES, default="system_scr")
    p.add_argument("--batch", type=int, choices=(1, 8), default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--repeats", type=int, default=15)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    data = PanNuke(args.data)
    _, _, _, test = split(args.config)
    model = Predictor(args.geometry, args.heads, args.device, graphs=True)
    tiles = [data.read_image(i) for i in test[:128]]

    def run():
        for j in range(0, len(tiles), args.batch):
            model(tiles[j : j + args.batch], args.mode)
        if args.device == "cuda":
            torch.cuda.synchronize()

    run()
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        run()
        samples.append((time.perf_counter() - start) * 1000 / len(tiles))
    print(
        json.dumps(
            dict(
                mode=args.mode,
                batch=args.batch,
                device=args.device,
                median_ms_per_tile=median(samples),
                samples_ms_per_tile=samples,
            )
        )
    )


if __name__ == "__main__":
    main()
