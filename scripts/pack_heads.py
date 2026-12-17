"""Combine the original per-fold readouts and radial regressor for inference."""

import argparse
from pathlib import Path
import torch
from nuctaper.scr import Refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "scr", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    state = torch.load(args.fit, map_location="cpu", weights_only=True)
    scr = torch.load(args.scr, map_location="cpu", weights_only=True)
    Refine().load_state_dict(scr)
    heads = state["heads"]
    for name, shape in [("orbit", (5, 492)), ("dense", (1, 448))]:
        if heads[name]["W"].shape != shape:
            raise ValueError(f"Unexpected {name} weight shape")
    result = {k: state[k] for k in ("heads", "limit", "ratio")}
    result["scr"] = scr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(result, stream)


if __name__ == "__main__":
    main()
