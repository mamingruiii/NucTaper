"""Average three distinct PanNuke test folds, pooling geometric counts."""

from pathlib import Path
import argparse
import json
from statistics import mean


def summarize(rows):
    if len(rows) != 3 or {r["test_fold"] for r in rows} != {1, 2, 3}:
        raise ValueError("Supply each test fold exactly once")
    if len({r["mode"] for r in rows}) != 1:
        raise ValueError("All folds must use the same mode")
    for key in ("budget", "protocol", "core"):
        if len({r.get(key) for r in rows}) != 1:
            raise ValueError(f"Cannot pool different values of {key}")
    if any(r["tiles"] != {1: 2656, 2: 2523, 3: 2722}[r["test_fold"]] for r in rows):
        raise ValueError("Incomplete PanNuke fold")
    tp = sum(r["geomTP"] for r in rows)
    fp = sum(r["geomFP"] for r in rows)
    gt = sum(sum(r["gt"]) for r in rows)
    return dict(
        mode=rows[0]["mode"],
        **{k: rows[0][k] for k in ("budget", "protocol", "core") if k in rows[0]},
        tiles=sum(r["tiles"] for r in rows),
        bPQ=mean(r["bPQ"] for r in rows),
        mPQ=mean(r["mPQ"] for r in rows),
        geomTP=tp,
        geomFP=fp,
        geomFN=gt - tp,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize([json.loads(f.read_text(encoding="utf8")) for f in args.files]),
            indent=2,
        )
    )
