"""Run nested PanNuke budgets with a shared sampling schedule."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nuctaper.data import BUDGETS


def commands(data, dino, out, core, epochs):
    root = out / f"core_{core}"
    cli = [sys.executable, "-m", "nuctaper"]
    for fold in range(1, 4):
        folder = root / f"fold{fold}"
        for budget in BUDGETS:
            run = folder / f"p{budget}"
            args = [
                "--data", data, "--config", f"configs/fold{fold}.json",
                "--budget", str(budget),
            ]
            source = []
            if budget != BUDGETS[0] and core == "on":
                source = ["--cores-from", folder / f"p{BUDGETS[0]}"]
            yield cli + ["train", *args, "--dino", dino, "--out", run,
                         "--protocol", "paired", "--core", core, "--epochs", epochs, *source]
            inputs = [*args, "--geometry", run / "shared_ssl.pth"]
            heads = run / "heads.pth"
            if not heads.exists():
                yield cli + ["fit", *inputs, "--epochs", epochs, "--out", heads]
            for mode in ("system", "system_scr"):
                yield cli + ["evaluate", *inputs, "--heads", heads,
                             "--mode", mode, "--out", run / f"{mode}.json"]
    for budget in BUDGETS:
        for mode in ("system", "system_scr"):
            files = [root / f"fold{f}/p{budget}/{mode}.json" for f in range(1, 4)]
            yield [sys.executable, "scripts/aggregate.py", *files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core", choices=["on", "off"], default="on")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    for command in commands(a.data, a.dino, a.out, a.core, str(a.epochs)):
        argv = [str(part) for part in command]
        print(shlex.join(argv), flush=True)
        if a.dry_run:
            continue
        if argv[1] == "scripts/aggregate.py":
            report = subprocess.check_output(argv, text=True)
            mode = Path(argv[2])
            dest = mode.parents[2] / f"{mode.parent.name}-{mode.name}"
            dest.write_text(report, encoding="utf8")
            print(report)
        else:
            subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
