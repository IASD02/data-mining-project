#!/usr/bin/env python3
"""Rebuild the whole project: pipeline stages 01 -> 08 in order.

Usage:
    python run.py            # run all stages (overwrites outputs)
    python run.py --force    # wipe derived outputs first, then run all

Each stage is executed as a subprocess with this repo as cwd, so stage-level
`sys.path` setup and exit codes behave exactly as when run manually.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STAGES = [
    "01_ingest",
    "02_quality",
    "03_master",
    "04_features",
    "05_classification",
    "06_clustering",
    "07_association",
    "08_integrate",
]

WIPE_DIRS = [
    "data/staging",
    "data/processed",
    "data/features",
    "results",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete derived outputs (staging/features/results) first",
    )
    args = parser.parse_args()

    if args.force:
        for rel in WIPE_DIRS:
            target = ROOT / rel
            if target.exists():
                shutil.rmtree(target)
                print(f"wiped {rel}")

    for i, stage in enumerate(STAGES, 1):
        script = ROOT / "pipeline" / f"{stage}.py"
        if not script.exists():
            print(f"missing stage script: {script}", file=sys.stderr)
            return 2
        print(f"[{i}/{len(STAGES)}] {stage}", flush=True)
        proc = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if proc.returncode != 0:
            print(f"FAILED {stage} (exit {proc.returncode})", file=sys.stderr)
            return proc.returncode

    print(f"OK: all {len(STAGES)} stages completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
