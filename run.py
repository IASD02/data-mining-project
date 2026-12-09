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
import tempfile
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


def backup_targets(targets, backup_root: Path):
    """Move existing targets into backup_root, returning (original, backup)."""
    backups = []
    for i, target in enumerate(targets):
        target = Path(target)
        if not target.exists():
            continue
        backup = Path(backup_root) / f"{i}_{target.name}"
        shutil.move(str(target), str(backup))
        backups.append((target, backup))
    return backups


def restore_targets(backups) -> None:
    """Put each backed-up directory back, replacing whatever is present."""
    for original, backup in backups:
        if not Path(backup).exists():
            continue
        original = Path(original)
        if original.exists():
            if original.is_dir():
                shutil.rmtree(original)
            else:
                original.unlink()
        shutil.move(str(backup), str(original))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete derived outputs (staging/features/results) first",
    )
    args = parser.parse_args()

    backup_root = Path(tempfile.mkdtemp(prefix="f1dm-wipe-"))
    backups = []
    if args.force:
        backups = backup_targets(
            [ROOT / rel for rel in WIPE_DIRS], backup_root
        )
        for rel in WIPE_DIRS:
            if not (ROOT / rel).exists():
                print(f"wiped {rel}")

    for i, stage in enumerate(STAGES, 1):
        script = ROOT / "pipeline" / f"{stage}.py"
        if not script.exists():
            print(f"missing stage script: {script}", file=sys.stderr)
            restore_targets(backups)
            shutil.rmtree(backup_root, ignore_errors=True)
            return 2
        print(f"[{i}/{len(STAGES)}] {stage}", flush=True)
        proc = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if proc.returncode != 0:
            print(f"FAILED {stage} (exit {proc.returncode})", file=sys.stderr)
            restore_targets(backups)
            shutil.rmtree(backup_root, ignore_errors=True)
            return proc.returncode

    shutil.rmtree(backup_root, ignore_errors=True)
    print(f"OK: all {len(STAGES)} stages completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
