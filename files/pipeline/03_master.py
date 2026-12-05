r"""Stage 03: staged tables -> data/processed/master_driver_race.parquet (+ modern view)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f1dm.master import PROCESSED_DIR, save


def run() -> None:
    master, modern = save()
    dnf_rate = master["is_dnf"].mean() * 100
    print(
        f"master rows={len(master):,} cols={len(master.columns)} "
        f"| modern rows={len(modern):,} | DNF rate {dnf_rate:.1f}% "
        f"-> {PROCESSED_DIR}"
    )


if __name__ == "__main__":
    run()
