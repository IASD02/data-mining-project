import importlib.util
import sys
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("run", Path("run.py"))
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)


def test_backup_and_restore_round_trip(tmp_path):
    target = tmp_path / "data" / "staging"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("keep")
    backup_root = tmp_path / "backup"
    backup_root.mkdir()

    backups = run.backup_targets([target], backup_root)
    assert not target.exists()
    assert backups

    run.restore_targets(backups)
    assert (target / "keep.txt").read_text() == "keep"


def test_force_failure_restores_wiped_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "STAGES", ["01_ingest"])
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline" / "01_ingest.py").write_text("")
    for rel in run.WIPE_DIRS:
        p = tmp_path / rel
        p.mkdir(parents=True)
        (p / "keep.txt").write_text("keep")

    class _Failed:
        returncode = 1

    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: _Failed())
    monkeypatch.setattr(sys, "argv", ["run.py", "--force"])

    assert run.main() == 1
    for rel in run.WIPE_DIRS:
        assert (tmp_path / rel / "keep.txt").read_text() == "keep"
