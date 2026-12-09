from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"


def test_dashboard_six_tabs_no_exception():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, f"dashboard raised: {at.exception}"
    assert len(at.tabs) == 6, f"expected 6 tabs, got {len(at.tabs)}"


def test_overview_shows_headline():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    texts = [m.value for m in at.markdown]
    joined = " ".join(str(t) for t in texts)
    assert "Car factors dominate" in joined


def test_association_tab_toggle():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    radios = at.radio
    assert len(radios) >= 1, "association run toggle missing"
    radios[0].set_value("B").run()
    assert not at.exception


import json as _json
import shutil as _shutil


def _copy_results(tmp_path):
    dst = tmp_path / "results"
    _shutil.copytree(ROOT / "results", dst)
    return dst


def test_dashboard_survives_empty_mates_missing_rules_and_images(
    tmp_path, monkeypatch
):
    dst = _copy_results(tmp_path)
    js = _json.loads((dst / "integration.json").read_text())
    js["top_teammates"] = []
    js["strongest_rules"]["run_a"]["car"] = None
    (dst / "integration.json").write_text(_json.dumps(js))
    for png in dst.rglob("*.png"):
        png.unlink()

    monkeypatch.setenv("F1DM_RESULTS", str(dst))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, f"dashboard raised: {at.exception}"


def test_dashboard_cache_invalidates_when_artifact_changes(tmp_path, monkeypatch):
    dst = _copy_results(tmp_path)
    monkeypatch.setenv("F1DM_RESULTS", str(dst))
    AppTest.from_file(str(APP), default_timeout=60).run()

    js = _json.loads((dst / "integration.json").read_text())
    js["headline"] = "UNIQUE_REFRESHED_HEADLINE_FOR_CACHE_TEST"
    (dst / "integration.json").write_text(_json.dumps(js))

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    joined = " ".join(str(m.value) for m in at.markdown)
    assert "UNIQUE_REFRESHED_HEADLINE_FOR_CACHE_TEST" in joined
