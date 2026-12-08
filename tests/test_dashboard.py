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
