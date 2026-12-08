import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "report.md"
SLIDES = ROOT / "slides" / "slides.md"


def test_report_exists_with_required_sections():
    assert REPORT.exists(), "report/report.md missing"
    text = REPORT.read_text().lower()
    required = [
        "research question",
        "data & preprocessing",
        "feature layer",
        "leakage",
        "classification",
        "clustering",
        "association",
        "results",
        "discussion",
        "limitations",
        "conclusion",
    ]
    missing = [s for s in required if s not in text]
    assert not missing, f"report missing sections: {missing}"
    assert len(text) > 4000, "report too thin"


def test_report_carries_integration_headline():
    import json

    headline = json.loads(
        (ROOT / "results" / "integration.json").read_text()
    )["headline"]
    key_phrase = headline.split(":")[0]
    assert key_phrase in REPORT.read_text(), "headline not carried into report"


def test_slides_within_12_and_15():
    assert SLIDES.exists(), "slides/slides.md missing"
    slides = [
        s for s in re.split(r"^---\s*$", SLIDES.read_text(), flags=re.M)
        if s.strip()
    ]
    assert 12 <= len(slides) <= 15, f"slide count {len(slides)} outside 12-15"
