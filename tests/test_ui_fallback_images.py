"""Tests for out-of-domain fallback UI, image URL validation, and neutral placeholders."""

import json
from pathlib import Path
import subprocess

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_JS_PATH = ROOT_DIR / "frontend" / "app.js"
INDEX_HTML_PATH = ROOT_DIR / "frontend" / "index.html"


def _run_node_eval(js_expr: str):
    script = f"const app = require({json.dumps(str(APP_JS_PATH))}); console.log(JSON.stringify({js_expr}));"
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_out_of_domain_state_html_and_logic() -> None:
    """Unrelated / zero-result queries trigger out-of-domain state with required message & chips."""
    html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    assert "VibeFinder specializes in restaurant discovery." in html
    for label in ("Birthday Dinner", "Family Lunch", "Romantic Date", "Friends Meetup"):
        assert label in html
    assert "Return to Restaurant Discovery" in html

    # Unrelated query (no recs, no rescue alternatives) -> show out-of-domain UI
    assert (
        _run_node_eval(
            'app.shouldShowOutOfDomainState({status: "insufficient_evidence", recommendations: [], vibe_rescue: {triggered: true, alternatives: []}})'
        )
        is True
    )


def test_empty_results_with_vibe_rescue_alternatives() -> None:
    """When Vibe Rescue has alternatives, out-of-domain state is suppressed so alternatives show."""
    assert (
        _run_node_eval(
            'app.shouldShowOutOfDomainState({status: "insufficient_evidence", recommendations: [], vibe_rescue: {triggered: true, alternatives: [{restaurant_id: "r1"}]}})'
        )
        is False
    )


def test_valid_query_with_missing_image_renders_neutral_placeholder() -> None:
    """Missing image renders neutral restaurant-themed placeholder, never a random food photo."""
    markup = _run_node_eval('app.renderCardImageMarkup({restaurant_name: "Jalsa"})')
    assert "rec-image-placeholder" in markup
    assert "No verified restaurant photo in dataset" in markup
    assert "<img" not in markup
    assert ".jpg" not in markup


def test_invalid_and_broken_image_url_fallback() -> None:
    """Invalid URLs are rejected; valid URLs include onerror graceful fallback handler."""
    assert _run_node_eval('app.isValidImageUrl(null)') is False
    assert _run_node_eval('app.isValidImageUrl("")') is False
    assert _run_node_eval('app.isValidImageUrl("not-a-valid-url")') is False
    assert _run_node_eval('app.isValidImageUrl("javascript:alert(1)")') is False

    markup_invalid = _run_node_eval(
        'app.renderCardImageMarkup({restaurant_name: "Jalsa", image_url: "invalid_path"})'
    )
    assert "rec-image-placeholder" in markup_invalid
    assert "<img" not in markup_invalid

    # Valid external/local URL includes onerror handler so broken loads fall back cleanly
    markup_valid = _run_node_eval(
        'app.renderCardImageMarkup({restaurant_name: "Jalsa", image_url: "https://example.com/jalsa.jpg"})'
    )
    assert '<img src="https://example.com/jalsa.jpg"' in markup_valid
    assert "window.handleCardImageError" in markup_valid
