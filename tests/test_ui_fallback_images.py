"""Tests for out-of-domain fallback UI, cuisine-aware image fallbacks, and URL validation."""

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
    assert "No verified restaurant photo in dataset" not in html
    for label in ("Birthday Dinner", "Family Lunch", "Romantic Date", "Friends Meetup"):
        assert label in html
    assert "Return to Restaurant Discovery" in html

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


def test_missing_image_uses_cuisine_specific_fallback_never_old_text() -> None:
    """Missing image renders cuisine/category-specific fallback image and never the old error text."""
    cafe_markup = _run_node_eval('app.renderCardImageMarkup({restaurant_name: "Bean Spot", cuisine: "Cafe, Bakery"})')
    assert "/static/assets/friends-cafe.jpg" in cafe_markup
    assert "Cafe &amp; Bakery Vibe" in cafe_markup
    assert "No verified restaurant photo in dataset" not in cafe_markup

    italian_markup = _run_node_eval('app.renderCardImageMarkup({restaurant_name: "Trattoria", cuisine: "Italian, Continental"})')
    assert "/static/assets/romantic-dinner.jpg" in italian_markup
    assert "Continental &amp; Fine Dining" in italian_markup

    indian_markup = _run_node_eval('app.renderCardImageMarkup({restaurant_name: "Jalsa", cuisine: "North Indian, Mughlai"})')
    assert "/static/assets/family-dining.jpg" in indian_markup
    assert "Dining &amp; Cuisine Vibe" in indian_markup

    generic_markup = _run_node_eval('app.renderCardImageMarkup({restaurant_name: "Mystery", cuisine: null})')
    assert "/static/assets/hero-dining.jpg" in generic_markup
    assert "Curated Dining Ambiance" in generic_markup


def test_invalid_and_valid_image_url_handling() -> None:
    """Invalid URLs fall back cleanly; valid URLs include onerror fallback handler."""
    assert _run_node_eval('app.isValidImageUrl(null)') is False
    assert _run_node_eval('app.isValidImageUrl("")') is False
    assert _run_node_eval('app.isValidImageUrl("not-a-valid-url")') is False
    assert _run_node_eval('app.isValidImageUrl("javascript:alert(1)")') is False

    markup_invalid = _run_node_eval(
        'app.renderCardImageMarkup({restaurant_name: "Jalsa", cuisine: "North Indian", image_url: "invalid_path"})'
    )
    assert "/static/assets/family-dining.jpg" in markup_invalid
    assert "rec-fallback-img" in markup_invalid

    markup_valid = _run_node_eval(
        'app.renderCardImageMarkup({restaurant_name: "Jalsa", cuisine: "North Indian", image_url: "https://example.com/jalsa.jpg"})'
    )
    assert '<img src="https://example.com/jalsa.jpg"' in markup_valid
    assert "window.handleCardImageError" in markup_valid
