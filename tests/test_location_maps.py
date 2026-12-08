"""Tests for restaurant location enrichment, Haversine distance, and Google Maps URLs."""

import json
from pathlib import Path
import sqlite3
import subprocess

from app.api.recommend import enrich_locations_from_sqlite
from app.models.recommendation import (
    HiddenGemCandidate,
    RecommendationResponse,
    RestaurantRecommendation,
    VibeDNACard,
    VibeRescueAlternative,
    VibeRescueResponse,
)

APP_JS_PATH = Path(__file__).resolve().parent.parent / "frontend" / "app.js"


def _run_node_eval(js_expr: str):
    script = f"const app = require({json.dumps(str(APP_JS_PATH))}); console.log(JSON.stringify({js_expr}));"
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_sqlite_enriches_full_address_without_fabricating_coords(tmp_path: Path) -> None:
    """Backend enriches address and listed_in_city from SQLite while keeping coords None."""
    db_path = tmp_path / "loc_test.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE restaurants (
            restaurant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            address TEXT,
            location TEXT,
            listed_in_city TEXT
        );
        INSERT INTO restaurants VALUES
          ('r_full', 'Jalsa', '942, 21st Main Road, Banashankari, Bangalore', 'Banashankari', 'Banashankari, Jayanagar'),
          ('r_loc', 'Corner Cafe', NULL, 'Indiranagar', 'Indiranagar'),
          ('r_none', 'Mystery Spot', NULL, NULL, NULL);
        """
    )
    conn.commit()
    conn.close()

    resp = RecommendationResponse(
        status="ok",
        user_query="dinner",
        recommendations=[
            RestaurantRecommendation(
                restaurant_id="r_full",
                restaurant_name="Jalsa",
                location="Banashankari",
                match_reason="Fits",
                positive_evidence="Good",
                occasion_suitability="Unknown",
                evidence_confidence="medium",
                vibe_dna=VibeDNACard(
                    restaurant_name="Jalsa",
                    positive_evidence_summary="Good",
                    occasion_compatibility="Unknown",
                    evidence_confidence="medium",
                ),
            ),
            RestaurantRecommendation(
                restaurant_id="r_loc",
                restaurant_name="Corner Cafe",
                match_reason="Fits",
                positive_evidence="Good",
                occasion_suitability="Unknown",
                evidence_confidence="low",
            ),
        ],
        hidden_gem=HiddenGemCandidate(
            restaurant_id="r_none",
            restaurant_name="Mystery Spot",
            review_count=3,
            best_similarity=0.5,
            qualification_reason="Test",
            limited_evidence_note="Limited",
        ),
        vibe_rescue=VibeRescueResponse(
            triggered=True,
            reason="Test",
            alternatives=[
                VibeRescueAlternative(
                    restaurant_id="r_full",
                    restaurant_name="Jalsa",
                    best_similarity=0.3,
                    mismatch_explanation="Partial",
                )
            ],
        ),
    )

    enriched = enrich_locations_from_sqlite(resp, db_path)
    full_rec = enriched.recommendations[0]
    assert full_rec.address == "942, 21st Main Road, Banashankari, Bangalore"
    assert full_rec.listed_in_city == "Banashankari, Jayanagar"
    assert full_rec.latitude is None
    assert full_rec.longitude is None
    assert full_rec.vibe_dna.address == "942, 21st Main Road, Banashankari, Bangalore"

    loc_rec = enriched.recommendations[1]
    assert loc_rec.address is None
    assert loc_rec.location == "Indiranagar"

    assert enriched.hidden_gem.address is None
    assert enriched.hidden_gem.location is None
    assert enriched.vibe_rescue.alternatives[0].address == "942, 21st Main Road, Banashankari, Bangalore"


def test_frontend_location_display_cases() -> None:
    """Tests full address, locality-only, and missing location formatting in frontend/app.js."""
    assert (
        _run_node_eval(
            'app.formatLocationDisplay({address: "942, 21st Main Road, Bangalore", location: "Banashankari"})'
        )
        == "942, 21st Main Road, Bangalore"
    )
    assert (
        _run_node_eval('app.formatLocationDisplay({address: null, location: "Banashankari"})')
        == "Locality: Banashankari"
    )
    assert (
        _run_node_eval('app.formatLocationDisplay({address: null, location: null})')
        == "Location unavailable"
    )


def test_frontend_distance_and_permission_denied_cases() -> None:
    """Tests missing restaurant coords, denied user permission, and valid Haversine distance."""
    # Restaurant without coordinates -> Distance unavailable even with userCoords
    assert (
        _run_node_eval(
            'app.formatDistanceDisplay({latitude: null, longitude: null}, {lat: 12.9716, lng: 77.5946})'
        )
        == "Distance unavailable"
    )
    # Browser location permission denied (userCoords = null) -> Distance unavailable
    assert (
        _run_node_eval(
            'app.formatDistanceDisplay({latitude: 12.9352, longitude: 77.6245}, null)'
        )
        == "Distance unavailable"
    )
    # Valid mocked coordinates -> Approximate straight-line distance (~5.1 km between MG Road & Koramangala)
    dist_label = _run_node_eval(
        'app.formatDistanceDisplay({latitude: 12.9352, longitude: 77.6245}, {lat: 12.9716, lng: 77.5946})'
    )
    assert dist_label.startswith("Approximate distance: ")
    assert dist_label.endswith(" km")
    km_val = float(dist_label.replace("Approximate distance: ", "").replace(" km", ""))
    assert 4.0 <= km_val <= 6.5


def test_google_maps_link_generation() -> None:
    """Tests standard Google Maps search and directions URLs without API key or Place ID."""
    search_url = _run_node_eval(
        'app.buildGoogleMapsUrl({restaurant_name: "Jalsa", address: "942, 21st Main Road, Banashankari, Bangalore"})'
    )
    assert search_url.startswith("https://www.google.com/maps/search/?api=1&query=")
    assert "Jalsa" in search_url
    assert "Banashankari" in search_url

    # Permission denied -> no directions URL
    assert (
        _run_node_eval(
            'app.buildGoogleMapsDirectionsUrl({restaurant_name: "Jalsa", address: "Banashankari"}, null)'
        )
        is None
    )

    # User location granted -> directions URL uses user's coords as origin
    dirs_url = _run_node_eval(
        'app.buildGoogleMapsDirectionsUrl({restaurant_name: "Jalsa", address: "942, Banashankari"}, {lat: 12.9716, lng: 77.5946})'
    )
    assert dirs_url.startswith("https://www.google.com/maps/dir/?api=1&origin=12.9716%2C77.5946&destination=")
    assert "Jalsa" in dirs_url
