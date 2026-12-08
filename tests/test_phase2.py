"""Phase 2 tests: cleaning, deduplication, branch identity, review separation, and artifacts."""

import json
from pathlib import Path

from app.services.data_cleaner import (
    clean_dataset_records,
    make_restaurant_id,
    normalize_review_text,
    parse_cost,
    parse_rate,
    parse_reviews,
)


def test_missing_and_malformed_metadata_never_fabricated() -> None:
    """Missing/invalid ratings and costs become None without fabrication."""
    assert parse_rate("4.1/5") == ("4.1/5", 4.1)
    assert parse_rate("NEW") == ("NEW", None)
    assert parse_rate("-") == ("-", None)
    assert parse_rate(None) == (None, None)

    assert parse_cost("1,200") == ("1,200", 1200)
    assert parse_cost("invalid") == ("invalid", None)
    assert parse_cost("") == (None, None)


def test_stable_ids_and_branch_separation() -> None:
    """Same branch is deterministic across casing/whitespace; different branches stay distinct."""
    id_a1 = make_restaurant_id("Jalsa", "942, 21st Main Road, Banashankari, Bangalore")
    id_a2 = make_restaurant_id("  jalsa ", "942,  21st Main Road, Banashankari,  Bangalore ")
    id_branch_b = make_restaurant_id("Jalsa", "12, MG Road, Indiranagar, Bangalore")

    assert id_a1 == id_a2
    assert id_a1 != id_branch_b


def test_review_cleaning_preserves_meaning_and_handles_empty() -> None:
    """Review normalization strips RATED prefix while keeping original positive/negative meaning."""
    cleaned = normalize_review_text("RATED\\n  Food was great, but the hall was very noisy!")
    assert cleaned == "Food was great, but the hall was very noisy!"

    parsed_empty, malformed_empty = parse_reviews("[]")
    assert parsed_empty == []
    assert malformed_empty is False

    raw_reviews = "[('Rated 4.0', 'RATED\\n  Peaceful ambience and great pasta.'), ('Rated 1.5', 'RATED\\n  Too crowded and slow service.')]"
    parsed, malformed = parse_reviews(raw_reviews)
    assert malformed is False
    assert len(parsed) == 2
    assert parsed[0]["sentiment_hint"] == "positive"
    assert parsed[0]["review_text"] == "Peaceful ambience and great pasta."
    assert parsed[1]["sentiment_hint"] == "negative"
    assert parsed[1]["review_text"] == "Too crowded and slow service."


def test_clean_dataset_records_dedup_separation_and_artifacts(tmp_path: Path) -> None:
    """Cleaning merges duplicate listings, separates branches & reviews, and writes 5 artifacts."""
    rows = [
        # Listing 1 for Jalsa Banashankari (Buffet)
        {
            "name": "Jalsa",
            "address": "942, 21st Main Road, Banashankari, Bangalore",
            "location": "Banashankari",
            "url": "https://www.zomato.com/bangalore/jalsa-banashankari?context=abc",
            "listed_in(city)": "Banashankari",
            "listed_in(type)": "Buffet",
            "rest_type": "Casual Dining",
            "cuisines": "North Indian, Mughlai",
            "dish_liked": "Pasta, Dum Biryani",
            "approx_cost(for two people)": "800",
            "rate": "4.1/5",
            "votes": 700,
            "online_order": "Yes",
            "book_table": "Yes",
            "phone": "080 111111",
            "reviews_list": "[('Rated 4.0', 'RATED\\n  Lovely quiet corners for family dinner.')]",
        },
        # Duplicate listing for Jalsa Banashankari (Dine-out) with same review + 1 new negative review
        {
            "name": "Jalsa",
            "address": "942, 21st Main Road, Banashankari, Bangalore",
            "location": "Banashankari",
            "url": "https://www.zomato.com/bangalore/jalsa-banashankari?context=xyz",
            "listed_in(city)": "Banashankari",
            "listed_in(type)": "Dine-out",
            "rest_type": "Casual Dining",
            "cuisines": "North Indian, Chinese",
            "dish_liked": None,
            "approx_cost(for two people)": "800",
            "rate": "4.1/5",
            "votes": 775,
            "online_order": "Yes",
            "book_table": "Yes",
            "phone": "080 111111",
            "reviews_list": "[('Rated 4.0', 'RATED\\n  Lovely quiet corners for family dinner.'), ('Rated 2.0', 'RATED\\n  Wait time was 45 minutes on Sunday.')]",
        },
        # Different branch of Jalsa (MG Road) -> must NOT be merged
        {
            "name": "Jalsa",
            "address": "55, MG Road, Bangalore",
            "location": "MG Road",
            "url": "https://www.zomato.com/bangalore/jalsa-mg-road?context=123",
            "listed_in(city)": "MG Road",
            "listed_in(type)": "Dine-out",
            "rest_type": "Casual Dining",
            "cuisines": "North Indian",
            "dish_liked": None,
            "approx_cost(for two people)": None,
            "rate": "NEW",
            "votes": 10,
            "online_order": "No",
            "book_table": "No",
            "phone": None,
            "reviews_list": "[]",
        },
        # Unusable row without name -> dropped
        {
            "name": "   ",
            "address": "Nowhere",
            "reviews_list": "[]",
        },
    ]

    out_dir = tmp_path / "cleaned"
    report = clean_dataset_records(rows, output_dir=out_dir)

    assert report["original_row_count"] == 4
    assert report["dropped_unusable_rows"] == 1
    assert report["duplicate_restaurant_rows_merged"] == 1
    assert report["cleaned_restaurant_count"] == 2
    assert report["cleaned_review_count"] == 2
    assert report["duplicate_reviews_skipped"] == 1

    # Verify all 5 output files exist
    expected_files = [
        "restaurants_cleaned.jsonl",
        "reviews_cleaned.jsonl",
        "cleaning_report.json",
        "cleaning_report.md",
        "column_mapping.json",
    ]
    for fname in expected_files:
        assert (out_dir / fname).exists()

    restaurants = [
        json.loads(line)
        for line in (out_dir / "restaurants_cleaned.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(restaurants) == 2
    banashankari = next(r for r in restaurants if r["location"] == "Banashankari")
    mg_road = next(r for r in restaurants if r["location"] == "MG Road")

    assert banashankari["votes"] == 775
    assert banashankari["listed_in_type"] == "Buffet, Dine-out"
    assert banashankari["review_count"] == 2
    assert "phone" not in banashankari

    assert mg_road["rate_raw"] == "NEW"
    assert mg_road["rate_num"] is None
    assert mg_road["approx_cost_num"] is None
    assert mg_road["review_count"] == 0

    reviews = [
        json.loads(line)
        for line in (out_dir / "reviews_cleaned.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(reviews) == 2
    assert all(r["restaurant_id"] == banashankari["restaurant_id"] for r in reviews)
