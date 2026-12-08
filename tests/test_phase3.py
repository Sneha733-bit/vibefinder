"""Phase 3 tests: restaurant/review chunking, determinism, metadata, and stats."""

import json
from pathlib import Path

from app.services.chunker import (
    build_restaurant_profile_text,
    build_review_chunks_for_restaurant,
    generate_chunks_from_files,
    make_chunk_id,
    split_long_text,
)


def _sample_restaurant(rid: str = "rest_001", location: str | None = "Banashankari") -> dict:
    return {
        "restaurant_id": rid,
        "name": "Jalsa",
        "address": "942, 21st Main Road, Banashankari, Bangalore",
        "location": location,
        "canonical_url": "https://www.zomato.com/bangalore/jalsa-banashankari",
        "listed_in_city": location,
        "listed_in_type": "Buffet, Dine-out",
        "rest_type": "Casual Dining",
        "cuisines": "North Indian, Mughlai",
        "dish_liked": "Pasta, Dum Biryani",
        "approx_cost_raw": "800",
        "approx_cost_num": 800,
        "rate_raw": "4.1/5",
        "rate_num": 4.1,
        "votes": 775,
        "online_order": "Yes",
        "book_table": "Yes",
    }


def test_primary_restaurant_chunk_and_missing_metadata() -> None:
    """Profile chunk preserves available metadata and omits nonexistent fields cleanly."""
    rest = _sample_restaurant(location=None)
    rest["cuisines"] = None
    rest["approx_cost_raw"] = None
    rest["approx_cost_num"] = None
    rest["rate_raw"] = None
    rest["rate_num"] = None

    text = build_restaurant_profile_text(rest, {"positive": 2, "negative": 1})
    assert "Restaurant: Jalsa" in text
    assert "3 unique reviews" in text
    assert "Cuisines:" not in text
    assert "Approximate Cost" not in text


def test_deterministic_chunk_ids_and_branch_preservation() -> None:
    """Identical inputs produce identical chunk IDs; different branches produce distinct IDs."""
    id1 = make_chunk_id("branch_a", "restaurant_profile", 0, "Restaurant: Jalsa")
    id2 = make_chunk_id("branch_a", "restaurant_profile", 0, "Restaurant: Jalsa")
    id_other_branch = make_chunk_id("branch_b", "restaurant_profile", 0, "Restaurant: Jalsa")

    assert id1 == id2
    assert id1 != id_other_branch


def test_review_chunking_preserves_positive_negative_and_deduplicates() -> None:
    """Review chunker deduplicates identical reviews and keeps both positive and negative signals."""
    rest = _sample_restaurant()
    reviews = [
        {
            "review_id": "rev_pos_1",
            "restaurant_id": "rest_001",
            "rating_label": "Rated 4.5",
            "sentiment_hint": "positive",
            "review_text": "Very peaceful ambience and attentive staff for a family dinner.",
        },
        {
            "review_id": "rev_pos_dup",
            "restaurant_id": "rest_001",
            "rating_label": "Rated 4.5",
            "sentiment_hint": "positive",
            "review_text": "Very peaceful ambience and attentive staff for a family dinner.",
        },
        {
            "review_id": "rev_neg_1",
            "restaurant_id": "rest_001",
            "rating_label": "Rated 2.0",
            "sentiment_hint": "negative",
            "review_text": "Wait time was over 40 minutes on weekend evening and tables felt cramped.",
        },
        {
            "review_id": "rev_short",
            "restaurant_id": "rest_001",
            "rating_label": "Rated 4.0",
            "sentiment_hint": "positive",
            "review_text": "Nice!",
        },
    ]

    chunks = build_review_chunks_for_restaurant(rest, reviews, min_review_chars=20)
    assert len(chunks) >= 1
    combined_text = "\n".join(c["chunk_text"] for c in chunks)
    assert "peaceful ambience" in combined_text
    assert "Wait time was over 40 minutes" in combined_text
    assert "Nice!" not in combined_text
    all_rev_ids = [rid for c in chunks for rid in c["source_review_ids"]]
    assert "rev_pos_1" in all_rev_ids
    assert "rev_neg_1" in all_rev_ids
    assert "rev_pos_dup" not in all_rev_ids


def test_long_review_splitting_and_empty_reviews() -> None:
    """Long reviews split with overlap; empty review list returns no review chunks."""
    long_text = " ".join(["great food and cozy seating"] * 80)  # > 2000 chars
    parts = split_long_text(long_text, max_chars=500, overlap_chars=100, max_splits=4)
    assert len(parts) >= 2
    assert all(len(p) <= 500 for p in parts)

    rest = _sample_restaurant()
    assert build_review_chunks_for_restaurant(rest, []) == []


def test_generate_chunks_from_files_and_stats(tmp_path: Path) -> None:
    """End-to-end file streaming creates chunks.jsonl, chunk_stats.json, and chunking_report.md."""
    cleaned_dir = tmp_path / "cleaned"
    cleaned_dir.mkdir()
    chunks_dir = tmp_path / "chunks"

    r1 = _sample_restaurant("rest_a", "Banashankari")
    r2 = _sample_restaurant("rest_b", None)
    r2["name"] = "Silent Cafe"
    r2["cuisines"] = None
    r2["approx_cost_num"] = None
    r2["rate_num"] = None

    (cleaned_dir / "restaurants_cleaned.jsonl").write_text(
        json.dumps(r1) + "\n" + json.dumps(r2) + "\n",
        encoding="utf-8",
    )
    rev = {
        "review_id": "rev_1",
        "restaurant_id": "rest_a",
        "rating_label": "Rated 4.0",
        "sentiment_hint": "positive",
        "review_text": "Warm lighting and quiet seating, great for conversations.",
    }
    (cleaned_dir / "reviews_cleaned.jsonl").write_text(json.dumps(rev) + "\n", encoding="utf-8")

    stats = generate_chunks_from_files(
        restaurants_path=cleaned_dir / "restaurants_cleaned.jsonl",
        reviews_path=cleaned_dir / "reviews_cleaned.jsonl",
        output_dir=chunks_dir,
        num_buckets=4,
    )

    assert stats["total_restaurant_chunks"] == 2
    assert stats["total_review_chunks"] == 1
    assert stats["total_chunks"] == 3
    assert stats["restaurants_without_reviews"] == 1
    assert stats["chunks_with_missing_metadata"] == 1
    assert stats["min_chunk_length"] > 0
    assert stats["max_chunk_length"] >= stats["avg_chunk_length"] >= stats["min_chunk_length"]

    assert (chunks_dir / "chunks.jsonl").exists()
    assert (chunks_dir / "chunk_stats.json").exists()
    assert (chunks_dir / "chunking_report.md").exists()

    lines = (chunks_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    review_chunk = next(c for c in parsed if c["chunk_type"] == "review_evidence")
    assert review_chunk["restaurant_id"] == "rest_a"
    assert review_chunk["source_review_ids"] == ["rev_1"]
    assert review_chunk["sentiment_labels"] == ["positive"]
    assert review_chunk["sentiment_source"] == "dataset_review_rating"
