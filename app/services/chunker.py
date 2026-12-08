"""Restaurant and customer-review chunking for VibeFinder (Phase 3).

Creates deterministic, restaurant-centric profile and review-evidence chunks
from Phase 2 cleaned artifacts while preserving restaurant/branch identity,
verified metadata, and both positive and negative review signals.
"""

import hashlib
import json
import logging
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Iterable, List, Optional
import zlib

logger = logging.getLogger(__name__)


def make_chunk_id(
    restaurant_id: str,
    chunk_type: str,
    seq_idx: int,
    chunk_text: str,
) -> str:
    """Generate a deterministic 16-char chunk ID."""
    payload = f"{restaurant_id}|{chunk_type}|{seq_idx}|{chunk_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def split_long_text(
    text: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
    max_splits: int = 4,
) -> List[str]:
    """Split a long review at word boundaries with controlled overlap."""
    if len(text) <= max_chars:
        return [text]

    parts: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len and len(parts) < max_splits:
        end = min(start + max_chars, text_len)
        if end < text_len:
            space_idx = text.rfind(" ", start + max_chars // 2, end)
            if space_idx > start:
                end = space_idx
        segment = text[start:end].strip()
        if segment:
            parts.append(segment)
        if end >= text_len:
            break
        start = max(end - overlap_chars, start + 1)
    return parts


def build_restaurant_profile_text(
    restaurant: Dict[str, Any],
    review_sentiment_counts: Optional[Dict[str, int]] = None,
) -> str:
    """Construct a factual, non-fabricated profile chunk for a restaurant."""
    parts: List[str] = [f"Restaurant: {restaurant['name']}"]

    if restaurant.get("location") or restaurant.get("listed_in_city"):
        loc_bits = [v for v in (restaurant.get("location"), restaurant.get("listed_in_city")) if v]
        parts.append(f"Location: {' | '.join(dict.fromkeys(loc_bits))}")
    if restaurant.get("address"):
        parts.append(f"Address: {restaurant['address']}")
    if restaurant.get("rest_type"):
        parts.append(f"Venue Type: {restaurant['rest_type']}")
    if restaurant.get("listed_in_type"):
        parts.append(f"Dining Categories: {restaurant['listed_in_type']}")
    if restaurant.get("cuisines"):
        parts.append(f"Cuisines: {restaurant['cuisines']}")
    if restaurant.get("dish_liked"):
        parts.append(f"Popular Dishes: {restaurant['dish_liked']}")
    if restaurant.get("approx_cost_raw"):
        parts.append(f"Approximate Cost for Two: {restaurant['approx_cost_raw']}")
    if restaurant.get("rate_raw"):
        votes = restaurant.get("votes")
        vote_str = f" ({votes} votes)" if votes is not None else ""
        parts.append(f"Rating: {restaurant['rate_raw']}{vote_str}")
    if restaurant.get("book_table"):
        parts.append(f"Table Booking: {restaurant['book_table']}")
    if restaurant.get("online_order"):
        parts.append(f"Online Order: {restaurant['online_order']}")

    if review_sentiment_counts and sum(review_sentiment_counts.values()) > 0:
        total_rev = sum(review_sentiment_counts.values())
        breakdown = ", ".join(
            f"{k}: {v}" for k, v in review_sentiment_counts.items() if v > 0
        )
        parts.append(f"Customer Review Coverage: {total_rev} unique reviews ({breakdown}).")
    else:
        parts.append("Customer Review Coverage: No customer reviews available in dataset.")

    return "\n".join(parts)


def _format_review_entry(review: Dict[str, Any], text_override: Optional[str] = None) -> str:
    """Format a single review entry preserving its dataset rating label."""
    label = review.get("rating_label") or "Unrated"
    body = text_override if text_override is not None else review["review_text"]
    return f"[{label}] {body}"


def build_review_chunks_for_restaurant(
    restaurant: Dict[str, Any],
    reviews: List[Dict[str, Any]],
    min_review_chars: int = 20,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
    max_chunks_per_restaurant: int = 6,
    dataset_id: str = "ManikaSaini/zomato-restaurant-recommendation",
    split: str = "train",
) -> List[Dict[str, Any]]:
    """Group and select sentiment-diverse review chunks for a single restaurant."""
    # Deduplicate and filter short reviews
    seen_texts: set[str] = set()
    by_sentiment: Dict[str, List[Dict[str, Any]]] = {
        "positive": [],
        "negative": [],
        "mixed": [],
        "unknown": [],
    }
    for rev in reviews:
        text = (rev.get("review_text") or "").strip()
        if len(text) < min_review_chars:
            continue
        if text in seen_texts:
            continue
        seen_texts.add(text)
        bucket = rev.get("sentiment_hint") or "unknown"
        if bucket not in by_sentiment:
            bucket = "unknown"
        by_sentiment[bucket].append(rev)

    # Interleave across sentiment buckets so positive, negative, and mixed signals are balanced
    ordered_reviews: List[Dict[str, Any]] = []
    bucket_order = ("positive", "negative", "mixed", "unknown")
    idx = 0
    while True:
        added_any = False
        for b in bucket_order:
            if idx < len(by_sentiment[b]):
                ordered_reviews.append(by_sentiment[b][idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    if not ordered_reviews:
        return []

    windows: List[Dict[str, Any]] = []
    cur_lines: List[str] = []
    cur_ids: List[str] = []
    cur_sentiments: List[str] = []
    cur_len = 0

    def _flush_window() -> None:
        nonlocal cur_lines, cur_ids, cur_sentiments, cur_len
        if cur_lines:
            windows.append(
                {
                    "text": "\n".join(cur_lines),
                    "review_ids": list(cur_ids),
                    "sentiments": list(dict.fromkeys(cur_sentiments)),
                }
            )
            cur_lines = []
            cur_ids = []
            cur_sentiments = []
            cur_len = 0

    for rev in ordered_reviews:
        if len(windows) >= max_chunks_per_restaurant:
            break
        body = rev["review_text"].strip()
        rid = rev["review_id"]
        sent = rev.get("sentiment_hint") or "unknown"

        if len(body) > max_chunk_chars:
            _flush_window()
            for part in split_long_text(body, max_chars=max_chunk_chars, overlap_chars=overlap_chars):
                if len(windows) >= max_chunks_per_restaurant:
                    break
                windows.append(
                    {
                        "text": _format_review_entry(rev, text_override=part),
                        "review_ids": [rid],
                        "sentiments": [sent],
                    }
                )
            continue

        entry = _format_review_entry(rev)
        projected = cur_len + len(entry) + (1 if cur_lines else 0)
        if cur_lines and projected > max_chunk_chars:
            _flush_window()
            if len(windows) >= max_chunks_per_restaurant:
                break

        cur_lines.append(entry)
        cur_ids.append(rid)
        cur_sentiments.append(sent)
        cur_len += len(entry) + (1 if len(cur_lines) > 1 else 0)

    _flush_window()
    windows = windows[:max_chunks_per_restaurant]

    chunks: List[Dict[str, Any]] = []
    for seq_idx, win in enumerate(windows):
        chunk_text = f"Restaurant: {restaurant['name']}\nCustomer Reviews:\n{win['text']}"
        chunks.append(
            _build_chunk_record(
                restaurant=restaurant,
                chunk_type="review_evidence",
                seq_idx=seq_idx,
                chunk_text=chunk_text,
                source_review_ids=win["review_ids"],
                sentiment_labels=win["sentiments"],
                dataset_id=dataset_id,
                split=split,
            )
        )
    return chunks


def _build_chunk_record(
    restaurant: Dict[str, Any],
    chunk_type: str,
    seq_idx: int,
    chunk_text: str,
    source_review_ids: List[str],
    sentiment_labels: List[str],
    dataset_id: str,
    split: str,
) -> Dict[str, Any]:
    """Assemble a standardized chunk dictionary with verified metadata only."""
    rid = restaurant["restaurant_id"]
    return {
        "chunk_id": make_chunk_id(rid, chunk_type, seq_idx, chunk_text),
        "restaurant_id": rid,
        "chunk_type": chunk_type,
        "restaurant_name": restaurant["name"],
        "source_review_ids": source_review_ids,
        "location": restaurant.get("location"),
        "cuisine": restaurant.get("cuisines"),
        "cost": restaurant.get("approx_cost_num"),
        "rating": restaurant.get("rate_num"),
        "sentiment_labels": sentiment_labels,
        "sentiment_source": "dataset_review_rating" if sentiment_labels else None,
        "source_info": {
            "dataset_id": dataset_id,
            "split": split,
            "canonical_url": restaurant.get("canonical_url"),
        },
        "chunk_text": chunk_text,
    }


def _bucket_for_id(restaurant_id: str, num_buckets: int) -> int:
    """Deterministic partition index for bounded-memory streaming."""
    return zlib.crc32(restaurant_id.encode("utf-8")) % num_buckets


def generate_chunks_from_files(
    restaurants_path: Path,
    reviews_path: Path,
    output_dir: Path,
    min_review_chars: int = 20,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
    max_chunks_per_restaurant: int = 6,
    num_buckets: int = 16,
    dataset_id: str = "ManikaSaini/zomato-restaurant-recommendation",
    split: str = "train",
) -> Dict[str, Any]:
    """Stream cleaned restaurants & reviews into chunk artifacts with low RAM usage."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = output_dir / "chunks.jsonl"
    stats_json_path = output_dir / "chunk_stats.json"
    report_md_path = output_dir / "chunking_report.md"

    restaurants_by_bucket: List[List[Dict[str, Any]]] = [[] for _ in range(num_buckets)]
    total_restaurants = 0
    with restaurants_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rest = json.loads(line)
            restaurants_by_bucket[_bucket_for_id(rest["restaurant_id"], num_buckets)].append(rest)
            total_restaurants += 1

    tmp_dir = Path(tempfile.mkdtemp(prefix="vibefinder_chunk_buckets_"))
    try:
        bucket_files = [tmp_dir / f"bucket_{i}.jsonl" for i in range(num_buckets)]
        bucket_handles = [p.open("w", encoding="utf-8") for p in bucket_files]
        try:
            if reviews_path.exists():
                with reviews_path.open("r", encoding="utf-8") as rev_fh:
                    for line in rev_fh:
                        if not line.strip():
                            continue
                        rev = json.loads(line)
                        b_idx = _bucket_for_id(rev["restaurant_id"], num_buckets)
                        bucket_handles[b_idx].write(line)
        finally:
            for h in bucket_handles:
                h.close()

        restaurant_chunks_count = 0
        review_chunks_count = 0
        restaurants_without_reviews = 0
        chunks_with_missing_metadata = 0
        min_len: Optional[int] = None
        max_len = 0
        total_len = 0

        with chunks_path.open("w", encoding="utf-8") as out_fh:
            for b_idx in range(num_buckets):
                reviews_map: Dict[str, List[Dict[str, Any]]] = {}
                with bucket_files[b_idx].open("r", encoding="utf-8") as b_fh:
                    for line in b_fh:
                        if not line.strip():
                            continue
                        rev = json.loads(line)
                        reviews_map.setdefault(rev["restaurant_id"], []).append(rev)

                for rest in restaurants_by_bucket[b_idx]:
                    rid = rest["restaurant_id"]
                    rest_reviews = reviews_map.get(rid, [])
                    sent_counts = {"positive": 0, "mixed": 0, "negative": 0, "unknown": 0}
                    for r in rest_reviews:
                        b = r.get("sentiment_hint") or "unknown"
                        sent_counts[b if b in sent_counts else "unknown"] += 1

                    if not rest_reviews:
                        restaurants_without_reviews += 1

                    profile_text = build_restaurant_profile_text(rest, sent_counts)
                    profile_chunk = _build_chunk_record(
                        restaurant=rest,
                        chunk_type="restaurant_profile",
                        seq_idx=0,
                        chunk_text=profile_text,
                        source_review_ids=[],
                        sentiment_labels=[],
                        dataset_id=dataset_id,
                        split=split,
                    )
                    rev_chunks = build_review_chunks_for_restaurant(
                        restaurant=rest,
                        reviews=rest_reviews,
                        min_review_chars=min_review_chars,
                        max_chunk_chars=max_chunk_chars,
                        overlap_chars=overlap_chars,
                        max_chunks_per_restaurant=max_chunks_per_restaurant,
                        dataset_id=dataset_id,
                        split=split,
                    )

                    for ch in [profile_chunk, *rev_chunks]:
                        out_fh.write(json.dumps(ch, ensure_ascii=False) + "\n")
                        clen = len(ch["chunk_text"])
                        total_len += clen
                        min_len = clen if min_len is None else min(min_len, clen)
                        max_len = max(max_len, clen)
                        if any(ch.get(k) is None for k in ("location", "cuisine", "cost", "rating")):
                            chunks_with_missing_metadata += 1
                        if ch["chunk_type"] == "restaurant_profile":
                            restaurant_chunks_count += 1
                        else:
                            review_chunks_count += 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total_chunks = restaurant_chunks_count + review_chunks_count
    avg_len = round(total_len / total_chunks, 2) if total_chunks > 0 else 0.0

    stats = {
        "dataset_id": dataset_id,
        "split": split,
        "chunking_config": {
            "min_review_chars": min_review_chars,
            "max_chunk_chars": max_chunk_chars,
            "overlap_chars": overlap_chars,
            "max_chunks_per_restaurant": max_chunks_per_restaurant,
        },
        "total_restaurants": total_restaurants,
        "total_restaurant_chunks": restaurant_chunks_count,
        "total_review_chunks": review_chunks_count,
        "total_chunks": total_chunks,
        "avg_chunk_length": avg_len,
        "min_chunk_length": min_len or 0,
        "max_chunk_length": max_len,
        "restaurants_without_reviews": restaurants_without_reviews,
        "chunks_with_missing_metadata": chunks_with_missing_metadata,
        "output_file": str(chunks_path),
    }
    stats_json_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md_path.write_text(_render_chunking_markdown(stats), encoding="utf-8")
    return stats


def _render_chunking_markdown(stats: Dict[str, Any]) -> str:
    """Render a readable Markdown report for Phase 3 chunking."""
    cfg = stats["chunking_config"]
    lines = [
        "# VibeFinder Phase 3 Chunking Report",
        "",
        f"- **Dataset ID:** `{stats['dataset_id']}`",
        f"- **Split:** `{stats['split']}`",
        f"- **Total Restaurants:** `{stats['total_restaurants']}`",
        f"- **Total Restaurant Profile Chunks:** `{stats['total_restaurant_chunks']}`",
        f"- **Total Review Evidence Chunks:** `{stats['total_review_chunks']}`",
        f"- **Total Chunks:** `{stats['total_chunks']}`",
        f"- **Average Chunk Length (chars):** `{stats['avg_chunk_length']}`",
        f"- **Minimum Chunk Length (chars):** `{stats['min_chunk_length']}`",
        f"- **Maximum Chunk Length (chars):** `{stats['max_chunk_length']}`",
        f"- **Restaurants Without Reviews:** `{stats['restaurants_without_reviews']}`",
        f"- **Chunks With Partial Missing Metadata:** `{stats['chunks_with_missing_metadata']}`",
        "",
        "## Chunking Configuration",
        "",
        f"- `min_review_chars`: {cfg['min_review_chars']}",
        f"- `max_chunk_chars`: {cfg['max_chunk_chars']}",
        f"- `overlap_chars`: {cfg['overlap_chars']}",
        f"- `max_chunks_per_restaurant`: {cfg['max_chunks_per_restaurant']}",
    ]
    return "\n".join(lines) + "\n"
