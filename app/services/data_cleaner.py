"""Offline data cleaning and preprocessing for VibeFinder (Phase 2).

Transforms raw Hugging Face records from `ManikaSaini/zomato-restaurant-recommendation`
(`train` split) into deduplicated restaurant records and separated review records
without fabricating missing values or altering review meaning.
"""

import ast
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

COLUMN_MAPPING: Dict[str, Any] = {
    "dataset_id": "ManikaSaini/zomato-restaurant-recommendation",
    "split": "train",
    "selected_columns": {
        "name": {"internal": "name", "role": "Restaurant display name & normalized identity"},
        "address": {"internal": "address", "role": "Branch-level street address & identity"},
        "url": {"internal": "canonical_url", "role": "Canonical Zomato URL (query params stripped)"},
        "location": {"internal": "location", "role": "Neighborhood/locality filter & display"},
        "listed_in(city)": {"internal": "listed_in_city", "role": "Merged listing city/zone list"},
        "listed_in(type)": {"internal": "listed_in_type", "role": "Merged dining/listing category list"},
        "rest_type": {"internal": "rest_type", "role": "Venue type (e.g., Casual Dining)"},
        "cuisines": {"internal": "cuisines", "role": "Cuisine list for filtering & profile"},
        "dish_liked": {"internal": "dish_liked", "role": "Popular dishes mentioned in dataset"},
        "approx_cost(for two people)": {
            "internal": ["approx_cost_raw", "approx_cost_num"],
            "role": "Approximate cost for two (raw string + parsed int)",
        },
        "rate": {
            "internal": ["rate_raw", "rate_num"],
            "role": "Overall rating (raw string + parsed float; NEW/- -> null)",
        },
        "votes": {"internal": "votes", "role": "Vote count (max across merged listings)"},
        "online_order": {"internal": "online_order", "role": "Online ordering availability flag"},
        "book_table": {"internal": "book_table", "role": "Table booking availability flag"},
        "reviews_list": {
            "internal": "reviews_cleaned.jsonl",
            "role": "Parsed into separated review records linked by restaurant_id",
        },
    },
    "ignored_columns": {
        "phone": "Sensitive/unnecessary contact field; excluded for privacy and non-relevance.",
        "menu_item": "Raw menu list mostly empty ('[]'); food signals covered by cuisines and dish_liked.",
    },
}

_RATE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*5")
_REVIEW_RATE_RE = re.compile(r"(\d+(?:\.\d+)?)")
_RATED_PREFIX_RE = re.compile(r"^RATED\s*[\r\n]+\s*", re.IGNORECASE)
_TUPLE_FALLBACK_RE = re.compile(
    r"\(\s*['\"](Rated\s*[^'\"]*)['\"]\s*,\s*['\"](.*?)['\"]\s*\)",
    re.DOTALL,
)


def normalize_whitespace(text: Optional[str]) -> Optional[str]:
    """Collapse repeated whitespace and strip ends; return None if empty."""
    if text is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return cleaned if cleaned else None


def canonicalize_url(url: Optional[str]) -> Optional[str]:
    """Strip Zomato tracking query parameters (?context=...) and fragments."""
    norm = normalize_whitespace(url)
    if not norm:
        return None
    parts = urlsplit(norm)
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def make_restaurant_id(
    name: str,
    address: Optional[str],
    canonical_url: Optional[str] = None,
    location: Optional[str] = None,
) -> str:
    """Create a deterministic 16-char ID preserving branch identity.

    Uses normalized (name, address) as primary key so distinct branches of the
    same chain at different addresses receive distinct IDs. Falls back to
    canonical_url or (name, location) only if address is missing.
    """
    norm_name = (normalize_whitespace(name) or "").lower()
    norm_addr = (normalize_whitespace(address) or "").lower()
    if norm_addr:
        key = f"{norm_name}|{norm_addr}"
    elif canonical_url:
        key = f"{norm_name}|{canonical_url.lower()}"
    else:
        norm_loc = (normalize_whitespace(location) or "").lower()
        key = f"{norm_name}|{norm_loc}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def parse_rate(rate_raw: Optional[str]) -> Tuple[Optional[str], Optional[float]]:
    """Parse rating strings like '4.1/5' into (raw, float); 'NEW'/'-' become (raw, None)."""
    raw = normalize_whitespace(rate_raw)
    if raw is None:
        return None, None
    match = _RATE_RE.search(raw)
    if not match:
        return raw, None
    val = float(match.group(1))
    if 0.0 <= val <= 5.0:
        return raw, val
    return raw, None


def parse_cost(cost_raw: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """Parse cost strings like '1,200' into (raw, int); invalid/empty become (raw, None)."""
    raw = normalize_whitespace(cost_raw)
    if raw is None:
        return None, None
    digits = raw.replace(",", "").strip()
    if digits.isdigit():
        val = int(digits)
        return (raw, val) if val > 0 else (raw, None)
    return raw, None


def normalize_review_text(text: Optional[str]) -> Optional[str]:
    """Strip Zomato 'RATED\\n' prefix and normalize whitespace while preserving meaning."""
    if text is None:
        return None
    cleaned = str(text).replace("\\n", "\n").replace("\\r", " ")
    cleaned = _RATED_PREFIX_RE.sub("", cleaned)
    return normalize_whitespace(cleaned)


def parse_review_rating(label: Optional[str]) -> Optional[float]:
    """Extract numeric rating from labels like 'Rated 4.0'."""
    if not label:
        return None
    match = _REVIEW_RATE_RE.search(str(label))
    if not match:
        return None
    val = float(match.group(1))
    return val if 0.0 <= val <= 5.0 else None


def sentiment_hint_from_rating(rating: Optional[float]) -> str:
    """Assign a simple rating-based sentiment bucket without altering review text."""
    if rating is None:
        return "unknown"
    if rating >= 4.0:
        return "positive"
    if rating >= 2.5:
        return "mixed"
    return "negative"


def parse_reviews(reviews_raw: Optional[str]) -> Tuple[List[Dict[str, Any]], bool]:
    """Safely parse `reviews_list` into normalized review dicts.

    Returns (parsed_reviews, used_fallback_or_malformed).
    """
    raw = normalize_whitespace(reviews_raw)
    if not raw or raw == "[]":
        return [], False

    malformed = False
    pairs: List[Tuple[str, str]] = []

    try:
        parsed = ast.literal_eval(reviews_raw)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pairs.append((str(item[0]), str(item[1])))
        else:
            malformed = True
    except (ValueError, SyntaxError):
        malformed = True
        for m in _TUPLE_FALLBACK_RE.finditer(str(reviews_raw)):
            pairs.append((m.group(1), m.group(2)))

    results: List[Dict[str, Any]] = []
    for label, body in pairs:
        norm_text = normalize_review_text(body)
        if not norm_text:
            continue
        rating = parse_review_rating(label)
        results.append(
            {
                "rating_label": normalize_whitespace(label),
                "review_rating": rating,
                "sentiment_hint": sentiment_hint_from_rating(rating),
                "review_text": norm_text,
            }
        )
    return results, malformed


def _merge_csv_tokens(existing: Optional[str], incoming: Optional[str]) -> Optional[str]:
    """Merge comma-separated metadata values while preserving order and uniqueness."""
    tokens: List[str] = []
    seen: set[str] = set()
    for source in (existing, incoming):
        if not source:
            continue
        for part in str(source).split(","):
            clean = normalize_whitespace(part)
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                tokens.append(clean)
    return ", ".join(tokens) if tokens else None


def clean_dataset_records(
    records: Iterable[Dict[str, Any]],
    output_dir: Path,
    dataset_id: str = "ManikaSaini/zomato-restaurant-recommendation",
    split: str = "train",
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Clean, deduplicate, and separate restaurant and review records to disk.

    Streams input records in a single pass, writes unique reviews incrementally to
    `reviews_cleaned.jsonl`, and writes deduplicated restaurants + reports.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    restaurants_path = output_dir / "restaurants_cleaned.jsonl"
    reviews_path = output_dir / "reviews_cleaned.jsonl"
    mapping_path = output_dir / "column_mapping.json"
    report_json_path = output_dir / "cleaning_report.json"
    report_md_path = output_dir / "cleaning_report.md"

    restaurants: Dict[str, Dict[str, Any]] = {}
    seen_review_keys: set[bytes] = set()

    total_rows = 0
    dropped_unusable = 0
    duplicate_restaurant_rows = 0
    malformed_review_rows = 0
    total_parsed_reviews = 0
    duplicate_reviews_skipped = 0
    written_reviews = 0
    sentiment_counts = {"positive": 0, "mixed": 0, "negative": 0, "unknown": 0}
    missing_after_clean = {
        "address": 0,
        "location": 0,
        "cuisines": 0,
        "dish_liked": 0,
        "approx_cost_num": 0,
        "rate_num": 0,
        "rest_type": 0,
        "reviews": 0,
    }

    with reviews_path.open("w", encoding="utf-8") as rev_fh:
        for row in records:
            total_rows += 1
            name = normalize_whitespace(row.get("name"))
            if not name:
                dropped_unusable += 1
                continue

            address = normalize_whitespace(row.get("address"))
            location = normalize_whitespace(row.get("location"))
            canonical_url = canonicalize_url(row.get("url"))
            restaurant_id = make_restaurant_id(name, address, canonical_url, location)

            rate_raw, rate_num = parse_rate(row.get("rate"))
            cost_raw, cost_num = parse_cost(row.get("approx_cost(for two people)"))
            votes_val = row.get("votes")
            votes = int(votes_val) if isinstance(votes_val, (int, float)) and votes_val >= 0 else None

            cuisines = _merge_csv_tokens(None, row.get("cuisines"))
            dish_liked = _merge_csv_tokens(None, row.get("dish_liked"))
            rest_type = _merge_csv_tokens(None, row.get("rest_type"))
            listed_city = _merge_csv_tokens(None, row.get("listed_in(city)"))
            listed_type = _merge_csv_tokens(None, row.get("listed_in(type)"))
            online_order = normalize_whitespace(row.get("online_order"))
            book_table = normalize_whitespace(row.get("book_table"))

            if restaurant_id in restaurants:
                duplicate_restaurant_rows += 1
                existing = restaurants[restaurant_id]
                existing["source_row_count"] += 1
                existing["listed_in_city"] = _merge_csv_tokens(existing["listed_in_city"], listed_city)
                existing["listed_in_type"] = _merge_csv_tokens(existing["listed_in_type"], listed_type)
                existing["cuisines"] = _merge_csv_tokens(existing["cuisines"], cuisines)
                existing["dish_liked"] = _merge_csv_tokens(existing["dish_liked"], dish_liked)
                existing["rest_type"] = _merge_csv_tokens(existing["rest_type"], rest_type)
                if existing["rate_num"] is None and rate_num is not None:
                    existing["rate_raw"] = rate_raw
                    existing["rate_num"] = rate_num
                if existing["approx_cost_num"] is None and cost_num is not None:
                    existing["approx_cost_raw"] = cost_raw
                    existing["approx_cost_num"] = cost_num
                if votes is not None and (existing["votes"] is None or votes > existing["votes"]):
                    existing["votes"] = votes
                if existing["canonical_url"] is None and canonical_url is not None:
                    existing["canonical_url"] = canonical_url
            else:
                restaurants[restaurant_id] = {
                    "restaurant_id": restaurant_id,
                    "name": name,
                    "address": address,
                    "location": location,
                    "canonical_url": canonical_url,
                    "listed_in_city": listed_city,
                    "listed_in_type": listed_type,
                    "rest_type": rest_type,
                    "cuisines": cuisines,
                    "dish_liked": dish_liked,
                    "approx_cost_raw": cost_raw,
                    "approx_cost_num": cost_num,
                    "rate_raw": rate_raw,
                    "rate_num": rate_num,
                    "votes": votes,
                    "online_order": online_order,
                    "book_table": book_table,
                    "review_count": 0,
                    "source_row_count": 1,
                }

            parsed_reviews, was_malformed = parse_reviews(row.get("reviews_list"))
            if was_malformed:
                malformed_review_rows += 1

            for rev in parsed_reviews:
                total_parsed_reviews += 1
                dedup_digest = hashlib.blake2b(
                    f"{restaurant_id}|{rev['review_text']}".encode("utf-8"),
                    digest_size=16,
                ).digest()
                if dedup_digest in seen_review_keys:
                    duplicate_reviews_skipped += 1
                    continue
                seen_review_keys.add(dedup_digest)
                review_id = dedup_digest.hex()[:16]
                record = {
                    "review_id": review_id,
                    "restaurant_id": restaurant_id,
                    "review_rating": rev["review_rating"],
                    "rating_label": rev["rating_label"],
                    "sentiment_hint": rev["sentiment_hint"],
                    "review_text": rev["review_text"],
                }
                rev_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                restaurants[restaurant_id]["review_count"] += 1
                sentiment_counts[rev["sentiment_hint"]] += 1
                written_reviews += 1

    with restaurants_path.open("w", encoding="utf-8") as rest_fh:
        for rest in restaurants.values():
            for field in ("address", "location", "cuisines", "dish_liked", "approx_cost_num", "rate_num", "rest_type"):
                if rest[field] is None:
                    missing_after_clean[field] += 1
            if rest["review_count"] == 0:
                missing_after_clean["reviews"] += 1
            rest_fh.write(json.dumps(rest, ensure_ascii=False) + "\n")

    mapping_path.write_text(json.dumps(COLUMN_MAPPING, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "dataset_id": dataset_id,
        "split": split,
        "revision": revision,
        "original_row_count": total_rows,
        "dropped_unusable_rows": dropped_unusable,
        "duplicate_restaurant_rows_merged": duplicate_restaurant_rows,
        "cleaned_restaurant_count": len(restaurants),
        "total_parsed_reviews": total_parsed_reviews,
        "duplicate_reviews_skipped": duplicate_reviews_skipped,
        "cleaned_review_count": written_reviews,
        "malformed_review_rows": malformed_review_rows,
        "review_sentiment_counts": sentiment_counts,
        "missing_fields_in_cleaned_restaurants": missing_after_clean,
        "output_files": {
            "restaurants": str(restaurants_path),
            "reviews": str(reviews_path),
            "column_mapping": str(mapping_path),
        },
    }
    report_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md_path.write_text(_render_cleaning_markdown(report), encoding="utf-8")
    return report


def _render_cleaning_markdown(report: Dict[str, Any]) -> str:
    """Render a human-readable Markdown summary of the Phase 2 cleaning run."""
    lines = [
        "# VibeFinder Phase 2 Cleaning Report",
        "",
        f"- **Dataset ID:** `{report['dataset_id']}`",
        f"- **Split:** `{report['split']}`",
        f"- **Revision:** `{report['revision'] or 'N/A'}`",
        f"- **Original Row Count:** `{report['original_row_count']}`",
        f"- **Dropped Unusable Rows:** `{report['dropped_unusable_rows']}`",
        f"- **Duplicate Listing Rows Merged:** `{report['duplicate_restaurant_rows_merged']}`",
        f"- **Cleaned Unique Restaurants (Branch-Aware):** `{report['cleaned_restaurant_count']}`",
        f"- **Total Parsed Reviews:** `{report['total_parsed_reviews']}`",
        f"- **Duplicate Reviews Skipped:** `{report['duplicate_reviews_skipped']}`",
        f"- **Cleaned Unique Reviews:** `{report['cleaned_review_count']}`",
        f"- **Malformed Review Rows Handled:** `{report['malformed_review_rows']}`",
        "",
        "## Review Sentiment Distribution (Rating-Based)",
        "",
    ]
    for bucket, count in report["review_sentiment_counts"].items():
        lines.append(f"- **{bucket}:** {count}")

    lines.extend(["", "## Missing Values in Cleaned Restaurants (Unfabricated)", ""])
    for field, count in report["missing_fields_in_cleaned_restaurants"].items():
        lines.append(f"- **{field}:** {count}")

    return "\n".join(lines) + "\n"
