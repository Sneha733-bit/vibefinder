"""Strict location intent extraction and geographic isolation helpers."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

_MULTILINGUAL_LOCATION_ALIASES: Tuple[Tuple[str, str], ...] = (
    # Kannada
    ("ಊಟಿ", "Ooty"),
    ("ಮೈಸೂರು", "Mysore"),
    ("ಬೆಂಗಳೂರು", "Bengaluru"),
    ("ಇಂದಿರಾನಗರ", "Indiranagar"),
    ("ಕೋರಮಂಗಲ", "Koramangala"),
    ("ಜಯನಗರ", "Jayanagar"),
    ("ಮಲ್ಲೇಶ್ವರಂ", "Malleshwaram"),
    ("ವೈಟ್‌ಫೀಲ್ಡ್", "Whitefield"),
    # Hindi
    ("ऊटी", "Ooty"),
    ("मैसूर", "Mysore"),
    ("बेंगलुरु", "Bengaluru"),
    ("बैंगलोर", "Bengaluru"),
    ("इंदिरानगर", "Indiranagar"),
    ("कोरमंगला", "Koramangala"),
    # Tamil
    ("ஊட்டி", "Ooty"),
    ("மைசூர்", "Mysore"),
    ("பெங்களூரு", "Bengaluru"),
    ("பெங்களூர்", "Bengaluru"),
    ("இந்திரா நகர்", "Indiranagar"),
    # Telugu
    ("ఊటీ", "Ooty"),
    ("మైసూరు", "Mysore"),
    ("బెంగళూరు", "Bengaluru"),
)

_CITY_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "bengaluru": ("bengaluru", "bangalore"),
    "bangalore": ("bengaluru", "bangalore"),
    "mysore": ("mysore", "mysuru"),
    "mysuru": ("mysore", "mysuru"),
}

_NON_LOCATION_WORDS = {
    "a",
    "an",
    "the",
    "my",
    "our",
    "your",
    "this",
    "that",
    "good",
    "best",
    "nice",
    "great",
    "top",
    "budget",
    "cheap",
    "affordable",
    "quiet",
    "peaceful",
    "romantic",
    "cozy",
    "lively",
    "birthday",
    "anniversary",
    "family",
    "friends",
    "date",
    "casual",
    "business",
    "weekend",
    "morning",
    "afternoon",
    "evening",
    "night",
    "dinner",
    "lunch",
    "breakfast",
    "food",
    "restaurant",
    "restaurants",
    "hotel",
    "hotels",
    "cafe",
    "cafes",
    "place",
    "places",
    "area",
    "city",
    "town",
    "locality",
    "english",
    "kannada",
    "hindi",
    "tamil",
    "telugu",
    "malayalam",
    "marathi",
    "bengali",
}

_TRAILING_NOISE_RE = re.compile(
    r"\b(?:restaurant|restaurants|hotel|hotels|cafe|cafes|place|places|area|city|town|locality|food|dining)\b.*$",
    re.IGNORECASE,
)


def normalize_city_alias(location: Optional[str]) -> Optional[str]:
    """Normalize whitespace, capitalization, and 'city'/'town' suffixes."""
    if not location or not str(location).strip():
        return None
    cleaned = re.sub(r"\s+", " ", str(location)).strip(" .,'-")
    cleaned = re.sub(r"\s+(?:city|town)$", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in ("bengaluru", "bangalore"):
        return "Bangalore"
    if low in ("mysuru", "mysore"):
        return "Mysore"
    return cleaned

_PREP_LOCATION_RE = re.compile(
    r"\b(?:in|at|near|around|from)\s+(?:the\s+)?([A-Za-z][A-Za-z\s.'-]{1,34}?)(?=\s+(?:for|with|under|below|above|having|serving|that|which|on|and|or)\b|[?!.,;]|$)",
    re.IGNORECASE,
)


def extract_location_intent(
    query: str,
    explicit_location: Optional[str] = None,
    translated_query: Optional[str] = None,
) -> Optional[str]:
    """Extract an explicitly requested city, town, or locality from user input."""
    if explicit_location and str(explicit_location).strip():
        return normalize_city_alias(explicit_location)

    raw_text = f"{query or ''} {translated_query or ''}".strip()
    if not raw_text:
        return None

    for token, canonical in _MULTILINGUAL_LOCATION_ALIASES:
        if token in raw_text:
            return normalize_city_alias(canonical)

    for candidate_text in (query or "", translated_query or ""):
        for match in _PREP_LOCATION_RE.finditer(candidate_text):
            raw_loc = match.group(1).strip(" .,'-")
            raw_loc = _TRAILING_NOISE_RE.sub("", raw_loc).strip(" .,'-")
            if not raw_loc:
                continue
            words = [w for w in raw_loc.split() if w.lower() not in _NON_LOCATION_WORDS]
            if not words:
                continue
            cleaned = " ".join(words)
            if len(cleaned) >= 3:
                return normalize_city_alias(cleaned)
    return None


def _normalize_loc_text(value: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9\s]+", " ", (value or "").lower()).strip()


_BENGALURU_LOCALITIES_CACHE: Optional[Set[str]] = None


def _get_bengaluru_localities(db_path: Path = Path("data/processed/vibefinder.db")) -> Set[str]:
    """Load verified Bengaluru locality names from SQLite in read-only mode (cached once)."""
    global _BENGALURU_LOCALITIES_CACHE
    if _BENGALURU_LOCALITIES_CACHE is not None:
        return _BENGALURU_LOCALITIES_CACHE
    localities: Set[str] = set()
    if db_path.exists():
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
            try:
                rows = conn.execute(
                    "SELECT DISTINCT LOWER(location) FROM restaurants "
                    "WHERE location IS NOT NULL AND ("
                    "LOWER(address) LIKE '%bangalore%' OR LOWER(address) LIKE '%bengaluru%' "
                    "OR LOWER(listed_in_city) LIKE '%bangalore%' OR LOWER(listed_in_city) LIKE '%bengaluru%')"
                ).fetchall()
                localities = {_normalize_loc_text(r[0]) for r in rows if r and r[0]}
            finally:
                conn.close()
        except sqlite3.Error:
            localities = set()
    _BENGALURU_LOCALITIES_CACHE = localities
    return localities


def matches_requested_location(
    requested_location: Optional[str],
    location: Optional[str] = None,
    address: Optional[str] = None,
    listed_in_city: Optional[str] = None,
) -> bool:
    """Return True only when verified location/address metadata matches the requested location."""
    req_norm = _normalize_loc_text(requested_location)
    if not req_norm:
        return True

    haystack = " ".join(
        part
        for part in (
            _normalize_loc_text(location),
            _normalize_loc_text(address),
            _normalize_loc_text(listed_in_city),
        )
        if part
    )
    if not haystack:
        # Missing or unverified address/location cannot satisfy an explicit location request
        return False

    variants = _CITY_SYNONYMS.get(req_norm, (req_norm,))
    for variant in variants:
        if re.search(rf"\b{re.escape(variant)}\b", haystack):
            return True

    # ChromaDB chunk metadata stores locality (e.g. 'Banashankari') without full street address;
    # resolve Bengaluru/Bangalore city queries against SQLite-verified Bengaluru localities.
    if req_norm in ("bangalore", "bengaluru") and not address and not listed_in_city:
        loc_norm = _normalize_loc_text(location)
        if loc_norm:
            localities = _get_bengaluru_localities()
            if loc_norm in localities or any(
                loc.startswith(loc_norm + " ") or loc_norm.startswith(loc + " ")
                for loc in localities
            ):
                return True

    return False
