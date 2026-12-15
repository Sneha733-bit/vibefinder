"""Agent 2: Review Extraction Agent — retrieves and deduplicates ChromaDB restaurant evidence."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.models.agentic import (
    CoordinatorPlan,
    ExtractedEvidenceItem,
    ExtractedRestaurantEvidence,
    ReviewExtractionResult,
)
from app.services.guardrails import fix_mojibake, sanitize_user_facing_text
from app.services.retrieval_service import RetrievalFilters, RetrievalResponse, SemanticRetriever


class ReviewExtractionAgent:
    """Retrieves restaurant reviews via ChromaDB, deduplicates evidence, and preserves provenance."""

    name = "Review Extraction Agent"

    def __init__(self, retriever: SemanticRetriever) -> None:
        self.retriever = retriever

    def extract(
        self,
        plan: CoordinatorPlan,
        filters: Optional[RetrievalFilters] = None,
        top_k: int = 5,
        overfetch_k: int = 60,
        min_similarity: float = 0.35,
    ) -> ReviewExtractionResult:
        effective_filters = filters
        if effective_filters is None and any(
            v is not None for v in (plan.cuisine, plan.location, plan.max_cost, plan.min_rating)
        ):
            effective_filters = RetrievalFilters(
                cuisine=plan.cuisine,
                location=plan.location,
                max_cost=plan.max_cost,
                min_rating=plan.min_rating,
            )

        query_text = plan.retrieval_query or plan.user_query or plan.preferred_experience or plan.cuisine or "restaurant"
        retrieval: RetrievalResponse = self.retriever.retrieve(
            query=query_text,
            occasion=plan.occasion,
            filters=effective_filters,
            top_k=max(top_k, 5),
            overfetch_k=overfetch_k,
            min_similarity=min_similarity,
        )

        restaurants: List[ExtractedRestaurantEvidence] = []
        seen_branch_keys: set[tuple[str, str]] = set()
        total_chunks = 0
        total_dups = 0

        for cand in retrieval.results:
            branch_key = (
                (cand.restaurant_name or "").strip().lower(),
                (cand.location or cand.address or "").strip().lower(),
            )
            if branch_key in seen_branch_keys:
                total_dups += 1
                continue
            seen_branch_keys.add(branch_key)

            items: List[ExtractedEvidenceItem] = []
            seen_texts: set[str] = set()
            dup_chunks = 0

            for ch in [*cand.review_chunks, *cand.profile_chunks]:
                total_chunks += 1
                raw_doc = (ch.document or "").replace("Customer Reviews:\n", "").strip()
                cleaned = sanitize_user_facing_text(raw_doc) or ""
                if not cleaned:
                    continue
                fingerprint = re.sub(r"\W+", " ", cleaned.lower()).strip()
                if fingerprint in seen_texts:
                    dup_chunks += 1
                    total_dups += 1
                    continue
                seen_texts.add(fingerprint)
                items.append(
                    ExtractedEvidenceItem(
                        chunk_id=ch.chunk_id,
                        chunk_type=ch.chunk_type,
                        text=cleaned,
                        sentiment_bucket=ch.sentiment_bucket,
                        cosine_similarity=ch.cosine_similarity,
                        source_review_ids=list(ch.source_review_ids),
                    )
                )

            restaurants.append(
                ExtractedRestaurantEvidence(
                    restaurant_id=cand.restaurant_id,
                    restaurant_name=fix_mojibake(cand.restaurant_name) or cand.restaurant_name,
                    location=fix_mojibake(cand.location),
                    address=fix_mojibake(cand.address),
                    listed_in_city=fix_mojibake(cand.listed_in_city),
                    cuisine=fix_mojibake(cand.cuisine),
                    cost=cand.cost,
                    rating=cand.rating,
                    review_count=cand.review_count,
                    best_similarity=cand.best_similarity,
                    evidence_items=items,
                    duplicate_chunks_removed=dup_chunks,
                )
            )

        return ReviewExtractionResult(
            status=retrieval.status,
            restaurants=restaurants,
            total_chunks_reviewed=total_chunks,
            duplicates_removed=total_dups,
        )
