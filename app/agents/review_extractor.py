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
        if filters is not None:
            effective_filters = RetrievalFilters(
                location=filters.location or plan.location,
                cuisine=filters.cuisine or plan.cuisine,
                max_cost=filters.max_cost if filters.max_cost is not None else plan.max_cost,
                min_rating=filters.min_rating if filters.min_rating is not None else plan.min_rating,
                chunk_type=filters.chunk_type,
            )
        elif any(v is not None for v in (plan.cuisine, plan.location, plan.max_cost, plan.min_rating)):
            effective_filters = RetrievalFilters(
                cuisine=plan.cuisine,
                location=plan.location,
                max_cost=plan.max_cost,
                min_rating=plan.min_rating,
            )
        else:
            effective_filters = None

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

            # If a candidate matched only on its restaurant_profile (0 review_chunks),
            # hydrate its actual review_evidence chunks from ChromaDB so verification has real reviews.
            review_chunks_list = list(cand.review_chunks)
            if not review_chunks_list and hasattr(self.retriever, "_get_collection"):
                try:
                    col = self.retriever._get_collection()
                    raw_rev = col.get(
                        where={
                            "$and": [
                                {"restaurant_id": {"$eq": cand.restaurant_id}},
                                {"chunk_type": {"$eq": "review_evidence"}},
                            ]
                        },
                        limit=3,
                        include=["documents", "metadatas"],
                    )
                    from app.services.retrieval_service import RetrievedChunk

                    r_ids = raw_rev.get("ids") or []
                    r_docs = raw_rev.get("documents") or []
                    r_metas = raw_rev.get("metadatas") or []
                    for rid_c, r_doc, r_meta in zip(r_ids, r_docs, r_metas):
                        r_meta = r_meta or {}
                        review_chunks_list.append(
                            RetrievedChunk(
                                chunk_id=str(rid_c),
                                chunk_type="review_evidence",
                                document=str(r_doc or ""),
                                sentiment_bucket=r_meta.get("sentiment_bucket"),
                                cosine_distance=round(1.0 - cand.best_similarity, 4),
                                cosine_similarity=cand.best_similarity,
                            )
                        )
                except Exception:
                    pass

            for ch in [*review_chunks_list, *cand.profile_chunks]:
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
