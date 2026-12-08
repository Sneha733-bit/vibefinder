# VibeFinder – AI-Powered Restaurant Discovery Based on Experience and Occasion

> **Source Basis:** Derived from [VibeFinder_ProblemStatement_Updated_Experience_and_Occasions.txt](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/VibeFinder_ProblemStatement_Updated_Experience_and_Occasions.txt) and aligned with [architecture.md](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/architecture.md) (root-level `ProblemStatement.txt` was not present in the workspace).

---

## 1. Project Title

**VibeFinder – AI-Powered Restaurant Discovery Based on Experience and Occasion**

---

## 2. Introduction

Choosing a restaurant is rarely just about cuisine or star ratings—diners usually have a specific **experience** or **occasion** in mind, such as a peaceful dinner, a family outing, a birthday celebration, a vacation meal, or a casual friends' meetup. Traditional restaurant directories rely heavily on rigid keyword searches and numeric filters that fail to capture atmosphere, noise levels, seating comfort, or emotional fit.

**VibeFinder** is an AI-powered restaurant discovery application that bridges this gap. Users can describe the dining experience they want in natural language, optionally select an occasion and dataset-backed filters, and receive up to three grounded restaurant recommendations. Every recommendation is backed by retrieved customer-review evidence and restaurant metadata from the official Hugging Face dataset, complete with balanced positive and negative signals.

---

## 3. Problem Definition

Users looking for restaurants tailored to a specific mood, occasion, or experience face a mismatch between how they think (*"a quiet place for my parents' anniversary with good North Indian food"*) and how existing platforms search (location, cuisine, and average rating). Meanwhile, valuable experiential clues—such as whether a venue is actually noisy, cramped, family-friendly, or slow in service—are buried inside unstructured customer reviews.

VibeFinder solves this by semantically searching customer reviews and restaurant profiles, comparing review evidence against the user's stated requirements, flagging mismatches or insufficient data, and presenting concise, evidence-grounded recommendations without fabricating details.

---

## 4. Existing Problem and Challenges

1. **Keyword & Filter Limitations:** Standard platforms filter by cuisine, price, and rating, which cannot distinguish a loud party spot from a peaceful dinner venue with the same 4.1 rating.
2. **Hidden Experiential Signals in Reviews:** Atmosphere, crowd behavior, service pace, and occasion suitability are scattered across long, unstructured review lists that users must read manually.
3. **Overstated Suitability & Hallucination Risk:** Generative AI systems without strict grounding often invent amenities (e.g., live music, quiet seating, wheelchair access), fabricate ratings, or treat a user's selected occasion as proof that a restaurant is suitable.
4. **One-Sided Summaries:** Many recommendation tools highlight only positive praise while hiding conflicting negative reviews (e.g., *"great food, but overly crowded and noisy"*).
5. **Resource Constraints on Free-Tier Hosting:** Running heavy embedding models (e.g., PyTorch-based transformers) or external vector database servers exceeds free-tier memory limits such as Render's 512 MB RAM cap.

---

## 5. Proposed Solution

VibeFinder implements a decoupled **offline indexing** and **online retrieval-augmented generation (RAG)** architecture:

- **Offline Pipeline:** Programmatically fetches the `train` split of `ManikaSaini/zomato-restaurant-recommendation` from Hugging Face, caches it reproducibly under `data/raw/`, cleans and deduplicates restaurants, chunks profile and customer-review text, generates L2-normalized 384-dimensional embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`), and stores vectors, documents, and scalar metadata in persistent local **ChromaDB** (`data/vector_store/chroma_db/`, collection `vibefinder_restaurants`, cosine similarity) alongside structured metadata in disk-backed SQLite (`data/processed/`).
- **Online Service:** A FastAPI backend serves a lightweight HTML/CSS/JavaScript frontend. User queries, optional occasion preferences, and dataset-supported filters are embedded and matched against ChromaDB, joined with SQLite metadata and both positive and negative review chunks, synthesized by the Groq API, and verified through deterministic guardrails before displaying up to three recommendations.

---

## 6. Project Objectives

1. Enable natural-language restaurant discovery driven by desired dining experience, mood, and occasion.
2. Use the Hugging Face dataset (`ManikaSaini/zomato-restaurant-recommendation`, `train` split) as the sole source of restaurant facts.
3. Retrieve and compare customer-review evidence against user requirements before recommending any restaurant.
4. Present up to **3** high-relevance, deduplicated recommendations with clear explanations grounded in retrieved reviews.
5. Surface **both positive and negative review signals** and highlight mismatches or missing evidence transparently.
6. Prevent fabrication of restaurant details, reviews, ratings, prices, facilities, live availability, or booking capabilities.
7. Operate reliably within free-tier resource constraints (e.g., Render's 512 MB RAM).

---

## 7. Dataset Details and Source URL

- **Dataset Name:** ManikaSaini – Zomato Restaurant Recommendation
- **Official URL:** https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation
- **Dataset Viewer URL:** https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation/viewer/default/train?p=1
- **Split:** `train` (`51,717` rows; verified revision `5738e9eda2fad49ad51c6e0ed26e761d9b947133`)
- **Dataset Rules:**
  - The Hugging Face dataset is the **only** source of restaurant facts; the old manually supplied CSV must not be used.
  - The application fetches the dataset programmatically; any local copy under `data/raw/` is strictly a reproducible cache generated from the Hugging Face source.
  - Actual schema inspection is required before implementation—no column names or features may be assumed or invented.
  - Verified columns in the `train` split include `url`, `address`, `name`, `online_order`, `book_table`, `rate`, `votes`, `phone`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `reviews_list`, `menu_item`, `listed_in(type)`, and `listed_in(city)`.
  - Because no native `restaurant_id` column exists, a deterministic identifier is generated during ingestion from normalized `name` and `address` (with `canonical_url` fallback), and duplicate listings are merged.

---

## 8. Target Users

- **College students** looking for affordable, lively, or casual hangout spots.
- **Friends and groups** planning meetups, celebrations, or group dinners.
- **Couples** seeking date-night, romantic, or quiet dining experiences.
- **Families** looking for comfortable, multi-generational dining options.
- **Working professionals** needing casual lunches or business-appropriate venues.
- **Visitors / travelers** exploring local dining experiences during a vacation or trip.

---

## 9. Core Functionalities

1. **Natural-Language Experience Search:** Accept free-form queries describing mood, occasion, budget, location, cuisine, and desired atmosphere.
2. **Semantic Review Retrieval:** Embed queries with `BAAI/bge-small-en-v1.5` and retrieve matching profile and review chunks via persistent **ChromaDB** (`vibefinder_restaurants` collection, cosine similarity).
3. **Evidence Comparison & Ranking:** Compare retrieved customer reviews against user requirements, prioritizing relevance, evidence strength, and rating/vote signals.
4. **Top-3 Grounded Recommendations:** Display up to 3 unique restaurants with clear explanations of why each matches the request.
5. **Balanced Evidence & Transparency:** Show both positive and negative review signals when available, and explicitly state when requested details or occasion evidence are unavailable in the dataset.
6. **Optional Preference Combination & Reset:** Allow users to combine natural-language queries with occasion selections and dataset-backed filters, and easily clear or edit selections.
7. **Guardrails & Prompt-Injection Defense:** Reject fabricated `restaurant_id`s, overwrite display metadata directly from SQLite, ignore adversarial instructions in queries or reviews, and refuse unsupported claims (safety, hygiene, accessibility, live availability, or booking).

---

## 10. Occasion Selection Options

Users can optionally select an occasion preference in the UI:

- **Birthday**
- **Anniversary**
- **Vacation / Trip**
- **Family outing**
- **Friends' meetup**
- **Date night**
- **Casual dining**
- **Business meeting**
- **Other / Custom**

> **Critical Rule:** Selecting an occasion is a **user preference**, not proof that a restaurant is suitable for that occasion. The system uses the occasion to guide semantic retrieval and instructs the LLM to evaluate suitability strictly from retrieved customer reviews and available metadata.

---

## 11. Restaurant Filters

Optional filters are exposed **only** when supported by verified columns in the Hugging Face dataset:

- **Location:** Backed by `location` and `listed_in(city)`
- **Cuisine:** Backed by `cuisines`
- **Budget:** Backed by `approx_cost(for two people)` (parsed numerically for range filtering)
- **Rating:** Backed by `rate` (parsed numerically where available; non-numeric values such as `'NEW'` or `'-'` handled safely)

*(Additional boolean dataset fields such as `book_table` and `online_order` may be surfaced only if verified and helpful, without inventing unsupported filters like parking or wheelchair access.)*

---

## 12. Five Unique Features

1. **Emotion × Occasion Intelligence**
   Understands combined emotional and situational requests—such as a *peaceful dinner*, *birthday celebration*, *casual friends' meetup*, or *family outing*—by expanding occasion intent semantically and checking review evidence for alignment.
2. **Vibe Truth Detector**
   Compares the user's requested vibe against retrieved customer reviews and surfaces a caution when conflicting signals exist (e.g., warning that reviews describe a *"crowded and noisy"* atmosphere when the user asked for a *"quiet dinner"*).
3. **Vibe DNA Card**
   Provides each recommended restaurant with a concise, evidence-backed experience profile covering ambience, food, affordability, and suitability based strictly on dataset facts and reviews.
4. **Hidden Gems**
   Highlights lesser-known restaurants (e.g., lower vote counts) that show strong supporting review evidence for the user's requested vibe, when sufficient dataset evidence exists.
5. **Vibe Rescue**
   When no strong match is found or filters eliminate all candidates, explains why and suggests the closest available alternatives or recommends relaxing a specific preference/filter rather than forcing a poor match.

---

## 13. Technology Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Language** | Python | Core backend and offline ingestion/indexing language |
| **Backend Framework** | FastAPI | REST API (`/api/health`, `/api/filters`, `/api/recommend`), validation, static serving |
| **Frontend** | Lightweight frontend (HTML5, CSS3, Vanilla JS) | Responsive desktop/mobile UI with low overhead |
| **LLM Inference** | Groq API | Grounded response generation (`GROQ_API_KEY` via environment variable) |
| **Embeddings** | FastEmbed (`BAAI/bge-small-en-v1.5`) | ONNX-based 384-dim embeddings without PyTorch overhead |
| **Vector Database** | ChromaDB (Local Persistent) | Persistent cosine similarity search (`vibefinder_restaurants` collection) with scalar metadata filtering |
| **Metadata Store** | SQLite | Disk-backed restaurant metadata, filter indexes, and review chunks |

---

## 14. System Scope

### In Scope
- Programmatic offline ingestion, cleaning, deduplication, chunking, and indexing of the Hugging Face dataset (`train` split).
- Natural-language vibe search combined with optional occasion preferences and dataset-backed filters.
- Top-3 evidence-grounded recommendations with Vibe DNA, Vibe Truth Detector, Hidden Gems, and Vibe Rescue.
- Guardrails ensuring dataset-only facts, balanced positive/negative review signals, and graceful fallbacks.
- Free-tier deployment on Render with environment-based secret management.

### Out of Scope
- Web scraping or pulling restaurants/reviews from external websites or APIs.
- Real-time table availability, live opening hours, or restaurant booking functionality.
- Paid APIs or paid/external services (all tools must remain ₹0 free and open-source; Groq used strictly within free-tier limits).
- User accounts, authentication, or persistent user profiles.

---

## 15. Expected Outcomes

1. A reproducible, GitHub-ready repository with documented offline ingestion and online serving pipelines.
2. Accurate, grounded discovery returning up to 3 non-duplicate restaurants per query with transparent positive and negative review evidence.
3. Reliable operation within Render's 512 MB RAM free tier, keeping raw data offline and text disk-backed in SQLite.
4. Clear, responsive UX across desktop and mobile that handles vague queries, zero-match filters, and API fallbacks gracefully.

---

## 16. Limitations and Assumptions

1. **Static Dataset Snapshot:** Recommendations reflect only the `train` split of `ManikaSaini/zomato-restaurant-recommendation`; ratings, prices, menus, and operating status are not live.
2. **Geographic Coverage:** Sampled records indicate Bangalore, India (`Banashankari`); full geographic coverage and null/duplicate distributions must be profiled during Phase 1 offline inspection.
3. **Review Coverage Variance:** Some restaurants may have sparse or missing reviews in `reviews_list`, in which case VibeFinder reports insufficient evidence rather than guessing suitability.
4. **External LLM Dependency:** Response synthesis depends on Groq API free-tier availability and rate limits; when unavailable, the system degrades gracefully to deterministic SQLite + ChromaDB evidence cards.
5. **Free-Tier Memory Ceiling:** Total indexed chunks must remain bounded (e.g., via restaurant deduplication and per-restaurant review chunk caps) and ChromaDB + FastEmbed + FastAPI peak RSS memory must be empirically profiled against Render's 512 MB RAM limit.
