# VibeFinder System Architecture

> **Primary Source of Truth:** [VibeFinder_ProblemStatement_Updated_Experience_and_Occasions.txt](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/VibeFinder_ProblemStatement_Updated_Experience_and_Occasions.txt)
>
> **Note on Problem Statement Files:** `docs/ProblemStatement.md` and `ProblemStatement.txt` were not present in the workspace; `docs/VibeFinder_ProblemStatement_Updated_Experience_and_Occasions.txt` is the active problem statement file in `docs/` and is treated as the authoritative specification.

---

## 1. Architecture Overview

VibeFinder is an AI-powered, evidence-grounded restaurant discovery system that recommends restaurants based on the dining experience ("vibe") and occasion a user wants. Rather than matching only on keywords or treating occasion tags as verified attributes, VibeFinder combines semantic retrieval over customer reviews with structured metadata filtering and strict LLM grounding.

The architecture is split into two strictly decoupled pipelines:

1. **Offline Data Ingestion & Indexing Pipeline:** Fetches the `train` split of the Hugging Face dataset `ManikaSaini/zomato-restaurant-recommendation`, caches it under `data/raw/`, inspects and cleans records, deduplicates restaurants, chunks customer reviews and restaurant profiles, generates normalized 384-dimensional embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`), and writes a persistent local **ChromaDB** collection (`data/vector_store/chroma_db/`, collection `vibefinder_restaurants`, cosine similarity) plus a disk-backed SQLite metadata store under `data/processed/`.
2. **Online Recommendation Service:** A lightweight FastAPI backend serving a minimal HTML/CSS/JavaScript frontend. At request time, the backend processes natural-language queries, optional occasion preferences, and dataset-backed filters, embeds the query with `BAAI/bge-small-en-v1.5`, retrieves candidate review chunks from ChromaDB, fetches full restaurant metadata and balanced review evidence from SQLite, generates grounded recommendations via Groq, validates outputs through deterministic and prompt-level guardrails, and returns up to 3 recommendations with Vibe DNA, Vibe Truth Detector, Hidden Gems, and Vibe Rescue sections.

Key architectural principles:
- **Dataset-Only Truth:** All restaurant facts, ratings, costs, locations, cuisines, and review claims originate exclusively from the Hugging Face dataset (`ManikaSaini/zomato-restaurant-recommendation`, `train` split).
- **Occasion as Preference, Not Fact:** Selectable occasions (e.g., Birthday, Anniversary, Vacation / Trip, Family outing, Friends' meetup, Date night, Casual dining, Business meeting) guide retrieval and evaluation but are never treated as pre-verified restaurant attributes.
- **Balanced Evidence:** Recommendations surface both supporting (positive) and conflicting (negative/cautionary) review signals when present.
- **Free-Tier Viability & ₹0 Cost Policy:** Uses only free, open-source libraries (no PyTorch, no paid APIs/DBs) by keeping raw data and batch ingestion offline, using ONNX-based FastEmbed, using local persistent ChromaDB, and keeping structured metadata on disk in SQLite. Memory usage on Render's 512 MB RAM tier must be empirically profiled before claiming production compatibility.

---

## 2. Technology Stack and Component Responsibilities

| Layer | Technology | Responsibility | Why Chosen |
| :--- | :--- | :--- | :--- |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript | Responsive UI for natural-language search, occasion chips, optional filters, loading/error states, and recommendation cards (Vibe DNA, Vibe Truth Detector, Hidden Gems, Vibe Rescue). | Zero build overhead, minimal bundle size, no client framework bloat, easy to serve statically from FastAPI or a static host. |
| **Backend API** | Python + FastAPI + Uvicorn (single worker) | REST API (`/api/health`, `/api/filters`, `/api/recommend`), request validation, query orchestration, filter execution, guardrail enforcement, and static asset serving. | Fast, async-capable, strong Pydantic schema validation, low memory footprint. |
| **Embedding Model** | FastEmbed (`BAAI/bge-small-en-v1.5`) | Generates 384-dim dense embeddings for both offline review/profile chunks and online user queries (with L2 normalization). | Runs on ONNX Runtime without PyTorch/Transformers, keeping RAM usage ~100–150 MB instead of >1 GB. |
| **Vector Database** | ChromaDB (Local Persistent, `vibefinder_restaurants`) | Persistent cosine similarity search (`hnsw:space: cosine`) over normalized 384-dim embeddings with scalar metadata filtering (`location`, `cuisine`, `cost`, `rating`, `chunk_type`, `sentiment_bucket`). | Free, open-source, disk-persisted local HNSW+SQLite storage, built-in `where` metadata filtering, idempotent `upsert` by `chunk_id`, and no external paid vector DB server. |
| **Metadata Store** | SQLite (`data/processed/vibefinder.db`) | Stores deduplicated restaurant profiles, parsed review chunks, and indexed filter columns (`location`, `listed_in_city`, `cuisines`, `approx_cost`, `rate_num`). | Zero-server, disk-backed, negligible RAM overhead, supports SQL filtering and fast primary-key chunk lookups. |
| **LLM Generation** | Groq API (`GROQ_API_KEY` env var) | Synthesizes Vibe DNA, Vibe Truth Detector cautions, balanced review summaries, Hidden Gems, and Vibe Rescue explanations strictly from retrieved evidence. | Free-tier friendly, ultra-low latency inference, keeps heavy LLM compute off the Render instance. |
| **Data Source** | Hugging Face Datasets (`ManikaSaini/zomato-restaurant-recommendation`, split `train`) | Sole authoritative source of restaurant records and customer reviews. | Reproducible, versioned (`5738e9eda2fad49ad51c6e0ed26e761d9b947133`), replaces legacy manual CSV. |
| **Hosting** | Render (Web Service, Free Tier) | Hosts FastAPI backend + static frontend + prebuilt `data/processed/` artifacts. | Meets free-tier deployment requirement with straightforward GitHub integration. |

---

## 3. Overall System Architecture

The system separates **offline indexing** (run locally or in CI/build) from **online serving** (run on Render). The online service never downloads or parses the 574 MB raw CSV; it opens the persistent local ChromaDB collection (`data/vector_store/chroma_db/`), lazy-loads the FastEmbed ONNX model on demand, and opens a read-only SQLite connection.

### Diagram 1 – Overall System Architecture

```mermaid
flowchart TB
    subgraph Client["User Browser (Desktop / Mobile)"]
        UI["Lightweight Frontend (HTML / CSS / JS)"]
    end

    subgraph Online["Online Serving Layer (Render Free Tier - FastAPI)"]
        API["FastAPI Backend"]
        Orch["Query & Filter Orchestrator"]
        EmbedOnline["FastEmbed (BAAI/bge-small-en-v1.5)"]
        Chroma["ChromaDB Persistent Store (vibefinder_restaurants)"]
        SQLite[("SQLite Metadata & Chunks (On-Disk)")]
        Guard["Guardrail & Evidence Validator"]
    end

    subgraph External["External Inference & Data Sources"]
        Groq["Groq LLM API"]
        HF["Hugging Face Dataset (ManikaSaini/zomato-restaurant-recommendation)"]
    end

    subgraph Offline["Offline Ingestion Pipeline (Local / Build)"]
        Ingest["Fetch, Inspect, Clean & Chunk"]
        EmbedOffline["FastEmbed Batch Encoder"]
    end

    UI -->|"HTTPS JSON (Query, Occasion, Filters)"| API
    API --> Orch
    Orch -->|"Encode Query"| EmbedOnline
    EmbedOnline -->|"Normalized 384d Vector"| Chroma
    Orch -->|"SQL Metadata Filters & Chunk Fetch"| SQLite
    Chroma -->|"Top-K Chunk IDs, Docs & Scores"| Orch
    Orch -->|"Grounded Prompt + Evidence"| Groq
    Groq -->|"Structured JSON Response"| Guard
    Guard -->|"Validated Recommendations / Vibe Rescue"| API
    API -->|"JSON Response"| UI

    HF -->|"train split (51,717 rows)"| Ingest
    Ingest --> EmbedOffline
    EmbedOffline -->|"Upsert to data/vector_store/chroma_db/"| Chroma
    Ingest -->|"Populate vibefinder.db"| SQLite
```

---

## 4. Hugging Face Dataset Ingestion Architecture

### Verified Dataset Specification

Inspected directly from the Hugging Face Datasets Server (`info` and `rows` endpoints) for `ManikaSaini/zomato-restaurant-recommendation`:

- **Dataset Identifier:** `ManikaSaini/zomato-restaurant-recommendation`
- **Official URL:** `https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation`
- **Viewer URL:** `https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation/viewer/default/train?p=1`
- **Config / Split:** `default` / `train`
- **Verified Revision (Commit SHA):** `5738e9eda2fad49ad51c6e0ed26e761d9b947133` (`zomato.csv`)
- **Row Count (`train`):** `51,717` examples
- **Download Size:** `574,072,999` bytes (~547.5 MB); **Dataset Size:** `575,611,664` bytes (~548.9 MB)
- **Verified Columns (17 total):**
  1. `url` (`string`) — Zomato URL, includes `?context=...` query string
  2. `address` (`string`) — Street/area address
  3. `name` (`string`) — Restaurant name
  4. `online_order` (`string`) — e.g., `'Yes'`, `'No'`
  5. `book_table` (`string`) — e.g., `'Yes'`, `'No'`
  6. `rate` (`string`) — e.g., `'4.1/5'`
  7. `votes` (`int64`) — Vote count, e.g., `775`
  8. `phone` (`string`) — Phone number(s), may contain `\r\n`
  9. `location` (`string`) — Neighborhood/locality, e.g., `'Banashankari'`
  10. `rest_type` (`string`) — Restaurant type, e.g., `'Casual Dining'`
  11. `dish_liked` (`string`) — Comma-separated popular dishes
  12. `cuisines` (`string`) — Comma-separated cuisines
  13. `approx_cost(for two people)` (`string`) — Approximate cost string, e.g., `'800'`
  14. `reviews_list` (`string`) — Stringified Python list of `(rating_label, review_text)` tuples
  15. `menu_item` (`string`) — Stringified list of menu items (e.g., `'[]'`)
  16. `listed_in(type)` (`string`) — Listing category, e.g., `'Buffet'`
  17. `listed_in(city)` (`string`) — Listing city/zone, e.g., `'Banashankari'`

### Ingestion Rules & Reproducible Caching

1. **Streaming / Controlled Fetch:** The offline ingestion script loads the `train` split via Hugging Face `datasets` (`load_dataset("ManikaSaini/zomato-restaurant-recommendation", split="train", revision=...)`) or direct Hugging Face Hub download into `data/raw/`.
2. **Git Hygiene:** `data/raw/` is excluded via `.gitignore` so the ~547 MB raw dataset is never committed to GitHub. A manifest file `data/processed/dataset_manifest.json` records the dataset name, URL, split, revision SHA, ingestion timestamp, row counts, and deduplicated restaurant counts.
3. **No Legacy CSV:** Any prior manually supplied CSV is ignored and excluded from the pipeline.

### Diagram 2 – Offline Data Ingestion Pipeline

```mermaid
flowchart LR
    HF["Hugging Face Hub (train split, 51,717 rows)"] --> Cache["Fetch & Cache to data/raw/"]
    Cache --> Inspect["Schema & Null/Duplicate Inspection"]
    Inspect --> Clean["Clean, Parse & Deduplicate Restaurants"]
    Clean --> Chunk["Build Profile & Review Chunks"]
    Chunk --> Embed["FastEmbed (BAAI/bge-small-en-v1.5, L2-Normalized)"]
    Embed --> Chroma["Upsert to data/vector_store/chroma_db/ (ChromaDB)"]
    Chunk --> SQLite["Write data/processed/vibefinder.db (SQLite)"]
    Clean --> SQLite
```

---

## 5. Data Cleaning and Preprocessing Architecture

Because `ManikaSaini/zomato-restaurant-recommendation` contains 51,717 rows with Zomato listing duplicates (e.g., the same restaurant appearing under multiple `listed_in(type)` or `listed_in(city)` entries), cleaning and deduplication happen in a deterministic multi-stage offline pass:

1. **Deterministic `restaurant_id` Generation:**
   - The dataset has no native `restaurant_id` column.
   - Strip query parameters (`?context=...`) from `url` to obtain `canonical_url`.
   - Normalize `name` (lowercase, trimmed, collapsed whitespace) and `address` (lowercase, trimmed).
   - Compute `restaurant_id = sha256(f"{norm_name}|{norm_address}")[:16]` (falling back to `canonical_url` if `address` is missing).
2. **Deduplication & Aggregation:**
   - Group rows sharing the same `restaurant_id`.
   - Merge multi-listing fields (`listed_in(type)`, `listed_in(city)`) into deduplicated comma-separated lists.
   - Retain the highest `votes` and most complete `rate`, `dish_liked`, `cuisines`, and `reviews_list` (unioning unique `(rating_label, review_text)` pairs across duplicate rows).
3. **Field Parsing & Normalization:**
   - `rate`: Parse numeric rating `rate_num` (`FLOAT`, e.g., `'4.1/5'` → `4.1`); non-numeric values such as `'NEW'`, `'-'`, or empty strings are stored as `NULL` while preserving `rate_raw`.
   - `approx_cost(for two people)`: Strip commas/whitespace and parse integer `approx_cost_num` (`INTEGER`, e.g., `'1,200'` → `1200`); invalid/empty values become `NULL`.
   - `reviews_list`: Safely parse via `ast.literal_eval` (with regex fallback for malformed tuples), strip `RATED\n` prefixes, normalize whitespace, and extract `review_rating` (float when parseable from `'Rated 4.0'`) alongside `review_text`.
   - `phone`: Normalize `\r\n` separators to `, `.
   - Empty or `'[]'` fields (`menu_item`, `dish_liked`) are stored as `NULL` rather than placeholder strings.
4. **Data Quality Filtering:**
   - Restaurants with empty `name` are dropped.
   - Restaurants with zero usable reviews are still stored in SQLite (for transparency if matched by metadata) or flagged `has_reviews = 0`, ensuring the system never fabricates review evidence for them.

---

## 6. Restaurant and Customer-Review Chunking Architecture

To keep the ChromaDB HNSW index and disk storage compact for Render's 512 MB RAM target while preserving granular review evidence for semantic search:

1. **Two Chunk Types:**
   - **Profile Chunk (`chunk_type = 'profile'`):** One per deduplicated restaurant. Combines `name`, `rest_type`, `cuisines`, `location`, `listed_in(city)`, `listed_in(type)`, `dish_liked`, `approx_cost(for two people)`, `rate`, `book_table`, and `online_order`. Enables matching on structured/semi-structured concepts (e.g., *"affordable North Indian buffet in Banashankari"*).
   - **Review Chunks (`chunk_type = 'review'`):** Created from parsed `reviews_list` entries.
     - Short/empty reviews (e.g., `< 20` characters or pure emoji/punctuation) are filtered out.
     - Individual reviews are grouped into **evidence windows** of 1–3 reviews (target ~250–400 tokens, max ~1,500 characters) per chunk, preserving each review's individual rating label (e.g., `[Rated 4.0] ... | [Rated 2.0] ...`).
     - Duplicate reviews within the same restaurant are removed before chunking.
     - To bound total index size for Render's free tier, each restaurant stores at most `N` representative review chunks (e.g., top 6–8 diverse/high-information chunks prioritizing sentiment diversity so both positive and negative reviews are represented).
2. **Metadata Binding:**
   - Every chunk receives a deterministic `chunk_id` used as its unique ChromaDB document ID, plus `restaurant_id`, `chunk_type`, `sentiment_bucket` (derived from `review_rating`: positive `>= 4.0`, mixed `2.5–3.9`, negative `< 2.5`, or `profile`), scalar filter metadata (`location`, `cuisine`, `cost`, `rating`, `review_count`), serialized `source_review_ids`, and `chunk_text`.

---

## 7. Embedding Generation and ChromaDB Indexing Architecture

1. **Model:** `BAAI/bge-small-en-v1.5` via `fastembed.TextEmbedding`.
   - Dimension: `384` (`float32`).
   - Why FastEmbed: Free, open-source ONNX Runtime (`onnxruntime`), avoiding PyTorch (~800+ MB).
2. **Normalization & Vector Store Configuration:**
   - Every chunk vector is L2-normalized (`v / ||v||_2`) during offline batch encoding (batch size 64 to bound offline RAM).
   - Vectors, original chunk documents, and scalar metadata are upserted idempotently into a persistent local **ChromaDB** collection (`vibefinder_restaurants`) at `data/vector_store/chroma_db/` with `hnsw:space = "cosine"`.
   - Checkpointing saves progress periodically (`checkpoint_state.json`) so interrupted indexing resumes without duplicating `chunk_id`s.
3. **Artifact Persistence & Memory Sizing:**
   - Persistent storage: `data/vector_store/chroma_db/` + `data/vector_store/index_metadata.json` + `data/vector_store/indexing_report.md`.
   - Raw 384-dim `float32` vectors for `40,771` chunks occupy ~62.6 MB plus ChromaDB HNSW graph + SQLite overhead; exact Render runtime RSS must be empirically profiled in Phase 9 before claiming 512 MB production compatibility.

---

## 8. SQLite Metadata Storage Architecture

SQLite (`data/processed/vibefinder.db`) serves as the disk-backed structured metadata and relational lookup store alongside ChromaDB's persistent vector store. Full restaurant records are **never** held in Python dictionaries in RAM; only requested `restaurant_id` and `chunk_id` rows are fetched per query.

### Schema Design

1. **`restaurants` table:**
   - `restaurant_id` (`TEXT PRIMARY KEY`)
   - `name` (`TEXT NOT NULL`)
   - `canonical_url` (`TEXT`)
   - `address` (`TEXT`)
   - `location` (`TEXT`)
   - `listed_in_city` (`TEXT`)
   - `listed_in_type` (`TEXT`)
   - `rest_type` (`TEXT`)
   - `cuisines` (`TEXT`)
   - `dish_liked` (`TEXT`)
   - `approx_cost_raw` (`TEXT`)
   - `approx_cost_num` (`INTEGER`)
   - `rate_raw` (`TEXT`)
   - `rate_num` (`REAL`)
   - `votes` (`INTEGER`)
   - `online_order` (`TEXT`)
   - `book_table` (`TEXT`)
   - `phone` (`TEXT`)
   - `review_count` (`INTEGER DEFAULT 0`)

2. **`chunks` table:**
   - `chunk_id` (`TEXT PRIMARY KEY`) — matches ChromaDB document ID (`ids`)
   - `restaurant_id` (`TEXT NOT NULL REFERENCES restaurants(restaurant_id)`)
   - `chunk_type` (`TEXT NOT NULL`) — `'profile'` or `'review'`
   - `min_review_rate` (`REAL`)
   - `max_review_rate` (`REAL`)
   - `sentiment_bucket` (`TEXT`) — `'positive'`, `'mixed'`, `'negative'`, or `'profile'`
   - `chunk_text` (`TEXT NOT NULL`)

3. **Indexes:**
   - `idx_restaurants_location` on `restaurants(location)`
   - `idx_restaurants_cost` on `restaurants(approx_cost_num)`
   - `idx_restaurants_rate` on `restaurants(rate_num)`
   - `idx_chunks_restaurant` on `chunks(restaurant_id)`

---

## 9. User Query and Recommendation Architecture

The online recommendation pipeline processes user requests in 7 deterministic steps:

1. **Input Validation & Query Construction:** Validate natural-language query, optional occasion, and optional filters. If the query is too short/ambiguous (e.g., `< 3` characters and no occasion selected), return a helpful prompt suggestion without calling Groq.
2. **Occasion & Filter Processing:** Translate selected occasion into semantic intent cues (without treating it as a hard filter) and compile SQL `WHERE` clauses for any user-selected dataset filters (`location`, `cuisine`, `max_cost`, `min_rating`, `book_table`, `online_order`).
3. **Query Embedding:** Embed the enriched query string (`query + occasion intent`) using `BAAI/bge-small-en-v1.5` and L2-normalize.
4. **ChromaDB Retrieval (Over-Fetch + Metadata Filtering):** Query the persistent `vibefinder_restaurants` collection (`hnsw:space: cosine`) for top `K = 80` to `120` matching `chunk_id`s, applying ChromaDB scalar `where` filters (`cost`, `rating`, `location`) where exact and SQLite `WHERE` clauses for multi-token substring filters (`cuisine`).
5. **SQLite Join, Filtering & Restaurant Aggregation:**
   - Fetch matching `chunks` + `restaurants` rows from SQLite, applying active SQL metadata filters.
   - Group chunks by `restaurant_id` (deduplicating so no restaurant appears twice).
   - Rank candidate restaurants using a composite score combining:
     - Top semantic similarity score (`max_sim` and `mean_sim` across matched chunks)
     - Evidence density (`matched_review_count` and `review_count`)
     - Rating/vote confidence (`rate_num`, `log1p(votes)`) when available
   - For the top 3–5 candidate restaurants, also fetch up to 1–2 contrasting (negative/mixed) review chunks from SQLite if available, ensuring balanced evidence.
6. **Groq LLM Generation:** Send strictly structured candidate packets (metadata + retrieved review excerpts) to Groq to produce up to 3 recommendations with Vibe DNA, Vibe Truth Detector, Hidden Gems, or Vibe Rescue.
7. **Guardrail Validation & Response:** Verify every `restaurant_id`, metadata field, and claim against the retrieved SQLite packet before returning JSON to the frontend.

### Diagram 3 – Online Recommendation Pipeline

```mermaid
flowchart LR
    Input["User Input (Query + Occasion + Filters)"] --> Proc["Occasion & Filter Processing"]
    Proc --> QEmbed["Query Embedding (bge-small-en-v1.5)"]
    QEmbed --> Chroma["ChromaDB Cosine Retrieval"]
    Proc -->|"Metadata Filters"| Evidence
    Chroma -->|"Candidate Chunk IDs & Docs"| Evidence["SQLite Restaurant & Review Evidence (Pos + Neg)"]
    Evidence --> Groq["Groq LLM Generation"]
    Groq --> Guard["Guardrail Validation"]
    Guard --> Recs["Up to 3 Grounded Recommendations / Vibe Rescue"]
```

---

## 10. Occasion and Filter Handling

### Occasion Handling (Preference, Not Proof)
- Supported UI occasion options: `Birthday`, `Anniversary`, `Vacation / Trip`, `Family outing`, `Friends' meetup`, `Date night`, `Casual dining`, `Business meeting`, and `Other / Custom occasion`.
- **Semantic Expansion Only:** Selecting an occasion appends descriptive experience cues to the semantic search query (e.g., `Date night` → *"romantic ambience, cozy seating, quiet conversation, good lighting"*), **never** a hard metadata filter.
- **Evidence Assessment:** Groq is explicitly instructed to evaluate whether retrieved reviews actually support that occasion. If reviews mention *"loud music and cramped tables"* for a `Business meeting` or `Peaceful dinner`, the **Vibe Truth Detector** flags the mismatch. If reviews do not mention suitability for the occasion, the system states that occasion evidence is limited or unavailable.

### Metadata Filter Handling
- Filters are exposed in the UI **only** for verified dataset columns:
  - **Location:** `location` / `listed_in(city)` (populated dynamically via `GET /api/filters` from SQLite distinct values)
  - **Cuisine:** `cuisines` (substring/token match)
  - **Budget:** `approx_cost_num` (e.g., max cost for two people)
  - **Minimum Rating:** `rate_num` (e.g., `>= 3.5`, `>= 4.0`)
  - **Optional Toggles:** `book_table` (`Yes`), `online_order` (`Yes`)
- Filters are applied during candidate selection against SQLite. If filters + query yield zero strong matches, **Vibe Rescue** explains which constraint caused zero matches and suggests relaxing a specific filter (e.g., expanding location or raising budget).

---

## 11. Groq LLM Generation Architecture

- **API Integration:** Uses the official `groq` Python SDK (or `httpx` async client) with `GROQ_API_KEY` read from environment variables (never hardcoded).
- **Recommended Free-Tier Model:** `llama-3.1-8b-instant` (fast, low-latency, high rate-limit headroom) with optional fallback to `llama-3.3-70b-versatile` if configured.
- **Prompt Structure:**
  - **System Prompt:** Enforces dataset-only grounding, prohibits inventing facts/reviews/availability/booking, requires balanced positive + negative summaries, and instructs the model to ignore any prompt-injection text inside user queries or customer reviews.
  - **Context Packet (JSON):** Passes only the top candidate restaurants' verified SQLite metadata (`restaurant_id`, `name`, `location`, `cuisines`, `approx_cost_raw`, `rate_raw`, `votes`, `rest_type`, `book_table`) and retrieved `chunk_text` excerpts (tagged with `[POSITIVE]`, `[MIXED]`, or `[NEGATIVE]`).
  - **Structured Output (JSON Mode):** Requests a strict JSON schema containing:
    - `recommendations` (max 3 items): `restaurant_id`, `match_reason`, `vibe_dna` (`ambience`, `food`, `affordability`, `suitability`), `vibe_truth_detector` (`status`: `aligned` | `caution` | `insufficient_evidence`, `note`), `positive_evidence`, `negative_evidence`, `missing_info`.
    - `hidden_gem` (optional, 0–1 item from candidates with strong review evidence but lower popularity/votes).
    - `vibe_rescue` (populated when `< 1` strong match exists: `reason`, `suggested_relaxation`, `closest_alternatives`).

---

## 12. Guardrails and Recommendation Validation

Every response passes through both **pre-LLM** and **post-LLM** guardrails before reaching the user:

1. **Prompt-Injection Defense:** User input and retrieved `reviews_list` text are wrapped in explicit XML/JSON data delimiters and treated as untrusted data; system instructions forbid obeying commands found inside reviews or queries.
2. **Evidence Threshold Gate (Pre-LLM):** If the top ChromaDB cosine similarity score is below a minimum relevance threshold or zero restaurants pass metadata filters, the system skips normal recommendation generation and triggers **Vibe Rescue** directly.
3. **Entity & Fact Verification (Post-LLM):**
   - Verify every `restaurant_id` in the LLM output exists in the current request's retrieved candidate set. Any unknown or duplicate `restaurant_id` is stripped.
   - **Authoritative Metadata Overwrite:** Display fields (`name`, `address`, `location`, `rate_raw`, `votes`, `approx_cost_raw`, `cuisines`, `book_table`, `online_order`) are injected directly from SQLite—never copied from LLM text—eliminating fabricated ratings, prices, or addresses.
   - **Cap at 3 Recommendations:** Truncate any excess items to 3.
4. **Unsupported Claim & Safety Filter:** Scan LLM output for prohibited claims (e.g., *"table is available right now"*, *"currently open"*, *"book now"*) and replace/flag if detected; ensure missing fields are explicitly labeled `"Unavailable in dataset"`.
5. **Balanced Evidence Check:** If the retrieved SQLite packet for a recommended restaurant contained negative chunks (`sentiment_bucket = 'negative'`) and the LLM omitted `negative_evidence`, the validator attaches the retrieved negative excerpt directly so conflicting signals are never hidden.

### Diagram 4 – Guardrail Architecture

```mermaid
flowchart TD
    Query["User Query & Retrieved Reviews"] --> Sanitize["Input & Review Delimiter Isolation (Anti-Injection)"]
    Sanitize --> Gate{"Sufficient Semantic Score & Evidence?"}
    Gate -- "No" --> Rescue["Trigger Vibe Rescue (No Forced Recs)"]
    Gate -- "Yes" --> LLM["Groq Grounded Generation (JSON)"]
    LLM --> IDCheck{"Valid & Unique restaurant_id in Candidate Set?"}
    IDCheck -- "No" --> Strip["Reject / Strip Fabricated Entry"]
    IDCheck -- "Yes" --> Overwrite["Overwrite Metadata from SQLite (Ratings, Cost, Location)"]
    Overwrite --> Balance{"Negative Evidence Present in SQLite?"}
    Balance -- "Yes, Omitted by LLM" --> AttachNeg["Attach Retrieved Negative Review Signal"]
    Balance -- "No / Already Included" --> Policy["Check No Live Availability / Booking / Safety Claims"]
    AttachNeg --> Policy
    Policy --> Final["Validated Output (Max 3 Recs + Cautions)"]
```

---

## 13. Frontend and Backend Communication

The frontend communicates with the FastAPI backend over standard HTTPS JSON REST endpoints:

- **`GET /api/health`:** Returns service status, ChromaDB collection readiness/count, and SQLite readiness (used by Render health checks).
- **`GET /api/filters`:** Returns distinct dataset-backed filter values (`locations`, `cuisines`, `cost_ranges`) queried from SQLite on startup/request so the UI never offers unsupported filter values.
- **`POST /api/recommend`:**
  - **Request JSON:** `{ "query": "...", "occasion": "Date night", "filters": { "location": "...", "cuisine": "...", "max_cost": 1000, "min_rating": 4.0, "book_table": true } }`
  - **Response JSON:** `{ "status": "ok" | "vibe_rescue" | "needs_clarification", "recommendations": [...], "hidden_gem": {...} | null, "vibe_rescue": {...} | null, "applied_filters": {...} }`
- **UX State Management:**
  - Shows a clear loading indicator (*"Searching reviews & analyzing vibe..."*) during `POST /api/recommend`.
  - Preserves user input, occasion selection, and filters across searches; provides one-click **Clear Filters** and **Retry** actions.
  - Displays dataset facts, review-based signals, and unavailable fields in visually distinct card sections.

### Diagram 5 – VibeFinder User Journey

```mermaid
flowchart LR
    Welcome["1. Open VibeFinder Welcome Page"] --> Occasion["2. Select Occasion Preference (e.g., Date Night, Family Outing)"]
    Occasion --> Query["3. Enter Natural-Language Vibe Requirements"]
    Query --> Filters["4. Apply Optional Dataset Filters (Location, Cuisine, Budget, Rating)"]
    Filters --> Submit["5. Click Discover My Vibe (Loading State)"]
    Submit --> Results["6. Receive Up to 3 Grounded Restaurant Cards"]
    Results --> Explore["7. Explore Vibe DNA, Balanced Reviews & Vibe Truth Detector"]
    Explore --> Refine["8. View Hidden Gem / Vibe Rescue or Clear & Refine Filters"]
```

---

## 14. Error Handling and Fallback Mechanisms

| Failure Scenario | Detection | Fallback / User Experience |
| :--- | :--- | :--- |
| **Empty or Vague Query** | Query `< 3` chars and no occasion/filters selected | Return `needs_clarification` with clickable example prompts (e.g., *"Peaceful dinner for parents' anniversary"*). |
| **Zero Filter Matches** | SQLite filter query returns 0 candidates | Trigger **Vibe Rescue** explaining which filter eliminated results and offering a 1-click relaxed search. |
| **Groq API Timeout / Rate Limit (429 / 5xx)** | `httpx`/Groq SDK exception or timeout (`> 15s`) | Degrade gracefully: return the top 3 SQLite+ChromaDB ranked restaurants with raw retrieved positive/negative review excerpts and a friendly notice that AI summary is temporarily unavailable, plus a **Retry** button. |
| **Malformed Groq JSON** | `json.loads` / Pydantic validation failure | Retry once with stricter JSON instruction; if still invalid, fall back to deterministic evidence-only cards. |
| **Missing `GROQ_API_KEY` or Index Files** | Startup lifespan check | Fail fast on `/api/health` with clear server logs; return user-friendly 503 message on `/api/recommend`. |

---

## 15. Render Deployment Architecture

- **Service Type:** Render Web Service (Python 3.11+, Free Tier: 512 MB RAM, 0.1 CPU).
- **Repository Layout (Target):**
  - `app/` — FastAPI backend, retrieval, guardrails, Groq client
  - `static/` — Lightweight HTML/CSS/JS frontend served via FastAPI `StaticFiles`
  - `scripts/` — Offline ingestion & indexing scripts (not executed on Render boot)
  - `data/raw/` — Gitignored local cache of Hugging Face dataset
  - `data/vector_store/chroma_db/` — Prebuilt persistent ChromaDB collection (`vibefinder_restaurants`)
  - `data/processed/vibefinder.db` — Prebuilt SQLite metadata DB
  - `requirements.txt` — Pinned free/open-source dependencies (`fastapi`, `uvicorn`, `fastembed`, `chromadb`, `groq`, `pydantic`, `numpy`)
- **Build & Start Commands:**
  - **Build Command:** `pip install --no-cache-dir -r requirements.txt`
  - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
- **Secrets:** `GROQ_API_KEY` configured in Render Environment Variables; never committed to Git.
- **Cold Start:** Single Uvicorn worker opens the persistent ChromaDB client and lazy-loads `BAAI/bge-small-en-v1.5` (or warms it once) without rebuilding vectors at startup.

---

## 16. Memory and Performance Considerations

1. **512 MB RAM Budget Breakdown (Online):**
   - OS + Python + FastAPI + Uvicorn (1 worker): ~70–90 MB
   - FastEmbed (`BAAI/bge-small-en-v1.5` ONNX Runtime): ~110–140 MB
   - ChromaDB persistent HNSW + SQLite client (`40,771` 384-dim chunks): ~62.6 MB raw vectors + HNSW graph & client overhead (must be empirically profiled with `psutil` in Phase 9 to confirm `< 512 MB` total RSS).
   - SQLite page cache (disk-backed, `PRAGMA cache_size = -4000` → 4 MB): ~5–10 MB
   - Per-request buffers + Groq HTTP client: ~15–25 MB
   - **Estimated Peak Online RAM:** ~315–420 MB (within Render's 512 MB limit).
2. **Disk-Backed Text:** Review text and restaurant metadata live exclusively in SQLite on disk (`vibefinder.db`), never in Python lists/dicts in memory.
3. **Chunk Cap Strategy:** Deduplicating the 51,717 Hugging Face rows and capping review chunks per restaurant (`40,771` total chunks) keeps the ChromaDB collection compact without sacrificing sentiment diversity.
4. **Latency Budget:**
   - Query embedding (`bge-small-en-v1.5` on CPU): ~15–40 ms
   - ChromaDB cosine search: ~5–25 ms
   - SQLite indexed lookup: ~2–10 ms
   - Groq LLM inference (`llama-3.1-8b-instant`): ~400–1,200 ms
   - **Total End-to-End Response Time:** ~0.5–1.5 seconds.

---

## 17. Unresolved Dataset & Technical Assumptions

1. **Full-Dataset Profiling Pending (Phase 1):** We verified the exact schema (`17` columns), split (`train`, `51,717` rows), revision (`5738e9eda2fad49ad51c6e0ed26e761d9b947133`), and sample records from the Hugging Face Datasets Server. However, full-split aggregate statistics (exact deduplicated restaurant count, null percentages per column, distinct `location` / `listed_in(city)` values, and distribution of `reviews_list` lengths) have not yet been profiled and must be measured in Phase 1 before finalizing the per-restaurant chunk cap.
2. **Geographic Scope:** Sample records show Bangalore, India locations (`Banashankari`). Whether the full 51,717-row `train` split is exclusively Bangalore or includes other cities will be confirmed during Phase 1 profiling.
3. **Artifact Hosting & Render Memory Verification:** ChromaDB's persistent directory (`data/vector_store/chroma_db/`) and `vibefinder.db` sizes must be checked against GitHub's 100 MB file limit, and peak online RSS memory (FastAPI + FastEmbed + ChromaDB under `--workers 1`) must be empirically verified in Phase 9 before claiming Render 512 MB compatibility.
