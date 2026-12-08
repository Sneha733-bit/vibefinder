# VibeFinder Edge-Case and Failure-Handling Specification

> **Sources of Truth:** [ProblemStatement.md](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/ProblemStatement.md), [architecture.md](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/architecture.md), and [implementation.md](file:///c:/Users/Sneha/Desktop/Vibefinder2/docs/implementation.md) (root-level `ProblemStatement.txt` was not present in the workspace).

---

## Summary Index

| Category | Scope | Count |
| :--- | :--- | :---: |
| **A** | User Input | 7 |
| **B** | Dataset Integration (`ManikaSaini/zomato-restaurant-recommendation`) | 10 |
| **C** | Data Processing & Chunking | 6 |
| **D** | Embeddings (`FastEmbed`) & `ChromaDB` Indexing | 8 |
| **E** | Semantic Retrieval & Filtering | 7 |
| **F** | Groq & AI Generation | 8 |
| **G** | Recommendation Guardrails | 8 |
| **H** | Frontend & API | 7 |
| **I** | Deployment & Security (Render Free Tier) | 6 |
| **Total** | **All Categories (A–I)** | **67** |

---

## A. User Input

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-A01** | Empty search query | User submits `query=""` (or whitespace) with no occasion or filters selected. | Reject before embedding/FAISS/Groq; return HTTP `200` with `status: "needs_clarification"` and example prompts. | *"Tell us what kind of vibe or dining experience you're looking for (e.g., 'Peaceful dinner for a family outing')."* | Unit & API test (`POST /api/recommend` with `""`). | High |
| **EC-A02** | Very short or extremely long query | User enters 1–2 chars (`"ok"`) or > 1,000 chars. | If `< 3` chars and no occasion/filters, return `needs_clarification`. If `> 500` chars, truncate cleanly to 500 chars via Pydantic validator before embedding/Groq. | Short: *"Please add a few more words about the vibe you want."* Long: silently processed on first 500 chars with optional UI char counter. | Unit test (Pydantic schema bounds) & API test. | Medium |
| **EC-A03** | Unclear user requirements | Query is vague (`"good place"`, `"food"`). | Run retrieval if `>= 3` chars; if top similarity is weak or results lack clear match, trigger **Vibe Rescue** or suggest refining with occasion/location. | *"Your request is a bit broad—here are the closest review-backed matches, or try adding an occasion or location."* | E2E eval with vague prompts. | Medium |
| **EC-A04** | Unsupported language or mixed-language input | Query in non-English script or Hinglish (`"shaant jagah"`). | `BAAI/bge-small-en-v1.5` is English-centric; if semantic similarity `< threshold`, trigger **Vibe Rescue** without forcing poor matches. | *"We couldn't find strong English review matches for that phrasing. Try describing the vibe in English or selecting an occasion."* | Retrieval & E2E test with non-English/mixed strings. | Low |
| **EC-A05** | Contradictory preferences | User asks for *"quiet, peaceful place for a loud DJ party"* or *"cheap luxury fine dining"*. | Retrieve best candidates; instruct Groq + **Vibe Truth Detector** to highlight the trade-off and conflicting review evidence transparently. | Vibe Truth Detector caution: *"Reviews note lively/loud music, which conflicts with your request for a quiet setting."* | E2E & Guardrail eval test. | High |
| **EC-A06** | Invalid budget or rating filters | User/API sends `max_cost = -100` or `min_rating = 7.5` or non-numeric string. | Pydantic rejects negative cost or rating outside `0.0–5.0` with HTTP `422`; frontend constrains inputs to valid ranges. | *"Please enter a valid budget above 0 and a rating between 0 and 5."* | FastAPI `TestClient` validation test. | High |
| **EC-A07** | Occasion selected without additional requirements | User selects `"Birthday"` or `"Date night"` with empty query text. | Expand occasion into semantic intent cues (not a hard filter); evaluate suitability strictly from retrieved reviews, never treating occasion as guaranteed. | Displays up to 3 candidates with Vibe Truth Detector noting whether reviews actually mention suitability for that occasion. | API & E2E test (`query=""`, `occasion="Date night"`). | High |

---

## B. Dataset Integration

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-B01** | Hugging Face dataset unavailable | Hub outage or dataset removed/private. | Offline `fetch_dataset.py` fails fast with clear error; if `data/raw/` cache exists, log warning and allow offline rebuild from verified cache only. | N/A (Offline pipeline); online service continues using prebuilt `data/processed/`. | Mocked `datasets.load_dataset` failure test. | High |
| **EC-B02** | Network failure during dataset fetching | Connection drop mid-download of ~547 MB `train` split. | Use `huggingface_hub` resume-capable download with exponential backoff (3 retries); do not write partial files as complete. | Offline CLI error: *"Dataset fetch failed after 3 retries; check network and rerun `fetch_dataset.py`."* | Mocked `ConnectionError` / timeout test. | High |
| **EC-B03** | Dataset schema changes | Upstream revision adds, removes, or changes column dtypes. | `inspect_dataset.py` validates against expected 17 columns; abort pipeline on missing required columns (`name`, `reviews_list`, `location`, `cuisines`, `rate`, `approx_cost(for two people)`). | Offline CLI error listing missing/changed columns; live artifacts remain untouched. | Unit test with mutated schema fixture. | Critical |
| **EC-B04** | Missing or renamed columns | Upstream renames `approx_cost(for two people)` or `reviews_list`. | Schema check fails before cleaning/indexing; never silently fall back to legacy CSV or invent column mappings. | Offline CLI error: *"Required column `<col>` not found in `train` split."* | Unit test with missing-column DataFrame/dict fixture. | Critical |
| **EC-B05** | Empty `train` split | Dataset returns `0` rows. | Abort ingestion immediately before overwriting `vibefinder.db` or `index.faiss`. | Offline CLI error: *"Fetched `train` split contains 0 rows; aborting rebuild."* | Unit test with empty dataset mock. | High |
| **EC-B06** | Duplicate restaurant records | Same restaurant appears across multiple `listed_in(type)` / `listed_in(city)` rows. | Deterministic `restaurant_id` (`sha256(norm_name|norm_address)`) groups duplicates, unions unique reviews, and merges listing tags. | Users never see duplicate restaurants in recommendations. | Unit test on duplicate-row fixture. | Critical |
| **EC-B07** | Missing restaurant names or review text | Row has `name=None/""` or `reviews_list="[]"`. | Drop rows with empty `name`; keep restaurants with empty `reviews_list` flagged `review_count=0` (never fabricate reviews). | If matched by metadata, UI states: *"Customer review evidence is unavailable for this restaurant."* | Unit test on null-field records. | High |
| **EC-B08** | Malformed records | Unescaped quotes in `reviews_list`, `\r\n` in `phone`, or corrupt strings. | `parse_reviews()` catches `SyntaxError`, runs regex fallback, logs count in `cleaning_report.json`, and continues without crashing. | No impact on user; malformed fields stored as `NULL` rather than guessed. | Unit test with malformed `reviews_list` strings. | High |
| **EC-B09** | Dataset loading interrupted | User kills `fetch_dataset.py` or power loss mid-run. | Write to staging directory/temp cache; never mark `dataset_manifest.json` complete until full `51,717` rows (or split total) verify. | Offline CLI prompts clean re-run; live `data/processed/` unaffected. | Interrupted-process simulation test. | Medium |
| **EC-B10** | Dataset cache unavailable | `data/raw/` deleted or unreadable when running offline scripts. | Detect missing cache and automatically re-fetch from Hugging Face `train` split (never fall back to old local CSV). | Offline log: *"Cache missing; fetching `ManikaSaini/zomato-restaurant-recommendation` from Hugging Face."* | Integration test with empty `data/raw/`. | Medium |

---

## C. Data Processing

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-C01** | No usable restaurant information | Record has only `name` and nulls for `cuisines`, `location`, `rate`, `approx_cost`, `reviews_list`. | Store in SQLite with `NULL` fields (`review_count=0`); exclude from review-evidence claims or mark insufficient evidence. | *"Limited dataset details available for this restaurant."* | Unit test on sparse restaurant record. | Medium |
| **EC-C02** | Reviews with only positive or only negative signals | All parsed reviews for a restaurant are `>= 4.0` or all `< 2.5`. | Tag chunks accurately (`positive` or `negative`); never invent missing counterpart sentiment. | If no negative reviews exist: *"No negative review signals found in retrieved reviews."* | Unit & guardrail test on single-sentiment fixture. | High |
| **EC-C03** | Empty or extremely long reviews | Review text is `""`, `"good"`, or `> 5,000` chars. | Drop reviews `< 20` chars; split/truncate individual overly long reviews at ~1,500 chars per chunk window so embeddings stay focused. | User sees concise, readable review excerpts. | Unit test on boundary-length review strings. | Medium |
| **EC-C04** | Duplicate reviews | Identical review text repeated across duplicate Zomato listings. | Deduplicate normalized review texts per `restaurant_id` before chunking. | Prevents inflated evidence counts or repetitive quotes in UI. | Unit test with repeated review tuples. | High |
| **EC-C05** | Invalid metadata | `rate="NEW"`, `rate="-"`, `approx_cost="invalid"`, `votes=-1`. | Store `NULL` for numeric `rate_num`/`approx_cost_num` while preserving raw string; never coerce `'NEW'` to `0.0` or `4.0`. | UI displays `"Rating: NEW / Not yet rated"` or `"Unavailable in dataset"`. | Unit test on `parse_rate` / `parse_cost`. | High |
| **EC-C06** | Restaurant ID collisions | Two distinct restaurants share the same `name` in different areas, or `address` is null. | Include normalized `address` (with `canonical_url` fallback) in `sha256` key; verify uniqueness check during cleaning. | Distinct restaurants remain separate; no merged wrong addresses. | Unit test with same-name, different-address rows. | High |

---

## D. Embeddings and ChromaDB

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-D01** | Embedding model download failure | Offline startup or Hugging Face CDN error when loading `BAAI/bge-small-en-v1.5`. | Retry 3 times; if still failing, fail cleanly with explicit error log (or pre-cache ONNX model during build). | `/api/health` returns `503`; `/api/recommend` returns friendly service-unavailable message. | Mocked FastEmbed init failure test. | Critical |
| **EC-D02** | Embedding generation failure | Corrupted input text (e.g., invalid surrogates) or ONNX runtime error. | Sanitize UTF-8 strings offline; online catch exception, log stack trace without crashing server, and return `503` with retry prompt. | *"We had trouble processing your search right now. Please try again."* | Unit test with invalid Unicode / mocked runtime error. | High |
| **EC-D03** | Incorrect embedding dimensions | Model mismatch (e.g., 768-dim vs expected `384`). | Assert `vec.shape[-1] == 384` both during offline `build_index.py` and online `retriever.py`. | Fails fast with dimension mismatch error rather than corrupting collection. | Unit test asserting `384` dim & L2 norm `1.0`. | Critical |
| **EC-D04** | Missing or corrupted ChromaDB store | `data/vector_store/chroma_db/` or `vibefinder_restaurants` collection missing/corrupted. | Raise `CorruptedVectorStoreError` on startup/query; mark service unready on `/api/health`. | HTTP `503`: *"Search vector store is temporarily unavailable. Please try again shortly."* | Startup test with missing ChromaDB directory. | Critical |
| **EC-D05** | Vector store and metadata database mismatch | ChromaDB collection built from old dataset while `vibefinder.db` is from new dataset (`collection.count() != COUNT(chunks)`). | Startup check compares `collection.count()` vs SQLite `chunks` count; rebuilds update both together. | Startup warns/aborts—never serves mismatched restaurant IDs. | Integration test with mismatched DB/collection counts. | Critical |
| **EC-D06** | Interrupted indexing | Offline `build_index.py` killed halfway through 40,771 chunks. | Checkpoint every 2,000 chunks (`checkpoint_state.json`); resume using idempotent `collection.upsert` without duplicating records. | No duplicate chunk IDs; resumes cleanly from last checkpoint. | Checkpoint-resume test on small fixture. | Medium |
| **EC-D07** | Empty vector database | `collection.count() == 0`. | Startup validation fails/warns; retrieval returns empty candidate list triggering **Vibe Rescue** instead of crashing. | *"No restaurant data is currently indexed."* | Unit test with empty ChromaDB collection. | High |
| **EC-D08** | High memory usage | ChromaDB + FastEmbed + FastAPI exceeds Render 512 MB RAM target. | Offline uses batch size 64 + `gc.collect()`; online uses `--workers 1`, lazy FastEmbed, `PRAGMA cache_size = -4000`, and must be empirically profiled before claiming 512 MB compatibility. | Prevents 502/OOM crashes on Render. | Memory profiling test (`psutil` RSS `< 512 MB`). | Critical |

---

## E. Retrieval

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-E01** | No relevant restaurants found | Query topic doesn't exist in dataset (e.g., *"space-themed underwater dining"*). | Top similarity `< threshold`; bypass normal recommendations and trigger **Vibe Rescue** with closest alternatives or relaxation advice. | *"No strong match found for that exact vibe. Here are the closest options or try broadening your description."* | Retrieval & E2E test with out-of-domain query. | High |
| **EC-E02** | Low semantic similarity | All top-K ChromaDB cosine similarity scores below threshold. | Pre-LLM guardrail gate blocks forced recommendations and routes to **Vibe Rescue**. | Explains why no strong match was found and suggests adjusting preferences. | Unit test with mocked low similarity scores. | High |
| **EC-E03** | Duplicate restaurant results | Multiple review chunks from the same restaurant rank in top-K. | Group chunks by `restaurant_id`, aggregate scores per restaurant, and return each `restaurant_id` at most once. | Up to 3 distinct restaurants shown—never duplicates. | Unit test with 5 chunks from 1 restaurant. | Critical |
| **EC-E04** | Filters eliminate all results | User selects `location="Koramangala"` + `max_cost=100` + `min_rating=4.9`. | SQLite filter returns 0 rows; trigger **Vibe Rescue** identifying which filter(s) caused 0 matches and offering relaxed alternatives. | *"No restaurants matched all your filters (e.g., budget under ₹100 with 4.9+ rating). Try raising your budget or clearing a filter."* | API & SQLite filter test. | High |
| **EC-E05** | Missing metadata for requested filters | Restaurant has `approx_cost_num IS NULL` or `rate_num IS NULL` when user filters by cost/rating. | Exclude `NULL` rows from strict numeric filters rather than guessing values; optionally note count of unrated places if 0 matches. | Only verified matching restaurants are returned; unrated ones are not falsely included. | SQLite query unit test with `NULL` values. | High |
| **EC-E06** | Reviews unrelated to the user's experience | Restaurant matches cuisine/location, but reviews only discuss delivery packaging, not dine-in vibe. | Pass retrieved chunks to Groq + **Vibe Truth Detector**; mark `insufficient_evidence` for dine-in/occasion vibe. | *"Reviews mainly mention food/delivery and do not confirm the dine-in atmosphere."* | E2E & guardrail eval test. | High |
| **EC-E07** | Insufficient review evidence | Candidate restaurant has `0` or `1` short review. | Do not pad with generic praise; explicitly surface `missing_info` and lower ranking confidence vs. well-reviewed matches. | *"Only limited customer review evidence is available in the dataset for this restaurant."* | Unit & E2E test on low-review candidate. | High |

---

## F. Groq and AI Generation

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-F01** | Missing API key | `GROQ_API_KEY` not set in `.env` or Render env vars. | Startup logs clear warning/error; `/api/recommend` falls back to deterministic SQLite+ChromaDB evidence cards without calling Groq. | Displays ranked restaurants with raw review excerpts and note: *"AI summary is temporarily unavailable."* | Unit test with unset `GROQ_API_KEY`. | Critical |
| **EC-F02** | Invalid API key | `GROQ_API_KEY` revoked or malformed (`401 Unauthorized`). | Catch auth error, log server-side (never leak key), and degrade gracefully to deterministic evidence cards. | *"AI summary is temporarily unavailable; showing top review-backed matches directly."* | Mocked Groq `401` response test. | Critical |
| **EC-F03** | API rate limit | Groq free-tier TPM/RPM exceeded (`429 Too Many Requests`). | Catch `429`, optionally brief backoff or immediate fallback to deterministic evidence cards with **Retry** option. | *"High demand right now—showing direct review-backed matches. You can retry AI analysis in a moment."* | Mocked Groq `429` test. | High |
| **EC-F04** | API timeout | Groq takes `> 15s` to respond. | Enforce `15s` HTTP timeout; cancel request and return deterministic SQLite+ChromaDB fallback cards. | *"AI analysis timed out—showing direct review-backed matches."* | Mocked `TimeoutException` test. | High |
| **EC-F05** | Malformed AI response | Groq returns truncated text, non-JSON, or missing required keys. | Strip markdown fences, validate with Pydantic; retry once; if still invalid, use deterministic fallback cards. | User always receives valid structured cards, never a raw JSON error. | Unit test with broken JSON payloads. | High |
| **EC-F06** | Unsupported claims in generated recommendations | LLM says *"wheelchair accessible"*, *"great hygiene"*, or *"currently open / table available"*. | Post-LLM guardrail regex/policy filter strips prohibited live-availability, booking, safety, and unsupported facility claims. | Replaced with verified evidence or *"Not specified in dataset."* | Guardrail unit test with prohibited phrases. | Critical |
| **EC-F07** | AI invents restaurant facilities, ratings, prices, or experiences | LLM hallucinates `rate="4.8/5"` when SQLite has `"4.1/5"`, or invents a `restaurant_id`. | Drop unknown `restaurant_id`s; **overwrite** all metadata (`name`, `address`, `rate`, `cost`, `cuisines`, `book_table`) directly from SQLite. | User always sees exact dataset metadata. | Guardrail unit test with altered LLM metadata. | Critical |
| **EC-F08** | AI claims occasion suitability without evidence | LLM says *"Perfect for a birthday"* when no retrieved review mentions birthdays, celebrations, or group vibe. | System prompt + **Vibe Truth Detector** requires citing supporting review signals or flagging `insufficient_evidence`. | *"Dataset reviews do not specifically confirm suitability for this occasion."* | E2E eval with occasion + unrelated reviews. | Critical |

---

## G. Recommendation Guardrails

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-G01** | No positive review evidence | Candidate only has negative/mixed reviews. | Do not recommend as a strong match; either exclude or surface only in **Vibe Rescue** with explicit caution. | *"Available reviews highlight concerns; no strong positive evidence found."* | Guardrail unit test. | High |
| **EC-G02** | No negative review evidence | Retrieved reviews for a restaurant are all positive (`>= 4.0`). | Do not invent fake negatives; explicitly note absence of negative signals in the retrieved sample. | *"No negative review signals were found in the retrieved reviews."* | Guardrail unit test. | Medium |
| **EC-G03** | Conflicting customer opinions | Reviews praise food (`4.5`) but complain about noise/crowds/slow service (`2.0`). | Mandatory balanced summary: attach both positive and negative excerpts; trigger **Vibe Truth Detector** caution if conflict affects requested vibe. | *"Mixed signals: Reviewers praise the food, but some note slow service / noisy seating."* | Guardrail & E2E test. | Critical |
| **EC-G04** | Too few suitable restaurants | Only `1` or `2` restaurants pass similarity + filter thresholds. | Return only the `1` or `2` justified restaurants; **never** pad to 3 with weak matches. | *"Found 1 strong match for your request."* | Guardrail & API test (`len(recs) <= 3`). | Critical |
| **EC-G05** | Recommendations that do not match the occasion | User wants *"Peaceful anniversary dinner"*, but top food match is described as *"noisy, cramped college hangout"*. | **Vibe Truth Detector** marks `status: "caution"` and explains the mismatch prominently. | *"Caution: Reviews describe a noisy, crowded atmosphere, which may not fit a peaceful anniversary dinner."* | E2E eval test. | Critical |
| **EC-G06** | Hidden Gems without enough evidence | Low-vote restaurant has only 1 vague review. | Suppress **Hidden Gems** section (`hidden_gem = null`) rather than promoting an under-evidenced venue. | Hidden Gems section omitted cleanly when unsupported. | Unit test on Hidden Gems eligibility logic. | Medium |
| **EC-G07** | Vibe Rescue with no reasonable alternative | Strict filters + niche query yield 0 candidates even after soft relaxation. | Return `vibe_rescue` with `closest_alternatives: []`, explaining which filters blocked results and offering a **Clear Filters** action. | *"No restaurants in the dataset matched these combined criteria. Try clearing your location or budget filters."* | API & UI test. | High |
| **EC-G08** | Unsupported Vibe DNA attributes | Dataset lacks info on ambience or affordability for a restaurant (`reviews_list` empty, `approx_cost` null). | Populate only supported Vibe DNA fields and set unsupported ones to `"Unavailable in dataset"`. | Vibe DNA Card shows *"Ambience: Not enough review data"* instead of guessing. | Guardrail unit test. | High |

---

## H. Frontend and API

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-H01** | Backend unavailable | FastAPI server down or restarting (`502/503` or network error). | `fetch()` `catch` block stops loading spinner, preserves user's entered query/filters, and displays retry button. | *"Unable to reach VibeFinder right now. Please try again in a moment."* | Frontend mock-fetch error test. | High |
| **EC-H02** | API request timeout | Request exceeds frontend `AbortController` timeout (`25s`). | Abort `fetch()`, clear loading indicator, preserve inputs, and offer **Retry**. | *"The search is taking longer than expected. Please try again."* | Frontend `AbortController` test. | High |
| **EC-H03** | Invalid API response | Non-JSON `500` HTML page or unexpected schema returned. | Check `res.ok` and validate expected JSON keys before rendering; handle gracefully in `catch`. | *"Something went wrong while reading the results. Please retry."* | Frontend unit/integration test. | Medium |
| **EC-H04** | Loading state never completes | Unhandled JS exception inside `try` block before `finally`. | Always reset loading state inside `try { ... } finally { setLoading(false); }` and re-enable **Discover My Vibe** button. | Spinner always clears on success, error, or abort. | Code review + Playwright/manual UI test. | High |
| **EC-H05** | Empty recommendation results | `recommendations: []` and `vibe_rescue` present. | Render **Vibe Rescue** panel cleanly instead of an empty blank area or broken card grid. | Displays Vibe Rescue explanation and suggested filter adjustments. | Frontend rendering test. | High |
| **EC-H06** | Invalid filter combinations | User selects incompatible UI filters or stale filter value. | Backend applies filters safely; if 0 matches, returns **Vibe Rescue** with a 1-click **Clear Filters** button in UI. | *"No matches for this filter combination—clear filters to broaden your search."* | API + UI integration test. | Medium |
| **EC-H07** | Mobile layout problems | Narrow viewport (`320px–375px`) causes horizontal overflow on occasion chips or cards. | Responsive CSS (`flex-wrap`, single-column card stack `< 768px`, touch-friendly buttons `>= 44px`). | Clean vertical layout with no horizontal scrolling. | Browser DevTools responsive viewport check. | Medium |

---

## I. Deployment and Security

| ID | Scenario | Cause | Expected System Behavior | User-Facing Message / Fallback | Testing Method | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EC-I01** | Missing environment variables | `GROQ_API_KEY` omitted in Render Dashboard. | App boots in degraded mode (or `/api/health` reports `groq_configured: false`) without crashing; never falls back to hardcoded keys. | Recommendations fall back to deterministic SQLite+FAISS evidence cards. | Deployment smoke test without env var. | Critical |
| **EC-I02** | Render memory limit exceeded | RAM exceeds `512 MB` due to multiple workers or unindexed full dataset in RAM. | Enforce `--workers 1`, keep raw CSV offline, keep SQLite on disk, cap FAISS chunks `<= 100k`, and use `pip install --no-cache-dir`. | Prevents `502` OOM restarts on Render. | `psutil` RSS profiling + Render metrics check. | Critical |
| **EC-I03** | Missing persistent storage | Render free tier ephemeral disk resets; `data/processed/` missing if not in repo/build. | Bundle `data/processed/` in repo (or Git LFS / build-time artifact fetch) so every deploy starts with `index.faiss` and `vibefinder.db` present. | App boots ready without manual SSH/re-indexing. | Clean-clone build & boot test. | Critical |
| **EC-I04** | Cold start | Render free tier spins down after 15 min inactivity; next request takes 20–40s. | Keep `lifespan` startup lean (load prebuilt `.faiss` + ONNX model once); frontend uses `25–35s` timeout with friendly waking-up message. | *"Waking up VibeFinder server, please wait a moment..."* | Cold-start timing test on Render. | Medium |
| **EC-I05** | API key accidentally exposed | `GROQ_API_KEY` committed to `.env` or returned in error tracebacks. | `.gitignore` blocks `.env`; `config.py` marks key `SecretStr`; error handlers return generic messages without env dumps or raw stack traces. | Users never see API keys or internal stack traces. | `git status` / secret-scan check + error response test. | Critical |
| **EC-I06** | Excessive logs or sensitive user input in logs | Logging full review chunks, raw prompts, or PII on every request. | Log only request metadata (`status`, latency, candidate count, similarity range, error type) at `INFO` level; never log secrets or full user text in production. | No impact on user; keeps Render logs clean and privacy-safe. | Log output inspection during Phase 9 tests. | Medium |
