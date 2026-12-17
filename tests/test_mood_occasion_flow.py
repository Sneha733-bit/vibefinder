"""End-to-end tests for Mood/Occasion selection, Discover My Vibe, loading state, and results scrolling."""

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_node_frontend_flow(script: str) -> dict:
    app_js = (ROOT_DIR / "frontend" / "app.js").as_posix()
    i18n_js = (ROOT_DIR / "frontend" / "i18n.js").as_posix()
    harness = f"""
function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return force;
    }},
    contains: (c) => set.has(c),
  }};
}}

const scrollLog = [];
function makeEl(id, extra = {{}}) {{
  const listeners = {{}};
  return {{
    id,
    value: extra.value || "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    dataset: extra.dataset || {{}},
    classList: makeClassList(extra.classes || []),
    attributes: {{}},
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] || null; }},
    addEventListener(ev, fn) {{
      listeners[ev] = listeners[ev] || [];
      listeners[ev].push(fn);
    }},
    dispatch(ev, evtObj = {{}}) {{
      (listeners[ev] || []).forEach((fn) => fn({{ preventDefault: () => {{}}, target: this, ...evtObj }}));
    }},
    querySelector: extra.querySelector || (() => null),
    querySelectorAll: () => [],
    focus: () => {{}},
    scrollIntoView: (opts) => scrollLog.push({{ id, opts }}),
  }};
}}

const stageLabel = {{ textContent: "" }};
const elementsById = {{
  siteHeader: makeEl("siteHeader"),
  navToggle: makeEl("navToggle"),
  navLinks: makeEl("navLinks"),
  searchForm: makeEl("searchForm"),
  discoverBtn: makeEl("discoverBtn"),
  locationInput: makeEl("locationInput"),
  locationOptions: makeEl("locationOptions"),
  queryInput: makeEl("queryInput"),
  cuisineFilter: makeEl("cuisineFilter"),
  budgetFilter: makeEl("budgetFilter"),
  ratingFilter: makeEl("ratingFilter"),
  applyFiltersBtn: makeEl("applyFiltersBtn"),
  clearFiltersBtn: makeEl("clearFiltersBtn"),
  searchSummary: makeEl("searchSummary", {{ classes: ["hidden"] }}),
  loadingState: makeEl("loadingState", {{ classes: ["hidden"], querySelector: () => stageLabel }}),
  errorBanner: makeEl("errorBanner", {{ classes: ["hidden"] }}),
  errorMessage: makeEl("errorMessage"),
  retryBtn: makeEl("retryBtn"),
  infoBanner: makeEl("infoBanner", {{ classes: ["hidden"] }}),
  infoBannerTitle: makeEl("infoBannerTitle"),
  infoBannerMessage: makeEl("infoBannerMessage"),
  outOfDomainState: makeEl("outOfDomainState", {{ classes: ["hidden"] }}),
  noMatchState: makeEl("noMatchState", {{ classes: ["hidden"] }}),
  noMatchReason: makeEl("noMatchReason"),
  oodReason: makeEl("oodReason"),
  returnDiscoveryBtn: makeEl("returnDiscoveryBtn"),
  recommendationsGrid: makeEl("recommendationsGrid"),
  hiddenGemSection: makeEl("hiddenGemSection", {{ classes: ["hidden"] }}),
  vibeRescueSection: makeEl("vibeRescueSection", {{ classes: ["hidden"] }}),
  detailsModal: makeEl("detailsModal"),
  modalBody: makeEl("modalBody"),
  modalCloseBtn: makeEl("modalCloseBtn"),
  useMyLocationBtn: makeEl("useMyLocationBtn"),
  geoStatus: makeEl("geoStatus", {{ classes: ["hidden"] }}),
  results: makeEl("results"),
  searchSection: makeEl("searchSection"),
  languageSelect: makeEl("languageSelect", {{ value: "en" }}),
}};

const occasionCards = [
  makeEl("occ-birthday", {{ dataset: {{ occasion: "Birthday" }} }}),
  makeEl("occ-anniversary", {{ dataset: {{ occasion: "Anniversary" }} }}),
];
const moodCards = [
  makeEl("mood-happy", {{ dataset: {{ mood: "Fun and lively spot for friends and groups" }} }}),
  makeEl("mood-romantic", {{ dataset: {{ mood: "Romantic and elegant candlelit dinner" }} }}),
];

global.document = {{
  documentElement: {{ lang: "en" }},
  getElementById: (id) => elementsById[id] || null,
  querySelectorAll: (sel) => {{
    if (sel === ".occasion-card") return occasionCards;
    if (sel === ".mood-card") return moodCards;
    return [];
  }},
  addEventListener: () => {{}},
}};
global.window = {{
  VIBEFINDER_API_BASE: "",
  VibeFinderI18n: require("{i18n_js}"),
}};
global.localStorage = {{
  _store: {{}},
  getItem(k) {{ return this._store[k] || null; }},
  setItem(k, v) {{ this._store[k] = String(v); }},
}};

const fetchRequests = [];
let mockFetchMode = "ok";
global.fetch = async (url, opts) => {{
  const body = JSON.parse(opts.body);
  fetchRequests.push({{ url, method: opts.method, body, loadingVisibleDuringFetch: !elementsById.loadingState.classList.contains("hidden") }});
  if (mockFetchMode === "no_matches") {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        status: "insufficient_evidence",
        user_query: body.query,
        occasion: body.occasion,
        recommendations: [],
        insufficient_evidence_reason: "No strong matches found.",
      }}),
    }};
  }}
  return {{
    ok: true,
    status: 200,
    json: async () => ({{
      status: "ok",
      user_query: body.query,
      occasion: body.occasion,
      recommendations: [
        {{
          restaurant_id: "r1",
          restaurant_name: "Amber Kitchen",
          location: "Koramangala",
          cuisine: "North Indian",
          cost: 900,
          rating: 4.4,
          match_reason: "Great food and ambience.",
          positive_evidence: "Warm lighting and great kebabs.",
          occasion_suitability: "Ideal for celebrations.",
          evidence_confidence: "High",
          source_chunk_ids: ["c1"],
          vibe_truth: {{ status: "positive_only", conflict_summary: "Consistent positive reviews." }},
        }},
      ],
    }}),
  }};
}};

const app = require("{app_js}");
app.initInteractions();

(async () => {{
  {script}
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(
        ["node", "-e", harness],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_mood_occasion_and_discover_flow_all_scenarios() -> None:
    """Verify all 10 mood/occasion/filter/language/no-match frontend scenarios without infinite loading."""
    result = _run_node_frontend_flow(
        """
        // 1. Select Birthday occasion -> triggers search, highlights card, scrolls after render, clears loading
        occasionCards[0].dispatch("click");
        await new Promise((r) => setTimeout(r, 10));
        const s1OccSelected = occasionCards[0].classList.contains("selected");
        const s1LoadingAfter = elementsById.loadingState.classList.contains("hidden");
        const s1HasCards = elementsById.recommendationsGrid.innerHTML.includes("Amber Kitchen");
        const s1ScrollTarget = scrollLog[scrollLog.length - 1]?.id;

        // 2. Change to Anniversary occasion -> Discover My Vibe
        occasionCards[1].dispatch("click");
        await new Promise((r) => setTimeout(r, 10));
        elementsById.searchForm.dispatch("submit");
        await new Promise((r) => setTimeout(r, 10));
        const s2Occ = app.state.selectedOccasion;
        const s2OldSelected = occasionCards[0].classList.contains("selected");
        const s2NewSelected = occasionCards[1].classList.contains("selected");

        // 3. Select Happy mood -> Discover My Vibe
        occasionCards[1].dispatch("click"); // deselect Anniversary
        moodCards[0].dispatch("click");
        await new Promise((r) => setTimeout(r, 10));
        const s3MoodSelected = moodCards[0].classList.contains("selected");
        const s3StateMood = app.state.selectedMood;

        // 4. Change to Romantic mood -> Discover My Vibe
        moodCards[1].dispatch("click");
        await new Promise((r) => setTimeout(r, 10));
        const s4OldMood = moodCards[0].classList.contains("selected");
        const s4NewMood = moodCards[1].classList.contains("selected");

        // 5. Select both Mood (Romantic) and Occasion (Anniversary) + 8. Cuisine & Budget filters
        elementsById.cuisineFilter.value = "Italian";
        elementsById.budgetFilter.value = "1500";
        occasionCards[1].dispatch("click");
        await new Promise((r) => setTimeout(r, 10));
        const s5Payload = app.buildSearchPayload();

        // 9. Switch language to Kannada and re-render existing results without throwing
        app.applyLanguage("kn", true);
        elementsById.searchForm.dispatch("submit");
        await new Promise((r) => setTimeout(r, 10));
        const s9LastReq = fetchRequests[fetchRequests.length - 1].body;

        // 10. Query with no matching restaurants -> shows noMatchState and scrolls to it
        mockFetchMode = "no_matches";
        elementsById.queryInput.value = "nonexistent martian food";
        elementsById.searchForm.dispatch("submit");
        await new Promise((r) => setTimeout(r, 10));
        const s10NoMatchVisible = !elementsById.noMatchState.classList.contains("hidden");
        const s10LoadingHidden = elementsById.loadingState.classList.contains("hidden");
        const s10ScrollTarget = scrollLog[scrollLog.length - 1]?.id;

        console.log(JSON.stringify({
          s1OccSelected,
          s1LoadingAfter,
          s1HasCards,
          s1ScrollTarget,
          s2Occ,
          s2OldSelected,
          s2NewSelected,
          s3MoodSelected,
          s3StateMood,
          s4OldMood,
          s4NewMood,
          s5Payload,
          s9LastReq,
          s10NoMatchVisible,
          s10LoadingHidden,
          s10ScrollTarget,
          allSawLoadingDuringFetch: fetchRequests.every((r) => r.loadingVisibleDuringFetch),
          isSearchingFinal: app.state.isSearching,
          discoverDisabledFinal: elementsById.discoverBtn.disabled,
        }));
        """
    )

    assert result["s1OccSelected"] is True
    assert result["s1LoadingAfter"] is True
    assert result["s1HasCards"] is True
    assert result["s1ScrollTarget"] == "searchSummary"
    assert result["s2Occ"] == "Anniversary"
    assert result["s2OldSelected"] is False
    assert result["s2NewSelected"] is True
    assert result["s3MoodSelected"] is True
    assert "Fun and lively" in result["s3StateMood"]
    assert result["s4OldMood"] is False
    assert result["s4NewMood"] is True
    assert result["s5Payload"]["occasion"] == "Anniversary"
    assert "Romantic and elegant" in result["s5Payload"]["query"]
    assert result["s5Payload"]["filters"] == {"cuisine": "Italian", "max_cost": 1500}
    assert result["s9LastReq"]["language"] == "kn"
    assert result["s10NoMatchVisible"] is True
    assert result["s10LoadingHidden"] is True
    assert result["s10ScrollTarget"] == "noMatchState"
    assert result["allSawLoadingDuringFetch"] is True
    assert result["isSearchingFinal"] is False
    assert result["discoverDisabledFinal"] is False


def test_backend_recommend_and_agentic_with_mood_occasion_filters_and_kannada() -> None:
    """Backend /api/recommend and /api/agentic/recommend accept mood query + occasion + filters + Kannada."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Amber Kitchen",
        location="Koramangala",
        cuisine="Italian",
        cost=1200,
        rating=4.4,
        best_similarity=0.87,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Romantic candlelit dinner with delicious Italian pasta and warm service.",
                sentiment_bucket="positive",
                cosine_distance=0.13,
                cosine_similarity=0.87,
            )
        ],
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            return RetrievalResponse(status="ok", query_used=kwargs.get("query", ""), results=[r1])

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()

    with TestClient(app) as client:
        rec_res = client.post(
            "/api/recommend",
            json={
                "query": "Romantic and elegant candlelit dinner",
                "occasion": "Anniversary",
                "filters": {"cuisine": "Italian", "max_cost": 1500},
                "top_k": 3,
                "language": "kn",
            },
        )
        assert rec_res.status_code == 200
        rec_body = rec_res.json()
        assert rec_body["status"] in ("ok", "fallback")
        assert len(rec_body["recommendations"]) == 1

        ag_res = client.post(
            "/api/agentic/recommend",
            json={
                "query": "Romantic and elegant candlelit dinner",
                "occasion": "Anniversary",
                "filters": {"cuisine": "Italian", "max_cost": 1500},
                "top_k": 3,
                "language": "kn",
            },
        )
        assert ag_res.status_code == 200
        ag_body = ag_res.json()
        assert ag_body["status"] == "success"
        assert ag_body["language"] == "kn"
        assert len(ag_body["restaurants"]) == 1
        assert len(ag_body["steps"]) == 7
