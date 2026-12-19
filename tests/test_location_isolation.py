"""Tests for strict location extraction and geographic isolation across all pipelines."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.agentic import AgenticRecommendRequest
from app.services.agent_orchestrator import AgentOrchestrator
from app.services.location_intelligence import extract_location_intent, matches_requested_location
from app.services.retrieval_service import (
    RestaurantRetrievalResult,
    RetrievalResponse,
    RetrievedChunk,
)


def _make_rest(
    rid: str,
    name: str,
    location: str | None,
    address: str | None,
    city: str | None,
    review: str = "Great food and birthday celebration.",
    similarity: float = 0.88,
) -> RestaurantRetrievalResult:
    return RestaurantRetrievalResult(
        restaurant_id=rid,
        restaurant_name=name,
        location=location,
        address=address,
        listed_in_city=city,
        cuisine="North Indian",
        cost=1000,
        rating=4.3,
        best_similarity=similarity,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id=f"c_{rid}",
                chunk_type="review_evidence",
                document=review,
                sentiment_bucket="positive",
                cosine_distance=round(1.0 - similarity, 4),
                cosine_similarity=similarity,
            )
        ],
    )


def test_location_extraction_multilingual_and_general_queries() -> None:
    """Location extraction works across English, Kannada, Hindi, Tamil, and returns None for general queries."""
    assert extract_location_intent("I want a hotel in Ooty.") == "Ooty"
    assert extract_location_intent("Find restaurants in Ooty.") == "Ooty"
    assert extract_location_intent("I want a hotel in Mysore.") == "Mysore"
    assert extract_location_intent("Suggest birthday restaurants near Indiranagar.") == "Indiranagar"
    assert extract_location_intent("Show restaurants in Bangalore.") == "Bangalore"
    assert extract_location_intent("ಊಟಿಯಲ್ಲಿ ರೆಸ್ಟೋರೆಂಟ್ ಹುಡುಕಿ") == "Ooty"
    assert extract_location_intent("ऊटी में रेस्टोरेंट खोजें") == "Ooty"
    assert extract_location_intent("ஊட்டியில் உணவகம்") == "Ooty"
    assert extract_location_intent("Best romantic dinner for anniversary") is None
    assert extract_location_intent("Find restaurants with good food under ₹1000") is None


def test_location_matching_isolation_and_missing_address() -> None:
    """Bengaluru never matches Ooty/Mysore; missing addresses never satisfy an explicit location."""
    assert matches_requested_location("Ooty", "Seshadripuram", "Palace Road, Bengaluru", "Bengaluru") is False
    assert matches_requested_location("Mysore", "Indiranagar", "100 Feet Road, Bangalore", "Bangalore") is False
    assert matches_requested_location("Ooty", None, None, None) is False
    assert matches_requested_location("Bangalore", "Indiranagar", "100 Feet Road, Indiranagar, Bengaluru", "Bengaluru") is True
    assert matches_requested_location("Indiranagar", "Indiranagar", "100 Feet Road, Bengaluru", "Bengaluru") is True
    assert matches_requested_location(None, None, None, None) is True


def test_ooty_and_mysore_never_return_bengaluru_across_chatbot_agentic_and_recommend() -> None:
    """Ooty/Mysore queries reject Bengaluru restaurants across /api/chat, /api/agentic/recommend, and /api/recommend."""
    bengaluru_hotel = _make_rest(
        "r_blr",
        "Hype - Shangri-La Hotel",
        location="Palace Road",
        address="Palace Road, Bengaluru",
        city="Bengaluru",
        review="Luxury hotel dining with great food and birthday celebration.",
        similarity=0.92,
    )
    indiranagar_spot = _make_rest(
        "r_ind",
        "Indiranagar Celebration Kitchen",
        location="Indiranagar",
        address="100 Feet Road, Indiranagar, Bangalore",
        city="Bangalore",
        review="Great birthday party and cozy ambience.",
        similarity=0.87,
    )
    missing_addr_spot = _make_rest(
        "r_missing",
        "Mystery Place",
        location=None,
        address=None,
        city=None,
        review="Great food and birthday party.",
        similarity=0.90,
    )

    class _FakeRetriever:
        def retrieve(self, **kwargs):
            # Simulate a retriever returning Bengaluru + missing-address candidates regardless of filter
            return RetrievalResponse(
                status="ok",
                query_used=kwargs.get("query", ""),
                results=[bengaluru_hotel, indiranagar_spot, missing_addr_spot],
            )

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    app.state.retriever = _FakeRetriever()

    with TestClient(app) as client:
        # 1. Ooty in chatbot -> must NOT return Bengaluru
        chat_ooty = client.post("/api/chat", json={"message": "I want a hotel in Ooty."})
        assert chat_ooty.status_code == 200
        assert chat_ooty.json()["recommendations"] == []
        assert "Ooty" in chat_ooty.json()["reply"]

        # 2. Mysore in /api/agentic/recommend -> must NOT return Bengaluru
        ag_mysore = client.post("/api/agentic/recommend", json={"query": "I want a hotel in Mysore."})
        assert ag_mysore.status_code == 200
        assert ag_mysore.json()["status"] == "no_matches"
        assert ag_mysore.json()["restaurants"] == []
        assert "Mysore" in ag_mysore.json()["message"]

        # 3. Ooty + Birthday in /api/recommend -> must NOT return Bengaluru
        rec_ooty_bday = client.post("/api/recommend", json={"query": "Find a birthday restaurant in Ooty."})
        assert rec_ooty_bday.status_code == 200
        assert rec_ooty_bday.json()["status"] == "insufficient_evidence"
        assert rec_ooty_bday.json()["recommendations"] == []
        assert "Ooty" in rec_ooty_bday.json()["insufficient_evidence_reason"]

        # 4. Bangalore query -> returns eligible Bengaluru restaurants, excludes missing_addr_spot
        ag_blr = client.post("/api/agentic/recommend", json={"query": "Show restaurants in Bangalore."})
        assert ag_blr.status_code == 200
        blr_names = [r["name"] for r in ag_blr.json()["restaurants"]]
        assert "Hype - Shangri-La Hotel" in blr_names
        assert "Indiranagar Celebration Kitchen" in blr_names
        assert "Mystery Place" not in blr_names

        # 5. Locality + Birthday -> returns Indiranagar birthday restaurant only
        ag_ind = client.post("/api/agentic/recommend", json={"query": "Suggest birthday restaurants near Indiranagar."})
        assert ag_ind.status_code == 200
        ind_names = [r["name"] for r in ag_ind.json()["restaurants"]]
        assert ind_names == ["Indiranagar Celebration Kitchen"]

        # 6. General query without location -> returns matches normally
        ag_gen = client.post("/api/agentic/recommend", json={"query": "Best birthday restaurant"})
        assert ag_gen.status_code == 200
        assert ag_gen.json()["status"] == "success"
        assert len(ag_gen.json()["restaurants"]) >= 1


def test_real_chromadb_ooty_query_returns_zero_bengaluru_restaurants() -> None:
    """Integration test against real ChromaDB: 'I want a hotel in Ooty.' must not return Bengaluru."""
    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "I want a hotel in Ooty."})
        assert res.status_code == 200
        body = res.json()
        assert body["recommendations"] == []
        assert "ooty" in body["reply"].lower()


def test_real_chromadb_hotel_in_bangalore_returns_bengaluru_restaurants() -> None:
    """Integration test against real ChromaDB: 'I want hotel in Bangalore' returns valid Bengaluru matches."""
    assert extract_location_intent("I want hotel in Bangalore") == "Bangalore"
    assert matches_requested_location("Bangalore", location="Banashankari") is True
    assert matches_requested_location("Bengaluru", location="Koramangala") is True

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    with TestClient(app) as client:
        res = client.post("/api/chat", json={"message": "I want hotel in Bangalore"})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert len(body["recommendations"]) >= 1


def test_chatbot_single_submission_and_single_no_match_message_via_node() -> None:
    """Verify duplicate submit/Enter/Send/re-init never creates duplicate API calls or duplicate chat messages."""
    import json
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    app_js = (root / "frontend" / "app.js").as_posix()
    i18n_js = (root / "frontend" / "i18n.js").as_posix()
    harness = f"""
function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {{
      if (force === undefined) {{ if (set.has(c)) {{ set.delete(c); return false; }} set.add(c); return true; }}
      if (force) set.add(c); else set.delete(c); return force;
    }},
    contains: (c) => set.has(c),
  }};
}}

function makeEl(id, extra = {{}}) {{
  const listeners = {{}};
  const children = [];
  return {{
    id,
    value: extra.value || "",
    innerHTML: "",
    textContent: "",
    className: "",
    disabled: false,
    readOnly: false,
    scrollTop: 0,
    scrollHeight: 0,
    children,
    dataset: {{}},
    classList: makeClassList(extra.classes || []),
    attributes: {{}},
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] || null; }},
    addEventListener(ev, fn) {{ listeners[ev] = listeners[ev] || []; listeners[ev].push(fn); }},
    dispatch(ev, evtObj = {{}}) {{ (listeners[ev] || []).forEach((fn) => fn({{ preventDefault: () => {{}}, target: this, ...evtObj }})); }},
    appendChild(child) {{ children.push(child); return child; }},
    get firstElementChild() {{ return {{ innerHTML: this.innerHTML, className: "chat-no-results-card" }}; }},
    remove() {{ this.removed = true; }},
    querySelector: () => null,
    querySelectorAll: () => [],
    focus: () => {{}},
    scrollIntoView: () => {{}},
  }};
}}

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
  loadingState: makeEl("loadingState", {{ classes: ["hidden"] }}),
  errorBanner: makeEl("errorBanner", {{ classes: ["hidden"] }}),
  errorMessage: makeEl("errorMessage"),
  retryBtn: makeEl("retryBtn"),
  infoBanner: makeEl("infoBanner", {{ classes: ["hidden"] }}),
  infoBannerTitle: makeEl("infoBannerTitle"),
  infoBannerMessage: makeEl("infoBannerMessage"),
  outOfDomainState: makeEl("outOfDomainState", {{ classes: ["hidden"] }}),
  noMatchState: makeEl("noMatchState", {{ classes: ["hidden"] }}),
  recommendationsGrid: makeEl("recommendationsGrid"),
  hiddenGemSection: makeEl("hiddenGemSection", {{ classes: ["hidden"] }}),
  vibeRescueSection: makeEl("vibeRescueSection", {{ classes: ["hidden"] }}),
  detailsModal: makeEl("detailsModal"),
  modalBody: makeEl("modalBody"),
  modalCloseBtn: makeEl("modalCloseBtn"),
  chatbotToggleBtn: makeEl("chatbotToggleBtn"),
  chatbotPanel: makeEl("chatbotPanel"),
  chatbotCloseBtn: makeEl("chatbotCloseBtn"),
  chatbotBackBtn: makeEl("chatbotBackBtn"),
  chatbotResetBtn: makeEl("chatbotResetBtn"),
  chatbotMessages: makeEl("chatbotMessages"),
  chatbotMainOptions: makeEl("chatbotMainOptions"),
  chatbotQuickReplies: makeEl("chatbotQuickReplies"),
  chatbotForm: makeEl("chatbotForm"),
  chatbotInput: makeEl("chatbotInput"),
  chatbotSendBtn: makeEl("chatbotSendBtn"),
  languageSelect: makeEl("languageSelect", {{ value: "en" }}),
}};

global.document = {{
  documentElement: {{ lang: "en" }},
  getElementById: (id) => elementsById[id] || null,
  querySelectorAll: () => [],
  createElement: () => makeEl("div"),
  addEventListener: () => {{}},
}};
global.window = {{ VIBEFINDER_API_BASE: "", VibeFinderI18n: require("{i18n_js}") }};
global.localStorage = {{ getItem: () => null, setItem: () => {{}} }};

let apiCalls = 0;
global.fetch = async () => {{
  apiCalls += 1;
  await new Promise((r) => setTimeout(r, 15));
  return {{
    ok: true,
    status: 200,
    json: async () => ({{
      status: "insufficient_evidence",
      reply: "Sorry, I couldn't find verified restaurant matches in Ooty in our current dataset.",
      recommendations: [],
    }}),
  }};
}};

const app = require("{app_js}");
// Call initInteractions twice to verify duplicate event listeners are prevented
app.initInteractions();
app.initInteractions();

(async () => {{
  elementsById.chatbotInput.value = "I want a hotel in Ooty.";
  // Dispatch two rapid submits (e.g., Enter + Send button click)
  elementsById.chatbotForm.dispatch("submit");
  elementsById.chatbotForm.dispatch("submit");
  const disabledWhileInFlight = elementsById.chatbotSendBtn.disabled;
  await new Promise((r) => setTimeout(r, 40));

  const visibleChildren = elementsById.chatbotMessages.children.filter((c) => c && !c.removed);
  const userMsgs = visibleChildren.filter((c) => c.className.includes("chat-user"));
  const noMatchCards = visibleChildren.filter((c) => (c.innerHTML || "").includes("chat-no-results-card"));

  console.log(JSON.stringify({{
    apiCalls,
    disabledWhileInFlight,
    disabledAfterDone: elementsById.chatbotSendBtn.disabled,
    userMsgCount: userMsgs.length,
    noMatchCardCount: noMatchCards.length,
  }}));
}})();
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip())
    assert res["apiCalls"] == 1
    assert res["disabledWhileInFlight"] is True
    assert res["disabledAfterDone"] is False
    assert res["userMsgCount"] == 1
    assert res["noMatchCardCount"] == 1

