"""Tests for multilingual Speech-to-Text (Web Speech API) voice input."""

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


def _run_node_voice_script(script: str) -> dict:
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

function makeEl(id, extra = {{}}) {{
  const listeners = {{}};
  return {{
    id,
    value: extra.value || "",
    innerHTML: "",
    textContent: "",
    disabled: false,
    focused: false,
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
    querySelector: () => ({{ textContent: "" }}),
    querySelectorAll: () => [],
    focus() {{ this.focused = true; }},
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
  searchMicBtn: makeEl("searchMicBtn"),
  searchVoiceStatus: makeEl("searchVoiceStatus", {{ classes: ["hidden"] }}),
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
  chatbotMicBtn: makeEl("chatbotMicBtn"),
  chatbotVoiceStatus: makeEl("chatbotVoiceStatus", {{ classes: ["hidden"] }}),
  chatbotSendBtn: makeEl("chatbotSendBtn"),
  results: makeEl("results"),
  searchSection: makeEl("searchSection"),
  languageSelect: makeEl("languageSelect", {{ value: "en" }}),
}};

global.document = {{
  documentElement: {{ lang: "en" }},
  getElementById: (id) => elementsById[id] || null,
  querySelectorAll: () => [],
  addEventListener: () => {{}},
}};

const createdRecognitions = [];
class MockSpeechRecognition {{
  constructor() {{
    this.lang = "";
    this.interimResults = false;
    this.continuous = false;
    this.maxAlternatives = 1;
    this.started = false;
    this.stopped = false;
    this.aborted = false;
    createdRecognitions.push(this);
  }}
  start() {{
    this.started = true;
    if (this.onstart) this.onstart();
  }}
  stop() {{
    this.stopped = true;
    if (this.onend) this.onend();
  }}
  abort() {{
    this.aborted = true;
    if (this.onend) this.onend();
  }}
}}

global.window = {{
  VIBEFINDER_API_BASE: "",
  VibeFinderI18n: require("{i18n_js}"),
  SpeechRecognition: MockSpeechRecognition,
}};
global.localStorage = {{
  _store: {{}},
  getItem(k) {{ return this._store[k] || null; }},
  setItem(k, v) {{ this._store[k] = String(v); }},
}};

const fetchCalls = [];
global.fetch = async (url, opts) => {{
  fetchCalls.push({{ url, body: JSON.parse(opts.body) }});
  return {{
    ok: true,
    status: 200,
    json: async () => ({{ status: "ok", recommendations: [] }}),
  }};
}};

const app = require("{app_js}");
app.initInteractions();
app.initVoiceInput();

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


def test_voice_input_html_elements_present() -> None:
    """Both main search and chatbot inputs have mic buttons and status containers."""
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="searchMicBtn"' in html
    assert 'id="searchVoiceStatus"' in html
    assert 'id="chatbotMicBtn"' in html
    assert 'id="chatbotVoiceStatus"' in html
    assert html.count('data-voice-state="idle"') == 2


def test_voice_locales_and_multilingual_search_and_chat_flow() -> None:
    """Test all 8 speech locales, English/Kannada/Hindi/Tamil recognition, edit-before-send, and error handling."""
    res = _run_node_voice_script(
        """
        const locales = ["en", "kn", "hi", "ta", "te", "ml", "mr", "bn"].map((c) => app.getSpeechLocale(c));

        // 1. English voice input on main search -> interim results -> final result -> auto-stop -> user edits -> submits
        elementsById.searchMicBtn.dispatch("click");
        const rec1 = createdRecognitions[createdRecognitions.length - 1];
        const enStateListening = elementsById.searchMicBtn.getAttribute("data-voice-state");
        rec1.onresult({ results: [{ 0: { transcript: "romantic" }, isFinal: false }] });
        const enInterimVal = elementsById.queryInput.value;
        rec1.onspeechend();
        const enStateProcessing = elementsById.searchMicBtn.getAttribute("data-voice-state");
        rec1.onresult({ results: [{ 0: { transcript: "romantic candlelight dinner" }, isFinal: true }] });
        // Wait for 350ms auto-stop timer to call rec1.stop() and trigger onend -> idle
        await new Promise((r) => setTimeout(r, 420));
        const enAutoStopped = rec1.stopped;
        const enStateAfterEnd = elementsById.searchMicBtn.getAttribute("data-voice-state");
        const autoSentAfterVoice = fetchCalls.length;
        const queryValAfterVoice = elementsById.queryInput.value;
        const queryFocused = elementsById.queryInput.focused;
        elementsById.queryInput.value = queryValAfterVoice + " in Indiranagar";
        elementsById.searchForm.dispatch("submit");
        await new Promise((r) => setTimeout(r, 10));

        // 2. Switch to Kannada and test chatbot voice input
        app.applyLanguage("kn", true);
        elementsById.chatbotMicBtn.dispatch("click");
        const recKn = createdRecognitions[createdRecognitions.length - 1];
        recKn.onresult({ results: [{ 0: { transcript: "ಒಳ್ಳೆಯ ಊಟ ಮತ್ತು ಸುಂದರವಾದ ವಾತಾವರಣ" }, isFinal: true }] });
        const knChatbotVal = elementsById.chatbotInput.value;
        const knLocaleUsed = recKn.lang;

        // 3. Switching to Hindi while active updates recognition.lang, and clicking search mic stops chat mic first
        app.applyLanguage("hi", true);
        const hiUpdatedLang = recKn.lang;
        elementsById.searchMicBtn.dispatch("click");
        const chatRecAbortedOnSwitch = recKn.aborted;
        const recHi = createdRecognitions[createdRecognitions.length - 1];
        const hiLocaleUsed = recHi.lang;

        // 4. Clicking active mic again stops recording
        elementsById.searchMicBtn.dispatch("click");
        const stoppedOnSecondClick = recHi.stopped;

        // 5. Switch to Tamil and verify locale
        app.applyLanguage("ta", true);
        elementsById.chatbotMicBtn.dispatch("click");
        const recTa = createdRecognitions[createdRecognitions.length - 1];
        const taLocaleUsed = recTa.lang;

        // 6. Permission denied & unsupported browser handling
        recTa.onerror({ error: "not-allowed" });
        const permErrState = elementsById.chatbotMicBtn.getAttribute("data-voice-state");
        const permErrMsg = elementsById.chatbotVoiceStatus.textContent;

        app.applyLanguage("en", true);
        delete global.window.SpeechRecognition;
        delete global.window.webkitSpeechRecognition;
        elementsById.searchMicBtn.dispatch("click");
        const unsupportedState = elementsById.searchMicBtn.getAttribute("data-voice-state");
        const unsupportedMsg = elementsById.searchVoiceStatus.textContent;

        console.log(JSON.stringify({
          locales,
          enStateListening,
          enInterimVal,
          enStateProcessing,
          enAutoStopped,
          enStateAfterEnd,
          autoSentAfterVoice,
          queryValAfterVoice,
          queryFocused,
          submittedQuery: fetchCalls[0]?.body?.query,
          knLocaleUsed,
          knChatbotVal,
          hiUpdatedLang,
          chatRecAbortedOnSwitch,
          hiLocaleUsed,
          stoppedOnSecondClick,
          taLocaleUsed,
          permErrState,
          permErrMsg,
          unsupportedState,
          unsupportedMsg,
        }));
        """
    )

    assert res["locales"] == ["en-IN", "kn-IN", "hi-IN", "ta-IN", "te-IN", "ml-IN", "mr-IN", "bn-IN"]
    assert res["enStateListening"] == "listening"
    assert res["enInterimVal"] == "romantic"
    assert res["enStateProcessing"] == "processing"
    assert res["enAutoStopped"] is True
    assert res["enStateAfterEnd"] == "idle"
    assert res["autoSentAfterVoice"] == 0  # never auto-sends before user confirmation
    assert res["queryValAfterVoice"] == "romantic candlelight dinner"
    assert res["queryFocused"] is True
    assert res["submittedQuery"] == "romantic candlelight dinner in Indiranagar"
    assert res["knLocaleUsed"] == "kn-IN"
    assert "ಒಳ್ಳೆಯ ಊಟ" in res["knChatbotVal"]
    assert res["hiUpdatedLang"] == "hi-IN"
    assert res["chatRecAbortedOnSwitch"] is True
    assert res["hiLocaleUsed"] == "hi-IN"
    assert res["stoppedOnSecondClick"] is True
    assert res["taLocaleUsed"] == "ta-IN"
    assert res["permErrState"] == "error"
    assert len(res["permErrMsg"]) > 0
    assert res["unsupportedState"] == "error"
    assert "not supported" in res["unsupportedMsg"].lower()


def test_voice_recognized_query_reaches_backend_endpoints() -> None:
    """Recognized voice queries in English and Kannada work with /api/recommend and /api/chat."""
    r1 = RestaurantRetrievalResult(
        restaurant_id="r1",
        restaurant_name="Amber Kitchen",
        location="Koramangala",
        cuisine="North Indian",
        cost=900,
        rating=4.3,
        best_similarity=0.87,
        matched_chunk_count=1,
        has_sufficient_evidence=True,
        review_chunks=[
            RetrievedChunk(
                chunk_id="c1",
                chunk_type="review_evidence",
                document="Delicious food and peaceful ambience.",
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
            json={"query": "romantic candlelight dinner", "top_k": 3, "language": "en"},
        )
        assert rec_res.status_code == 200
        assert len(rec_res.json()["recommendations"]) == 1

        chat_res = client.post(
            "/api/chat",
            json={"message": "ಒಳ್ಳೆಯ ಊಟ ಮತ್ತು ಸುಂದರವಾದ ವಾತಾವರಣ", "language": "kn"},
        )
        assert chat_res.status_code == 200
        assert chat_res.json()["language"] == "kn"
        assert len(chat_res.json()["recommendations"]) == 1
