"""Tests for Restaurant Sharing (GET /api/restaurants/{id}, WhatsApp, Copy) and Favorites."""

import json
import sqlite3
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_node_share_fav_script(script: str) -> dict:
    app_js = (ROOT_DIR / "frontend" / "app.js").as_posix()
    i18n_js = (ROOT_DIR / "frontend" / "i18n.js").as_posix()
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
    children,
    dataset: {{}},
    classList: makeClassList(extra.classes || []),
    attributes: {{}},
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] || null; }},
    addEventListener(ev, fn) {{ listeners[ev] = listeners[ev] || []; listeners[ev].push(fn); }},
    dispatch(ev, evtObj = {{}}) {{ (listeners[ev] || []).forEach((fn) => fn({{ preventDefault: () => {{}}, target: this, ...evtObj }})); }},
    appendChild(child) {{ children.push(child); return child; }},
    remove() {{ this.removed = true; }},
    closest: () => null,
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
  shareModal: makeEl("shareModal", {{ classes: ["hidden"] }}),
  shareModalBody: makeEl("shareModalBody"),
  shareModalCloseBtn: makeEl("shareModalCloseBtn"),
  favoritesGrid: makeEl("favoritesGrid", {{ classes: ["hidden"] }}),
  favoritesEmptyState: makeEl("favoritesEmptyState"),
  favCountBadge: makeEl("favCountBadge"),
  exploreFromFavsBtn: makeEl("exploreFromFavsBtn"),
  vfToast: makeEl("vfToast", {{ classes: ["hidden"] }}),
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
  introOverlay: makeEl("introOverlay"),
}};

const store = {{}};
global.localStorage = {{
  getItem: (k) => (k in store ? store[k] : null),
  setItem: (k, v) => {{ store[k] = String(v); }},
}};

const copyBtn = makeEl("copyShareLinkBtn");
const nativeBtn = makeEl("nativeShareBtn");
elementsById.copyShareLinkBtn = copyBtn;
elementsById.nativeShareBtn = nativeBtn;

global.document = {{
  body: makeEl("body"),
  documentElement: {{ lang: "en" }},
  getElementById: (id) => elementsById[id] || null,
  querySelectorAll: () => [],
  createElement: () => makeEl("div"),
  addEventListener: () => {{}},
}};

let copiedText = "";
let nativeShared = null;
global.navigator = {{
  clipboard: {{ writeText: async (txt) => {{ copiedText = txt; }} }},
  share: async (payload) => {{ nativeShared = payload; }},
}};
global.window = {{
  VIBEFINDER_API_BASE: "",
  VibeFinderI18n: require("{i18n_js}"),
  location: {{ origin: "https://vibefinder.example", search: "" }},
}};

global.fetch = async (url) => {{
  if (String(url).includes("bad_id_999")) {{
    return {{ ok: false, status: 404, json: async () => ({{ detail: "Not found" }}) }};
  }}
  return {{
    ok: true,
    status: 200,
    json: async () => ({{
      restaurant_id: "r_share_1",
      restaurant_name: "Amber Kitchen",
      rating: 4.5,
      cost: 1200,
      cuisine: "North Indian",
      location: "Indiranagar",
      address: "100 Feet Road, Indiranagar, Bengaluru",
      positive_evidence: "Warm lighting and great food.",
      google_maps_url: "https://www.google.com/maps/search/?api=1&query=Amber+Kitchen",
    }}),
  }};
}};

const app = require("{app_js}");
app.initFavoritesAndSharing();

(async () => {{
  {script}
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip())


def test_share_and_favorites_html_present() -> None:
    """Navbar Favorites link, dedicated Favorites section, empty state, and Share modal exist in index.html."""
    html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="navFavoritesLink"' in html
    assert 'id="favCountBadge"' not in html
    assert 'id="favorites"' in html
    assert 'id="favoritesEmptyState"' in html
    assert "No favourites yet ❤️" in html
    assert "Explore restaurants and save the places you love!" in html
    assert 'id="exploreFromFavsBtn"' in html
    assert 'id="favoritesGrid"' in html
    assert 'id="shareModal"' in html
    assert 'id="vfToast"' in html


def test_backend_shareable_restaurant_endpoint_real_sqlite() -> None:
    """GET /api/restaurants/{id} returns verified SQLite data and 404 on missing/invalid IDs."""
    db_path = ROOT_DIR / "data" / "processed" / "vibefinder.db"
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    row = conn.execute("SELECT restaurant_id, name FROM restaurants LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    real_id, real_name = row[0], row[1]

    app = create_app(settings=Settings(_env_file=None, GROQ_API_KEY=None))
    with TestClient(app) as client:
        ok_res = client.get(f"/api/restaurants/{real_id}")
        assert ok_res.status_code == 200
        body = ok_res.json()
        assert body["restaurant_id"] == real_id
        assert body["restaurant_name"] == real_name
        assert body["google_maps_url"] is not None

        not_found = client.get("/api/restaurants/nonexistent_9999")
        assert not_found.status_code == 404

        invalid = client.get("/api/restaurants/bad$id")
        assert invalid.status_code == 404

    # Health endpoint exposes non-localhost PUBLIC_BASE_URL and blocks localhost
    app_pub = create_app(settings=Settings(_env_file=None, PUBLIC_BASE_URL="https://vibefinder.onrender.com/"))
    with TestClient(app_pub) as client_pub:
        assert client_pub.get("/health").json()["public_base_url"] == "https://vibefinder.onrender.com"

    app_local = create_app(settings=Settings(_env_file=None, PUBLIC_BASE_URL="http://127.0.0.1:8000"))
    with TestClient(app_local) as client_local:
        assert client_local.get("/health").json()["public_base_url"] is None


def test_favorites_persistence_dedup_share_modal_and_deeplink_via_node() -> None:
    """Test Favorites add/remove/dedup/reload, WhatsApp/Copy/Native share, and valid/invalid deep-links."""
    res = _run_node_share_fav_script(
        """
        const emptyInitially = !elementsById.favoritesEmptyState.classList.contains("hidden");
        const r1 = { restaurant_id: "r1", restaurant_name: "Amber Kitchen", rating: 4.5, cost: 1000, location: "Indiranagar", cuisine: "North Indian" };
        const r2 = { restaurant_id: "r2", restaurant_name: "Roof Garden", rating: 4.3, cost: 1400, location: "Koramangala", cuisine: "Continental" };

        // Add r1 & verify toast + persistence + no duplicates
        const added1 = app.toggleFavoriteRestaurant(r1);
        const toastAdd = elementsById.vfToast.textContent;
        app.saveFavorites([r1, r1]); // attempt duplicate save
        const dedupCount = app.loadFavorites().length;

        // Add r2 -> multiple saved
        app.toggleFavoriteRestaurant(r2);
        const twoCount = app.loadFavorites().length;
        const gridVisible = !elementsById.favoritesGrid.classList.contains("hidden");

        // Remove r1 & r2 -> back to empty state
        app.toggleFavoriteRestaurant(r1);
        const toastRemove = elementsById.vfToast.textContent;
        app.toggleFavoriteRestaurant(r2);
        const emptyAfterRemove = !elementsById.favoritesEmptyState.classList.contains("hidden");

        // Share URL + WhatsApp (Direct Google Maps format) + Share Modal + Copy + Native Share
        const frosting = {
          restaurant_id: "r_frost",
          restaurant_name: "Frosting Flavours",
          rating: 3.8,
          cost: 150,
          address: "Tower 5, Prestige Tranquility, Budigere Cross, Whitefield, Bangalore",
        };
        const spicy = {
          restaurant_id: "r_spicy",
          restaurant_name: "Spicy & Sweet Bites",
          rating: 4.2,
          cost: 400,
          address: "12th Main, Indiranagar, Bengaluru",
          google_maps_url: "https://www.google.com/maps/search/?api=1&query=Spicy+%26+Sweet+Bites%2C+12th+Main%2C+Indiranagar%2C+Bengaluru",
        };
        const waMsg = app.buildWhatsAppMessage(frosting);
        const mapsUrlFrost = app.buildRestaurantGoogleMapsUrl(frosting);
        const mapsUrlSpicy = app.buildRestaurantGoogleMapsUrl(spicy);
        const waMsgSpicy = app.buildWhatsAppMessage(spicy);
        const shareUrl = app.buildShareUrl(r1);
        const waUrl = app.buildWhatsAppShareUrl(frosting);
        const tgUrl = app.buildTelegramShareUrl(frosting);
        app.openShareModal(r1);
        const shareModalOpen = !elementsById.shareModal.classList.contains("hidden");
        const shareHtml = elementsById.shareModalBody.innerHTML;
        copyBtn.dispatch("click");
        nativeBtn.dispatch("click");
        await new Promise((r) => setTimeout(r, 15));

        // Works locally without PUBLIC_BASE_URL because Google Maps URL is used directly
        global.window.location.origin = "http://127.0.0.1:8000";
        app.state.publicBaseUrl = null;
        const localShareUrl = app.buildShareUrl(frosting);
        const localMapsUrl = app.buildRestaurantGoogleMapsUrl(frosting);
        app.openShareModal(frosting);
        const localModalHtml = elementsById.shareModalBody.innerHTML;
        const localStillHasWaAndTg = localModalHtml.includes("api.whatsapp.com/send") && localModalHtml.includes("t.me/share/url");
        global.window.location.origin = "https://vibefinder.example";

        // Deep-link valid & invalid
        global.window.location.search = "?restaurant=r_share_1";
        const deepValid = await app.handleSharedRestaurantParam();
        const sharedCardHtml = elementsById.recommendationsGrid.innerHTML;

        global.window.location.search = "?restaurant=bad_id_999";
        const deepInvalid = await app.handleSharedRestaurantParam();
        const invalidBannerVisible = !elementsById.errorBanner.classList.contains("hidden");

        console.log(JSON.stringify({
          emptyInitially,
          added1,
          toastAdd,
          dedupCount,
          twoCount,
          gridVisible,
          toastRemove,
          emptyAfterRemove,
          shareUrl,
          mapsUrlFrost,
          mapsUrlSpicy,
          waMsg,
          waMsgSpicy,
          waUrl,
          tgUrl,
          localShareUrl,
          localMapsUrl,
          localStillHasWaAndTg,
          shareModalOpen,
          hasWaInModal: shareHtml.includes("https://api.whatsapp.com/send?text="),
          hasTgInModal: shareHtml.includes("https://t.me/share/url?"),
          copiedText,
          nativeSharedUrl: nativeShared?.url || null,
          deepValid,
          hasSharedName: sharedCardHtml.includes("Amber Kitchen"),
          deepInvalid,
          invalidBannerVisible,
        }));
        """
    )

    assert res["emptyInitially"] is True
    assert res["added1"] is True
    assert res["toastAdd"] == "Added to Favorites ❤️"
    assert res["dedupCount"] == 1
    assert res["twoCount"] == 2
    assert res["gridVisible"] is True
    assert res["toastRemove"] == "Removed from Favorites"
    assert res["emptyAfterRemove"] is True
    assert res["shareUrl"] == "https://vibefinder.example/?restaurant=r1"
    expected_frost_maps = (
        "https://www.google.com/maps/search/?api=1&query="
        "Frosting%20Flavours%2C%20Tower%205%2C%20Prestige%20Tranquility%2C%20Budigere%20Cross%2C%20Whitefield%2C%20Bangalore"
    )
    assert res["mapsUrlFrost"] == expected_frost_maps
    assert res["mapsUrlSpicy"] == "https://www.google.com/maps/search/?api=1&query=Spicy+%26+Sweet+Bites%2C+12th+Main%2C+Indiranagar%2C+Bengaluru"
    assert "🍽️ Check out this restaurant!" in res["waMsg"]
    assert "Restaurant: Frosting Flavours" in res["waMsg"]
    assert "⭐ Rating: 3.8/5" in res["waMsg"]
    assert "💰 Price: ₹150 for two" in res["waMsg"]
    assert "📍 Address: Tower 5, Prestige Tranquility, Budigere Cross, Whitefield, Bangalore" in res["waMsg"]
    assert "🗺️ Open Location in Google Maps:" in res["waMsg"]
    assert expected_frost_maps in res["waMsg"]
    assert "vibefinder.example" not in res["waMsg"]
    assert "127.0.0.1" not in res["waMsg"]
    assert res["mapsUrlSpicy"] in res["waMsgSpicy"]
    assert "\ufffd" not in res["waMsg"]
    assert res["waUrl"].startswith("https://api.whatsapp.com/send?text=")
    assert res["tgUrl"].startswith("https://t.me/share/url?")
    assert res["hasTgInModal"] is True
    assert res["localShareUrl"] is None
    assert res["localMapsUrl"] == expected_frost_maps
    assert res["localStillHasWaAndTg"] is True
    assert res["shareModalOpen"] is True
    assert res["hasWaInModal"] is True
    assert res["copiedText"] == "https://www.google.com/maps/search/?api=1&query=Amber%20Kitchen%2C%20Indiranagar"
    assert res["nativeSharedUrl"] == "https://www.google.com/maps/search/?api=1&query=Amber%20Kitchen%2C%20Indiranagar"
    assert res["deepValid"] is True
    assert res["hasSharedName"] is True
    assert res["deepInvalid"] is False
    assert res["invalidBannerVisible"] is True
