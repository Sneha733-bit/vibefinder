/* VibeFinder Frontend Application (Phase 8) */
const API_BASE = (typeof window !== "undefined" && window.VIBEFINDER_API_BASE) || "";

const state = {
  selectedOccasion: null,
  selectedMood: null,
  lastRecommendations: [],
  lastData: null,
  lastPayload: null,
  userCoords: null,
  availableCuisines: [],
  language: "en",
  isSearching: false,
  loadingStageTimer: null,
  isChatSubmitting: false,
  chatSessionId: "vf_" + Math.random().toString(36).slice(2, 10),
  chatContext: { location: null, occasion: null, cuisine: null, max_cost: null },
  publicBaseUrl: null,
  interactionsBound: false,
  chatbotBound: false,
};

const LANG_STORAGE_KEY = "vibefinder_language";

function getI18nApi() {
  if (typeof window !== "undefined" && window.VibeFinderI18n) {
    return window.VibeFinderI18n;
  }
  if (typeof require !== "undefined") {
    try {
      return require("./i18n.js");
    } catch {
      return null;
    }
  }
  return null;
}

function getI18nText(key, langOverride) {
  const api = getI18nApi();
  const lang = langOverride || state.language || "en";
  return api ? api.t(lang, key) : key;
}

function applyLanguage(lang, persist = true) {
  const api = getI18nApi();
  const normalized = api ? api.normalizeLanguage(lang) : "en";
  state.language = normalized;

  if (persist && typeof localStorage !== "undefined") {
    try {
      localStorage.setItem(LANG_STORAGE_KEY, normalized);
    } catch {
      // Ignore storage restrictions
    }
  }

  if (typeof document === "undefined") return normalized;

  document.documentElement.lang = normalized;
  const select = document.getElementById("languageSelect");
  if (select && select.value !== normalized) {
    select.value = normalized;
  }

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.getAttribute("data-i18n");
    if (!key) return;
    const translated = getI18nText(key, normalized);
    if (key === "mood_title" && translated.includes("Mood")) {
      node.innerHTML = translated.replace("Mood", '<span class="text-amber">Mood</span>');
    } else {
      node.textContent = translated;
    }
  });

  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    const key = node.getAttribute("data-i18n-placeholder");
    if (key) node.setAttribute("placeholder", getI18nText(key, normalized));
  });

  if (el.chatbotToggleBtn) {
    const tip = getI18nText("chat_tooltip", normalized);
    el.chatbotToggleBtn.setAttribute("data-tooltip", tip);
    el.chatbotToggleBtn.setAttribute("title", tip);
    el.chatbotToggleBtn.setAttribute("aria-label", tip);
  }

  updateVoiceLanguage(normalized);

  if (state.lastData && state.lastPayload) {
    renderSummary(state.lastData, state.lastPayload);
    renderRecommendations(state.lastData);
  }
  return normalized;
}

function initLanguage() {
  let saved = "en";
  if (typeof localStorage !== "undefined") {
    try {
      saved = localStorage.getItem(LANG_STORAGE_KEY) || "en";
    } catch {
      saved = "en";
    }
  }
  applyLanguage(saved, false);

  const select = document.getElementById("languageSelect");
  if (select) {
    select.addEventListener("change", (e) => {
      applyLanguage(e.target.value, true);
    });
  }
}

function formatLocationDisplay(item) {
  if (item.address && String(item.address).trim()) {
    return String(item.address).trim();
  }
  if (item.location && String(item.location).trim()) {
    return `Locality: ${String(item.location).trim()}`;
  }
  return "Location unavailable";
}

function buildGoogleMapsUrl(item) {
  const verifiedLocation =
    (item.address && String(item.address).trim()) ||
    (item.location && String(item.location).trim()) ||
    "";
  if (!verifiedLocation) return null;
  const parts = [item.restaurant_name, verifiedLocation].filter(
    (p) => p && String(p).trim()
  );
  const query = parts.join(", ");
  return `https://www.google.com/maps/search/?${new URLSearchParams({ api: "1", query }).toString()}`;
}

function buildGoogleMapsDirectionsUrl(item, userCoords) {
  if (!userCoords) return null;
  let destination = "";
  if (
    item.latitude !== null &&
    item.latitude !== undefined &&
    item.longitude !== null &&
    item.longitude !== undefined
  ) {
    destination = `${item.latitude},${item.longitude}`;
  } else {
    const parts = [item.restaurant_name, item.address || item.location || ""].filter(
      (p) => p && String(p).trim()
    );
    destination = parts.join(", ");
  }
  if (!destination) return null;
  return `https://www.google.com/maps/dir/?api=1&origin=${encodeURIComponent(
    `${userCoords.lat},${userCoords.lng}`
  )}&destination=${encodeURIComponent(destination)}`;
}

const OCCASION_IMAGES = {
  "Birthday": "/static/assets/friends-cafe.jpg",
  "Anniversary": "/static/assets/romantic-dinner.jpg",
  "Vacation / Trip": "/static/assets/rooftop-lounge.jpg",
  "Family outing": "/static/assets/family-dining.jpg",
  "Friends' meetup": "/static/assets/friends-cafe.jpg",
  "Date night": "/static/assets/romantic-dinner.jpg",
  "Casual dining": "/static/assets/family-dining.jpg",
  "Business meeting": "/static/assets/hero-dining.jpg",
  "Other / Custom": "/static/assets/rooftop-lounge.jpg",
};

const el =
  typeof document !== "undefined"
    ? {
        header: document.getElementById("siteHeader"),
  navToggle: document.getElementById("navToggle"),
  navLinks: document.getElementById("navLinks"),
  searchForm: document.getElementById("searchForm"),
  locationInput: document.getElementById("locationInput"),
  locationOptions: document.getElementById("locationOptions"),
  queryInput: document.getElementById("queryInput"),
  searchMicBtn: document.getElementById("searchMicBtn"),
  searchVoiceStatus: document.getElementById("searchVoiceStatus"),
  cuisineFilter: document.getElementById("cuisineFilter"),
  budgetFilter: document.getElementById("budgetFilter"),
  ratingFilter: document.getElementById("ratingFilter"),
  applyFiltersBtn: document.getElementById("applyFiltersBtn"),
  clearFiltersBtn: document.getElementById("clearFiltersBtn"),
  searchSummary: document.getElementById("searchSummary"),
  loadingState: document.getElementById("loadingState"),
  errorBanner: document.getElementById("errorBanner"),
  errorMessage: document.getElementById("errorMessage"),
  retryBtn: document.getElementById("retryBtn"),
  infoBanner: document.getElementById("infoBanner"),
  infoBannerTitle: document.getElementById("infoBannerTitle"),
  infoBannerMessage: document.getElementById("infoBannerMessage"),
  outOfDomainState: document.getElementById("outOfDomainState"),
  oodReason: document.getElementById("oodReason"),
  returnDiscoveryBtn: document.getElementById("returnDiscoveryBtn"),
  recommendationsGrid: document.getElementById("recommendationsGrid"),
  hiddenGemSection: document.getElementById("hiddenGemSection"),
  vibeRescueSection: document.getElementById("vibeRescueSection"),
  detailsModal: document.getElementById("detailsModal"),
  modalBody: document.getElementById("modalBody"),
  modalCloseBtn: document.getElementById("modalCloseBtn"),
  shareModal: document.getElementById("shareModal"),
  shareModalBody: document.getElementById("shareModalBody"),
  shareModalCloseBtn: document.getElementById("shareModalCloseBtn"),
  favoritesGrid: document.getElementById("favoritesGrid"),
  favoritesEmptyState: document.getElementById("favoritesEmptyState"),
  favCountBadge: document.getElementById("favCountBadge"),
  exploreFromFavsBtn: document.getElementById("exploreFromFavsBtn"),
  vfToast: document.getElementById("vfToast"),
        useMyLocationBtn: document.getElementById("useMyLocationBtn"),
        geoStatus: document.getElementById("geoStatus"),
        chatbotToggleBtn: document.getElementById("chatbotToggleBtn"),
        chatbotPanel: document.getElementById("chatbotPanel"),
        chatbotCloseBtn: document.getElementById("chatbotCloseBtn"),
        chatbotBackBtn: document.getElementById("chatbotBackBtn"),
        chatbotResetBtn: document.getElementById("chatbotResetBtn"),
        chatbotMessages: document.getElementById("chatbotMessages"),
        chatbotMainOptions: document.getElementById("chatbotMainOptions"),
        chatbotQuickReplies: document.getElementById("chatbotQuickReplies"),
        chatbotForm: document.getElementById("chatbotForm"),
        chatbotInput: document.getElementById("chatbotInput"),
        chatbotMicBtn: document.getElementById("chatbotMicBtn"),
        chatbotVoiceStatus: document.getElementById("chatbotVoiceStatus"),
        chatbotSendBtn: document.getElementById("chatbotSendBtn"),
      }
    : {};

function cleanEvidenceText(text) {
  if (!text) return "";
  let s = String(text)
    .replace(/\s*\[[0-9a-z_-]{6,64}\]\s*/gi, " ")
    .replace(/â€™/g, "'")
    .replace(/â€˜/g, "'")
    .replace(/â€œ/g, '"')
    .replace(/â€\u009d/g, '"')
    .replace(/â€“/g, "–")
    .replace(/â€”/g, "—")
    .replace(/â€¦/g, "…")
    .replace(/â‚¹/g, "₹")
    .replace(/Â /g, " ")
    .replace(/Â/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();
  return s;
}

function summarizeEvidenceText(text, maxLen = 185) {
  const cleaned = cleanEvidenceText(text);
  if (!cleaned || cleaned.length <= maxLen) return cleaned;
  const sliced = cleaned.slice(0, maxLen).replace(/\s+\S*$/, "");
  return `${sliced || cleaned.slice(0, maxLen)}…`;
}

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function initScrollEffects() {
  window.addEventListener("scroll", () => {
    if (window.scrollY > 24) {
      el.header.classList.add("scrolled");
    } else {
      el.header.classList.remove("scrolled");
    }
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("revealed");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );

  document.querySelectorAll("[data-reveal]").forEach((node) => observer.observe(node));
}

function initNavigation() {
  el.navToggle.addEventListener("click", () => {
    const isOpen = el.navLinks.classList.toggle("open");
    el.navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  el.navLinks.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      el.navLinks.classList.remove("open");
      el.navToggle.setAttribute("aria-expanded", "false");
    });
  });
}

async function loadFilters() {
  try {
    const res = await fetch(`${API_BASE}/api/filters`);
    if (!res.ok) return;
    const data = await res.json();

    if (Array.isArray(data.locations)) {
      el.locationOptions.innerHTML = data.locations
        .map((loc) => `<option value="${escapeHtml(loc)}"></option>`)
        .join("");
    }
    if (Array.isArray(data.cuisines)) {
      state.availableCuisines = data.cuisines;
      const options = data.cuisines
        .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
        .join("");
      el.cuisineFilter.innerHTML = `<option value="">Any cuisine</option>${options}`;
    }
  } catch {
    // Non-blocking: user can still type location/query freely
  }
}

const LOADING_STAGES = [
  "Understanding your dining preferences...",
  "Searching customer reviews...",
  "Analyzing food and ambience...",
  "Verifying review evidence...",
  "Ranking restaurant matches...",
];

function setLoading(isLoading) {
  el.loadingState.classList.toggle("hidden", !isLoading);
  const discoverBtn = document.getElementById("discoverBtn");
  if (discoverBtn) discoverBtn.disabled = isLoading;
  if (el.applyFiltersBtn) el.applyFiltersBtn.disabled = isLoading;

  if (state.loadingStageTimer) {
    clearInterval(state.loadingStageTimer);
    state.loadingStageTimer = null;
  }

  const stageLabel = el.loadingState ? el.loadingState.querySelector(".loading-banner span:last-child") : null;
  if (isLoading) {
    if (el.searchSummary) el.searchSummary.classList.add("hidden");
    if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
    el.errorBanner.classList.add("hidden");
    el.infoBanner.classList.add("hidden");
    const noMatchState = document.getElementById("noMatchState");
    if (noMatchState) noMatchState.classList.add("hidden");
    el.recommendationsGrid.innerHTML = "";
    el.hiddenGemSection.classList.add("hidden");
    el.vibeRescueSection.classList.add("hidden");

    if (stageLabel) {
      let stageIdx = 0;
      stageLabel.textContent = LOADING_STAGES[0];
      state.loadingStageTimer = setInterval(() => {
        stageIdx = Math.min(stageIdx + 1, LOADING_STAGES.length - 1);
        stageLabel.textContent = LOADING_STAGES[stageIdx];
      }, 1600);
    }
  } else if (stageLabel) {
    stageLabel.textContent = LOADING_STAGES[0];
  }
}

function isValidImageUrl(url) {
  if (!url || typeof url !== "string") return false;
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/static/")) return true;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function pickFallbackImage(rec) {
  const cuisine = (rec.cuisine || "").toLowerCase();
  if (
    cuisine.includes("cafe") ||
    cuisine.includes("bakery") ||
    cuisine.includes("dessert") ||
    cuisine.includes("tea") ||
    cuisine.includes("coffee") ||
    cuisine.includes("ice cream")
  ) {
    return { src: "/static/assets/friends-cafe.jpg", label: "Cafe & Bakery Vibe" };
  }
  if (
    cuisine.includes("italian") ||
    cuisine.includes("continental") ||
    cuisine.includes("european") ||
    cuisine.includes("mediterranean") ||
    cuisine.includes("french")
  ) {
    return { src: "/static/assets/romantic-dinner.jpg", label: "Continental & Fine Dining" };
  }
  if (
    cuisine.includes("bar") ||
    cuisine.includes("pub") ||
    cuisine.includes("finger food") ||
    cuisine.includes("beverages")
  ) {
    return { src: "/static/assets/rooftop-lounge.jpg", label: "Lounge & Evening Vibe" };
  }
  if (
    cuisine.includes("indian") ||
    cuisine.includes("biryani") ||
    cuisine.includes("chinese") ||
    cuisine.includes("asian") ||
    cuisine.includes("mughlai") ||
    cuisine.includes("thai")
  ) {
    return { src: "/static/assets/family-dining.jpg", label: "Dining & Cuisine Vibe" };
  }
  return { src: "/static/assets/hero-dining.jpg", label: "Curated Dining Ambiance" };
}

function buildFallbackImageMarkup(rec) {
  const fb = pickFallbackImage(rec || {});
  const name = (rec && rec.restaurant_name) || "Restaurant";
  return `
    <img src="${fb.src}" alt="${escapeHtml(name)} – ${escapeHtml(fb.label)}" class="rec-fallback-img" loading="lazy" />
    <span class="rec-category-tag">${escapeHtml(fb.label)}</span>
  `;
}

function renderCardImageMarkup(rec) {
  const candidateUrl = rec.image_url || rec.photo_url || null;
  if (isValidImageUrl(candidateUrl)) {
    const cuisineAttr = escapeHtml(rec.cuisine || "");
    const nameAttr = escapeHtml(rec.restaurant_name || "Restaurant");
    return `<img src="${escapeHtml(candidateUrl)}" alt="${nameAttr}" loading="lazy" data-cuisine="${cuisineAttr}" onerror="window.handleCardImageError(this, '${nameAttr}')" />`;
  }
  return buildFallbackImageMarkup(rec);
}

function handleCardImageError(imgEl, restaurantName) {
  if (!imgEl || !imgEl.parentElement) return;
  const wrap = imgEl.parentElement;
  const ratingPill = wrap.querySelector(".rec-rating-pill");
  const pillHtml = ratingPill ? ratingPill.outerHTML : "";
  const cuisine = imgEl.getAttribute("data-cuisine") || "";
  wrap.innerHTML = buildFallbackImageMarkup({ restaurant_name: restaurantName, cuisine }) + pillHtml;
}

if (typeof window !== "undefined") {
  window.handleCardImageError = handleCardImageError;
}

function shouldShowOutOfDomainState(data) {
  const recs = data.recommendations || [];
  if (recs.length > 0) return false;
  const rescueAlts = data.vibe_rescue && Array.isArray(data.vibe_rescue.alternatives)
    ? data.vibe_rescue.alternatives
    : [];
  return rescueAlts.length === 0;
}

function renderSummary(data, payload) {
  const parts = [];
  if (payload.query) parts.push(`<strong>Query:</strong> "${escapeHtml(payload.query)}"`);
  if (payload.occasion) parts.push(`<strong>Occasion:</strong> ${escapeHtml(payload.occasion)}`);
  if (payload.filters?.location) parts.push(`<strong>Location:</strong> ${escapeHtml(payload.filters.location)}`);
  if (payload.filters?.cuisine) parts.push(`<strong>Cuisine:</strong> ${escapeHtml(payload.filters.cuisine)}`);
  if (payload.filters?.max_cost) parts.push(`<strong>Max Cost:</strong> ₹${escapeHtml(payload.filters.max_cost)}`);
  if (payload.filters?.min_rating) parts.push(`<strong>Min Rating:</strong> ${escapeHtml(payload.filters.min_rating)}+`);

  const recs = data.recommendations || [];
  const hasUnverifiedOccasion =
    Boolean(payload.occasion) &&
    recs.some((r) => (r.emotion_occasion?.suitability_status || "unknown") === "unknown");

  const statusLabel =
    recs.length === 0
      ? "No Perfect Match"
      : hasUnverifiedOccasion
      ? "Unverified Occasion Match"
      : data.status === "ok"
      ? "Grounded AI Match"
      : data.status === "fallback"
      ? "Deterministic Evidence Fallback"
      : "Limited Evidence";

  el.searchSummary.innerHTML = `
    <div>${parts.join(" &nbsp;•&nbsp; ") || "Active Search"}</div>
    <span class="pill-badge pill-aligned">${escapeHtml(statusLabel)}</span>
  `;
  el.searchSummary.classList.remove("hidden");
}

function renderRecommendations(data) {
  const recs = data.recommendations || [];
  state.lastRecommendations = recs;
  state.lastData = data;

  if (data.status === "fallback" && data.error_message) {
    el.infoBannerTitle.textContent = "Using Deterministic Evidence Fallback";
    el.infoBannerMessage.textContent = data.error_message;
    el.infoBanner.classList.remove("hidden");
  } else if (data.status === "insufficient_evidence" && data.insufficient_evidence_reason) {
    el.infoBannerTitle.textContent = "Insufficient Evidence for Strong Match";
    el.infoBannerMessage.textContent = data.insufficient_evidence_reason;
    el.infoBanner.classList.remove("hidden");
  }

  if (recs.length === 0) {
    el.recommendationsGrid.innerHTML = "";
    const noMatchState = document.getElementById("noMatchState");
    const noMatchReason = document.getElementById("noMatchReason");
    if (shouldShowOutOfDomainState(data)) {
      const isOod = (data.insufficient_evidence_reason || "").includes("designed to help you discover restaurants");
      if (isOod) {
        if (noMatchState) noMatchState.classList.add("hidden");
        if (el.oodReason) {
          el.oodReason.textContent =
            data.insufficient_evidence_reason ||
            "We couldn't find matching restaurant evidence for that request. Try one of these popular dining searches:";
        }
        if (el.outOfDomainState) el.outOfDomainState.classList.remove("hidden");
      } else {
        if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
        if (noMatchReason) {
          const customReason = (data.insufficient_evidence_reason || "").trim();
          noMatchReason.textContent =
            customReason && customReason.toLowerCase().includes("dataset")
              ? customReason
              : "We couldn't find a restaurant that closely matches your preferences. Try adjusting your location, relaxing your budget, or exploring a broader preference.";
        }
        if (noMatchState) noMatchState.classList.remove("hidden");
      }
    } else {
      if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
      if (noMatchState) noMatchState.classList.add("hidden");
    }
  } else {
    if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
    const noMatchState = document.getElementById("noMatchState");
    if (noMatchState) noMatchState.classList.add("hidden");
    el.recommendationsGrid.innerHTML = recs
      .map((rec, idx) => {
        const ratingText = rec.rating !== null && rec.rating !== undefined ? `${rec.rating} ★` : "Not rated";
        const costText = rec.cost !== null && rec.cost !== undefined ? `₹${rec.cost} for two` : "Cost unavailable";
        const truthStatus = rec.vibe_truth?.status || "aligned";
        const truthClass =
          truthStatus === "conflict_detected" || truthStatus === "negative_only"
            ? "pill-caution"
            : truthStatus === "insufficient_evidence"
            ? "pill-unknown"
            : "pill-aligned";
        const truthLabel =
          truthStatus === "conflict_detected"
            ? "⚖️ Conflicting Signals"
            : truthStatus === "positive_only"
            ? "✅ Positive Reviews"
            : truthStatus === "insufficient_evidence"
            ? "ℹ️ Limited Reviews"
            : "⚖️ Vibe Checked";

        const occStatus = rec.emotion_occasion?.suitability_status || "unknown";
        const occLevel = rec.emotion_occasion?.evidence_level || "none";
        const occName = rec.emotion_occasion?.occasion || state.lastPayload?.occasion || data.occasion;
        const occClass =
          occStatus === "aligned" ? "pill-aligned" : occStatus === "caution" ? "pill-caution" : "pill-unknown";
        const occBadgeText = occName
          ? occLevel === "explicit"
            ? `${occName}: Confirmed`
            : occLevel === "indirect"
            ? `${occName}: Indirect Suitability`
            : occStatus === "caution"
            ? `${occName}: Caution`
            : `${occName}: No Evidence`
          : "General Dining";

        const locationText = formatLocationDisplay(rec);
        const mapsUrl = buildGoogleMapsUrl(rec);
        const dirsUrl = buildGoogleMapsDirectionsUrl(rec, state.userCoords);

        return `
          <article class="rec-card animate-fade-up">
            <div class="rec-image-wrap">
              ${renderCardImageMarkup(rec)}
              <div class="rec-card-top-actions">
                <button type="button" class="card-icon-btn fav-heart-btn" data-restaurant-id="${escapeHtml(getRestaurantStableId(rec))}" data-favorited="${isFavoriteRestaurant(rec) ? "true" : "false"}" data-index="${idx}" title="${isFavoriteRestaurant(rec) ? "Remove from Favorites" : "Add to Favorites"}" aria-label="${isFavoriteRestaurant(rec) ? "Remove from Favorites" : "Add to Favorites"}">
                  ${heartIconSvg(isFavoriteRestaurant(rec))}
                </button>
                <button type="button" class="card-icon-btn share-btn" data-index="${idx}" title="Share restaurant" aria-label="Share restaurant">
                  ${shareIconSvg()}
                </button>
              </div>
              <span class="rec-rating-pill">${escapeHtml(ratingText)}</span>
            </div>
            <div class="rec-body">
              <div>
                <h3 class="rec-title">${escapeHtml(rec.restaurant_name)}</h3>
                <div class="rec-meta">
                  ${escapeHtml(rec.cuisine || "Cuisine unavailable")} • ${escapeHtml(costText)}
                </div>
              </div>

              <div class="location-row">
                <span class="loc-icon" aria-hidden="true">📍</span>
                <span>${escapeHtml(locationText)}</span>
              </div>

              <div class="badge-row">
                <span class="pill-badge ${truthClass}">${truthLabel}</span>
                <span class="pill-badge ${occClass}">${escapeHtml(occBadgeText)}</span>
              </div>

              <p style="margin:0; font-size:0.92rem;">${escapeHtml(rec.match_reason)}</p>

              <div class="evidence-box evidence-pos">
                <strong>${escapeHtml(getI18nText("card_pos_evidence"))}</strong>
                ${escapeHtml(summarizeEvidenceText(rec.positive_evidence) || "Not enough review evidence available yet.")}
              </div>

              ${
                rec.negative_evidence && !rec.negative_evidence.toLowerCase().startsWith("no negative review signals")
                  ? `<div class="evidence-box evidence-neg">
                      <strong>Negative Review Evidence</strong>
                      ${escapeHtml(summarizeEvidenceText(rec.negative_evidence))}
                    </div>`
                  : ""
              }

              ${
                rec.mixed_evidence
                  ? `<div class="evidence-box evidence-neg">
                      <strong>Mixed Review Evidence</strong>
                      ${escapeHtml(summarizeEvidenceText(rec.mixed_evidence))}
                    </div>`
                  : ""
              }

              ${
                rec.neutral_evidence
                  ? `<div class="evidence-box evidence-pos">
                      <strong>Neutral Review Evidence</strong>
                      ${escapeHtml(summarizeEvidenceText(rec.neutral_evidence))}
                    </div>`
                  : ""
              }

              <div class="rec-footer">
                <div class="card-actions-row">
                  <a href="${escapeHtml(mapsUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-maps">
                    ${escapeHtml(getI18nText("card_maps"))}
                  </a>
                  ${
                    dirsUrl
                      ? `<a href="${escapeHtml(dirsUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-soft">
                          Directions
                        </a>`
                      : ""
                  }
                </div>
                <button type="button" class="btn btn-soft view-details-btn" data-index="${idx}" style="width:100%;">
                  View Vibe DNA &amp; Details
                </button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    document.querySelectorAll(".view-details-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = state.lastRecommendations[Number(btn.dataset.index)];
        if (rec) openDetailsModal(rec);
      });
    });

    el.recommendationsGrid.querySelectorAll(".fav-heart-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = state.lastRecommendations[Number(btn.dataset.index)];
        if (rec) toggleFavoriteRestaurant(rec);
      });
    });

    el.recommendationsGrid.querySelectorAll(".share-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = state.lastRecommendations[Number(btn.dataset.index)];
        if (rec) openShareModal(rec);
      });
    });
  }

  // Hidden Gem
  if (data.hidden_gem) {
    const gem = data.hidden_gem;
    el.hiddenGemSection.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:start; gap:16px; flex-wrap:wrap;">
        <div>
          <span class="section-eyebrow">💎 Hidden Gem Discovered</span>
          <h3 style="margin-bottom:6px;">${escapeHtml(gem.restaurant_name)}</h3>
          <p style="margin:0 0 8px;">${escapeHtml(gem.location || "Location unavailable")} • ${escapeHtml(gem.cuisine || "Cuisine unavailable")} • ${gem.rating !== null && gem.rating !== undefined ? `${escapeHtml(gem.rating)} ★` : "Not rated"}</p>
          <p style="margin:0 0 6px;">${escapeHtml(gem.qualification_reason)}</p>
          <small style="color:var(--text-muted);">${escapeHtml(gem.limited_evidence_note)}</small>
        </div>
      </div>
    `;
    el.hiddenGemSection.classList.remove("hidden");
  }

  // Vibe Rescue
  if (data.vibe_rescue && data.vibe_rescue.triggered && Array.isArray(data.vibe_rescue.alternatives) && data.vibe_rescue.alternatives.length > 0) {
    const vr = data.vibe_rescue;
    const altsHtml = vr.alternatives
      .map(
        (alt) => `
          <div class="rescue-alt-card">
            <h4 style="margin:0 0 4px;">${escapeHtml(alt.restaurant_name)}</h4>
            <div style="font-size:0.84rem; color:var(--text-muted); margin-bottom:8px;">
              ${escapeHtml(alt.location || "Location unavailable")} • ${escapeHtml(alt.cuisine || "Cuisine unavailable")} • ${alt.rating !== null && alt.rating !== undefined ? `${escapeHtml(alt.rating)} ★` : "Not rated"}
            </div>
            <p style="font-size:0.88rem; margin:0 0 8px;">${escapeHtml(alt.mismatch_explanation)}</p>
            ${alt.positive_evidence ? `<div style="font-size:0.82rem; margin-bottom:4px;"><strong>Positive:</strong> ${escapeHtml(cleanEvidenceText(alt.positive_evidence))}</div>` : ""}
            ${alt.negative_evidence ? `<div style="font-size:0.82rem;"><strong>Caution:</strong> ${escapeHtml(cleanEvidenceText(alt.negative_evidence))}</div>` : ""}
          </div>
        `
      )
      .join("");

    el.vibeRescueSection.innerHTML = `
      <span class="section-eyebrow">🛟 Vibe Rescue</span>
      <h3 style="margin-bottom:8px;">Closest Evidence-Supported Alternatives</h3>
      <p style="margin:0 0 8px;">${escapeHtml(vr.reason)}</p>
      ${vr.suggested_relaxation ? `<p style="margin:0; color:var(--accent-gold); font-weight:600;">${escapeHtml(vr.suggested_relaxation)}</p>` : ""}
      ${altsHtml ? `<div class="rescue-alts-grid">${altsHtml}</div>` : ""}
    `;
    el.vibeRescueSection.classList.remove("hidden");
  }
}

function openDetailsModal(rec) {
  const dna = rec.vibe_dna;
  const truth = rec.vibe_truth;
  const themes = (dna?.main_experience_themes || []).map((t) => `<span class="pill-badge pill-aligned">${escapeHtml(t)}</span>`).join(" ");
  const evidenceCount = (rec.source_chunk_ids || []).length;

  el.modalBody.innerHTML = `
    <span class="section-eyebrow">🧬 Vibe DNA Card</span>
    <h2 id="modalTitle" style="margin-bottom:6px;">${escapeHtml(rec.restaurant_name)}</h2>
    <p style="color:var(--text-beige); margin-top:0;">
      📍 ${escapeHtml(formatLocationDisplay(rec))} • ${escapeHtml(rec.cuisine || "Cuisine unavailable")} •
      ${rec.cost ? `₹${escapeHtml(rec.cost)} for two` : "Cost unavailable"} •
      ${rec.rating !== null && rec.rating !== undefined ? `${escapeHtml(rec.rating)} ★` : "Not rated"}
      ${dna?.review_count !== null && dna?.review_count !== undefined ? ` • ${escapeHtml(dna.review_count)} unique reviews` : ""}
    </p>
    ${themes ? `<div class="badge-row" style="margin-bottom:14px;">${themes}</div>` : ""}
    <div class="evidence-box evidence-pos" style="margin-bottom:10px;">
      <strong>Positive Evidence</strong>
      ${escapeHtml(cleanEvidenceText(dna?.positive_evidence_summary || rec.positive_evidence))}
    </div>
    ${
      rec.negative_evidence
        ? `<div class="evidence-box evidence-neg" style="margin-bottom:10px;">
            <strong>Negative / Conflict Evidence</strong>
            ${escapeHtml(cleanEvidenceText(rec.negative_evidence))}
          </div>`
        : ""
    }
    <p><strong>Occasion Compatibility:</strong> ${escapeHtml(rec.occasion_suitability)}</p>
    ${truth ? `<p><strong>Vibe Truth Detector:</strong> ${escapeHtml(truth.conflict_summary)}</p>` : ""}
    <p><strong>Evidence Confidence:</strong> ${escapeHtml(rec.evidence_confidence)}</p>
    <p style="font-size:0.84rem; color:var(--text-beige);"><strong>Review Grounding:</strong> Based on ${escapeHtml(evidenceCount)} verified dataset excerpt${evidenceCount === 1 ? "" : "s"}.</p>
  `;
  el.detailsModal.classList.remove("hidden");
}

function closeDetailsModal() {
  el.detailsModal.classList.add("hidden");
}

function buildSearchPayload() {
  const filters = {};
  const loc = el.locationInput.value.trim();
  const cuisine = el.cuisineFilter.value.trim();
  const maxCostVal = el.budgetFilter.value.trim();
  const minRatingVal = el.ratingFilter.value.trim();

  if (loc) filters.location = loc;
  if (cuisine) filters.cuisine = cuisine;
  if (maxCostVal) filters.max_cost = Number(maxCostVal);
  if (minRatingVal) filters.min_rating = Number(minRatingVal);

  const rawQuery = el.queryInput.value.trim();
  const moodQuery = (state.selectedMood || "").trim();
  let combinedQuery = rawQuery;
  if (moodQuery) {
    if (!rawQuery) {
      combinedQuery = moodQuery;
    } else if (!rawQuery.toLowerCase().includes(moodQuery.toLowerCase())) {
      combinedQuery = `${rawQuery}. ${moodQuery}`;
    }
  }

  return {
    query: combinedQuery,
    occasion: state.selectedOccasion,
    filters: Object.keys(filters).length > 0 ? filters : null,
    top_k: 3,
    language: state.language || "en",
  };
}

function scrollToSearchResults(data) {
  const recs = data?.recommendations || [];
  let target = null;
  if (recs.length > 0) {
    target =
      el.searchSummary && !el.searchSummary.classList.contains("hidden")
        ? el.searchSummary
        : el.recommendationsGrid;
  } else if (el.outOfDomainState && !el.outOfDomainState.classList.contains("hidden")) {
    target = el.outOfDomainState;
  } else {
    const noMatchState = document.getElementById("noMatchState");
    if (noMatchState && !noMatchState.classList.contains("hidden")) {
      target = noMatchState;
    } else {
      target = document.getElementById("results");
    }
  }
  if (target && typeof target.scrollIntoView === "function") {
    target.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

async function runSearch() {
  if (state.isSearching) return;
  const payload = buildSearchPayload();
  state.lastPayload = payload;
  if (!payload.query && !payload.occasion) {
    el.errorMessage.textContent = "Please enter a dining vibe description or select a mood or occasion.";
    el.errorBanner.classList.remove("hidden");
    el.errorBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
    return;
  }

  state.isSearching = true;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25000);
  let renderedData = null;

  try {
    setLoading(true);
    const res = await fetch(`${API_BASE}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!res.ok) {
      let detail = `Server returned HTTP ${res.status}.`;
      try {
        const errJson = await res.json();
        if (errJson.detail) detail = errJson.detail;
      } catch {
        // ignore JSON parse failure on error page
      }
      throw new Error(detail);
    }

    const data = await res.json();
    renderSummary(data, payload);
    renderRecommendations(data);
    renderedData = data;
  } catch (err) {
    el.errorMessage.textContent =
      err.name === "AbortError"
        ? "The search took longer than expected. Please try again or refine your query."
        : err.message || "Unable to reach VibeFinder right now.";
    el.errorBanner.classList.remove("hidden");
  } finally {
    clearTimeout(timer);
    state.isSearching = false;
    setLoading(false);
  }

  if (renderedData) {
    scrollToSearchResults(renderedData);
  }
}

function initInteractions() {
  if (state.interactionsBound) return;
  state.interactionsBound = true;

  el.searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  el.applyFiltersBtn.addEventListener("click", () => runSearch());
  el.retryBtn.addEventListener("click", () => runSearch());

  el.clearFiltersBtn.addEventListener("click", () => {
    el.locationInput.value = "";
    el.cuisineFilter.value = "";
    el.budgetFilter.value = "";
    el.ratingFilter.value = "";
    state.selectedOccasion = null;
    state.selectedMood = null;
    document.querySelectorAll(".occasion-card").forEach((c) => c.classList.remove("selected"));
    document.querySelectorAll(".mood-card").forEach((c) => c.classList.remove("selected"));
  });

  document.querySelectorAll(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.selectedMood = null;
      document.querySelectorAll(".mood-card").forEach((c) => c.classList.remove("selected"));
      el.queryInput.value = chip.dataset.query || "";
      if (chip.dataset.occasion) {
        state.selectedOccasion = chip.dataset.occasion;
        document.querySelectorAll(".occasion-card").forEach((c) => {
          c.classList.toggle("selected", c.dataset.occasion === chip.dataset.occasion);
        });
      }
      runSearch();
    });
  });

  document.querySelectorAll(".occasion-card").forEach((card) => {
    card.addEventListener("click", () => {
      const occ = card.dataset.occasion || null;
      const already = state.selectedOccasion === occ;
      document.querySelectorAll(".occasion-card").forEach((c) => c.classList.remove("selected"));
      if (already) {
        state.selectedOccasion = null;
      } else {
        state.selectedOccasion = occ;
        card.classList.add("selected");
        runSearch();
      }
    });
  });

  document.querySelectorAll(".mood-card").forEach((card) => {
    card.addEventListener("click", () => {
      const mood = card.dataset.mood || null;
      const already = state.selectedMood === mood;
      document.querySelectorAll(".mood-card").forEach((c) => c.classList.remove("selected"));
      if (already) {
        state.selectedMood = null;
      } else {
        state.selectedMood = mood;
        card.classList.add("selected");
        runSearch();
      }
    });
  });

  el.modalCloseBtn.addEventListener("click", closeDetailsModal);
  el.detailsModal.addEventListener("click", (e) => {
    if (e.target === el.detailsModal) closeDetailsModal();
  });

  if (el.returnDiscoveryBtn) {
    el.returnDiscoveryBtn.addEventListener("click", () => {
      el.queryInput.value = "";
      if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
      const noMatchState = document.getElementById("noMatchState");
      if (noMatchState) noMatchState.classList.add("hidden");
      document.getElementById("searchSection").scrollIntoView({ behavior: "smooth" });
      el.queryInput.focus();
    });
  }

  if (el.useMyLocationBtn) {
    el.useMyLocationBtn.addEventListener("click", () => {
      if (!navigator.geolocation) {
        el.geoStatus.textContent = "Geolocation unavailable in this browser";
        el.geoStatus.classList.add("geo-error");
        el.geoStatus.classList.remove("hidden");
        return;
      }
      el.geoStatus.textContent = "Requesting location...";
      el.geoStatus.classList.remove("geo-error", "hidden");

      navigator.geolocation.getCurrentPosition(
        (pos) => {
          state.userCoords = {
            lat: pos.coords.latitude,
            lng: pos.coords.longitude,
          };
          el.geoStatus.textContent = "Location active for Google Maps directions";
          el.geoStatus.classList.remove("geo-error", "hidden");
          if (state.lastData) {
            renderRecommendations(state.lastData);
          }
        },
        () => {
          state.userCoords = null;
          el.geoStatus.textContent = "Location permission denied — Google Maps search still works";
          el.geoStatus.classList.add("geo-error");
          el.geoStatus.classList.remove("hidden");
        },
        { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 }
      );
    });
  }

  initChatbot();
}

const CHAT_OCCASION_MAP = {
  "Birthday": { backendOccasion: "Birthday", label: "Birthday" },
  "Anniversary": { backendOccasion: "Anniversary", label: "Anniversary" },
  "Date Night": { backendOccasion: "Date night", label: "Date Night" },
  "Family Gathering": { backendOccasion: "Family outing", label: "Family Gathering" },
  "Friends Get-together": { backendOccasion: "Friends' meetup", label: "Friends Get-together" },
  "Valentine's Day": { backendOccasion: "Date night", label: "Valentine's Day" },
};

const CHAT_MOOD_MAP = {
  "Cozy & Peaceful": {
    query: "Cozy and peaceful restaurant with calm ambience, comfortable seating, and relaxed atmosphere",
    description: "calm ambience, comfortable seating and a relaxed atmosphere",
  },
  "Romantic & Elegant": {
    query: "Romantic and elegant candlelit restaurant with warm lighting and intimate seating",
    description: "warm lighting, intimate tables and romantic ambiance",
  },
  "Lively & Energetic": {
    query: "Fun, lively and energetic restaurant for groups and upbeat dining",
    description: "upbeat energy, lively crowd and social group seating",
  },
  "Rooftop & Open Air": {
    query: "Rooftop, garden or open air outdoor dining restaurant with pleasant breeze",
    description: "rooftop views, open-air tables and outdoor seating",
  },
  "Luxury & Fine Dining": {
    query: "Luxury fine dining restaurant with attentive service and upscale ambiance",
    description: "attentive hospitality, refined interiors and upscale dining",
  },
};

const CHAT_BUDGET_MAP = {
  "Under ₹500": 500,
  "Under ₹800": 800,
  "Under ₹1,200": 1200,
  "Under ₹2,000": 2000,
  "Any Budget": null,
};

function createChatState() {
  return {
    flow: null,
    step: "welcome",
    occasion: null,
    occasionLabel: null,
    mood: null,
    partySize: null,
    cuisine: null,
    maxCost: null,
    location: null,
    budgetAsked: false,
  };
}

let chatState = createChatState();

function buildChatRecommendPayload(st) {
  const queryParts = [];
  if (st.mood && CHAT_MOOD_MAP[st.mood]) {
    queryParts.push(CHAT_MOOD_MAP[st.mood].query);
  } else if (st.occasionLabel) {
    queryParts.push(`Best restaurant experience for ${st.occasionLabel}`);
  }
  if (st.partySize && st.partySize !== "Skip") {
    queryParts.push(`for ${st.partySize}`);
  }
  if (st.cuisine && st.cuisine !== "Any Cuisine") {
    queryParts.push(`serving ${st.cuisine} food`);
  }
  const filters = {};
  if (st.cuisine && st.cuisine !== "Any Cuisine") filters.cuisine = st.cuisine;
  if (st.maxCost) filters.max_cost = Number(st.maxCost);
  if (st.location) filters.location = st.location;

  return {
    query: queryParts.join(" ").trim() || "Great dining experience",
    occasion: st.occasion || null,
    filters: Object.keys(filters).length > 0 ? filters : null,
    top_k: 3,
    language: state.language || "en",
  };
}

function processChatChoice(st, choice, availableCuisines = []) {
  const next = { ...st };

  if (choice === "occasions" || choice === "Occasions 🎉") {
    next.flow = "occasions";
    next.step = "select_occasion";
    return {
      state: next,
      reply: "Which occasion are you planning for?",
      quickReplies: Object.keys(CHAT_OCCASION_MAP),
      readyToSearch: false,
    };
  }

  if (choice === "mood" || choice === "Explore by Mood ❤️") {
    next.flow = "mood";
    next.step = "select_mood";
    return {
      state: next,
      reply: "What kind of dining mood are you looking for?",
      quickReplies: Object.keys(CHAT_MOOD_MAP),
      readyToSearch: false,
    };
  }

  if (choice === "cuisine" || choice === "Food & Cuisine 🍽️") {
    next.flow = "cuisine";
    next.step = "select_cuisine";
    const core = ["North Indian", "South Indian", "Chinese", "Italian", "Andhra"];
    const extra = (availableCuisines || []).filter((c) => !core.includes(c)).slice(0, 3);
    return {
      state: next,
      reply: "What cuisine or food preference are you craving?",
      quickReplies: [...core, ...extra, "Any Cuisine"],
      readyToSearch: false,
    };
  }

  if (choice === "budget" || choice === "Budget 💰") {
    next.flow = "budget";
    next.step = "select_budget";
    return {
      state: next,
      reply: "What is your approximate budget?",
      quickReplies: Object.keys(CHAT_BUDGET_MAP),
      readyToSearch: false,
    };
  }

  if (choice === "Find Restaurants Now" || choice === "Search Now") {
    return { state: next, reply: "Searching customer reviews for your best matches...", quickReplies: [], readyToSearch: true };
  }

  if (next.step === "select_occasion" && CHAT_OCCASION_MAP[choice]) {
    const mapped = CHAT_OCCASION_MAP[choice];
    next.occasion = mapped.backendOccasion;
    next.occasionLabel = mapped.label;
    next.step = "ask_party_size";
    return {
      state: next,
      reply: `Great choice! Let's find a beautiful restaurant for your ${mapped.label} celebration. How many people are joining?`,
      quickReplies: ["2 people", "4–6 people", "8+ group", "Skip"],
      readyToSearch: false,
    };
  }

  if (next.step === "ask_party_size") {
    next.partySize = choice;
    if (next.maxCost === null && !next.budgetAsked) {
      next.step = "ask_budget";
      next.budgetAsked = true;
      return {
        state: next,
        reply: "What is your approximate budget?",
        quickReplies: Object.keys(CHAT_BUDGET_MAP),
        readyToSearch: false,
      };
    }
    next.step = "ask_cuisine_or_search";
    return {
      state: next,
      reply: "Any preferred cuisine or location? Pick one below or search right away:",
      quickReplies: ["North Indian", "Italian", "Chinese", "South Indian", "Find Restaurants Now"],
      readyToSearch: false,
    };
  }

  if (next.step === "select_mood" && CHAT_MOOD_MAP[choice]) {
    next.mood = choice;
    const desc = CHAT_MOOD_MAP[choice].description;
    if (next.maxCost === null && !next.budgetAsked) {
      next.step = "ask_budget";
      next.budgetAsked = true;
      return {
        state: next,
        reply: `You're looking for a ${choice} restaurant! I'll search for places where customers mention ${desc}. Would you like to pick a budget or search now?`,
        quickReplies: ["Search Now", "Under ₹800", "Under ₹1,200", "Under ₹2,000"],
        readyToSearch: false,
      };
    }
    return {
      state: next,
      reply: `You're looking for a ${choice} restaurant! Searching for places where customers mention ${desc}...`,
      quickReplies: [],
      readyToSearch: true,
    };
  }

  if (next.step === "select_cuisine") {
    next.cuisine = choice;
    if (next.maxCost === null && !next.budgetAsked) {
      next.step = "ask_budget";
      next.budgetAsked = true;
      return {
        state: next,
        reply: `Got it—${choice}! What is your approximate budget, or would you like to search now?`,
        quickReplies: ["Search Now", ...Object.keys(CHAT_BUDGET_MAP)],
        readyToSearch: false,
      };
    }
    return { state: next, reply: `Finding top ${choice} spots for you...`, quickReplies: [], readyToSearch: true };
  }

  if ((next.step === "select_budget" || next.step === "ask_budget") && choice in CHAT_BUDGET_MAP) {
    next.maxCost = CHAT_BUDGET_MAP[choice];
    next.budgetAsked = true;
    if (next.flow === "budget" && !next.cuisine && !next.mood && !next.occasion) {
      next.step = "ask_cuisine_or_search";
      return {
        state: next,
        reply: `Budget set to ${choice}. Pick a cuisine or mood, or search right away:`,
        quickReplies: ["North Indian", "Italian", "Cozy & Peaceful", "Birthday", "Find Restaurants Now"],
        readyToSearch: false,
      };
    }
    if (next.flow === "occasions" && !next.cuisine) {
      next.step = "ask_cuisine_or_search";
      return {
        state: next,
        reply: "Any preferred cuisine? (You can also type a location or search now)",
        quickReplies: ["North Indian", "Italian", "South Indian", "Chinese", "Find Restaurants Now"],
        readyToSearch: false,
      };
    }
    return { state: next, reply: "Finding matching restaurants from customer reviews...", quickReplies: [], readyToSearch: true };
  }

  if (next.step === "ask_cuisine_or_search") {
    if (CHAT_MOOD_MAP[choice]) {
      next.mood = choice;
    } else if (CHAT_OCCASION_MAP[choice]) {
      next.occasion = CHAT_OCCASION_MAP[choice].backendOccasion;
      next.occasionLabel = CHAT_OCCASION_MAP[choice].label;
    } else {
      next.cuisine = choice;
    }
    return { state: next, reply: "Searching customer reviews for your best matches...", quickReplies: [], readyToSearch: true };
  }

  return { state: next, reply: null, quickReplies: [], readyToSearch: false };
}

function appendChatMessage(text, role) {
  if (!el.chatbotMessages) return null;
  const div = document.createElement("div");
  div.className = `chat-msg ${role === "user" ? "chat-user" : "chat-bot"}`;
  div.textContent = text;
  el.chatbotMessages.appendChild(div);
  el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
  return div;
}

function renderChatQuickReplies(options, onSelect) {
  if (!el.chatbotQuickReplies) return;
  if (!options || options.length === 0) {
    el.chatbotQuickReplies.innerHTML = "";
    el.chatbotQuickReplies.classList.add("hidden");
    return;
  }
  el.chatbotQuickReplies.innerHTML = options
    .map((opt) => `<button type="button" class="chat-quick-btn" data-choice="${escapeHtml(opt)}">${escapeHtml(opt)}</button>`)
    .join("");
  el.chatbotQuickReplies.classList.remove("hidden");
  el.chatbotQuickReplies.querySelectorAll(".chat-quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => onSelect(btn.dataset.choice));
  });
}

function buildChatNoResultsMarkup(langOverride) {
  const safeText = (k) => String(getI18nText(k, langOverride)).replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  return `
    <div class="chat-no-results-card" role="status" aria-live="polite">
      <div class="chat-no-results-icon-wrap">
        <img src="/static/assets/vibefinder-logo.svg?v=2" alt="VibeFinder" class="chat-no-results-icon" />
      </div>
      <strong class="chat-no-results-title">${safeText("chat_no_matches_title")}</strong>
      <p class="chat-no-results-body">
        ${safeText("chat_no_matches_body")}
      </p>
      <p class="chat-no-results-hint">${safeText("chat_no_matches_hint")}</p>
    </div>
  `;
}

const CHAT_PROGRESS_STEPS = [
  "Understanding your request...",
  "Finding relevant restaurant reviews...",
  "Analyzing food and ambience...",
  "Checking service and value...",
  "Verifying review evidence...",
  "Preparing recommendations...",
];

function startChatProgress(node) {
  if (!node) return () => {};
  node.classList.add("chat-progress-msg");
  let idx = 0;
  node.textContent = CHAT_PROGRESS_STEPS[0];
  const timer = setInterval(() => {
    idx = Math.min(idx + 1, CHAT_PROGRESS_STEPS.length - 1);
    node.textContent = CHAT_PROGRESS_STEPS[idx];
    if (el.chatbotMessages) el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
  }, 950);
  return () => {
    clearInterval(timer);
    node.classList.remove("chat-progress-msg");
  };
}

function renderChatRecommendations(data) {
  if (!el.chatbotMessages) return;
  const rawRecs = data.restaurants || data.recommendations || [];
  if (rawRecs.length === 0) {
    const emptyWrap = document.createElement("div");
    emptyWrap.innerHTML = buildChatNoResultsMarkup();
    el.chatbotMessages.appendChild(emptyWrap.firstElementChild);
    el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
    return;
  }

  const recs = rawRecs.map((item) => ({
    ...item,
    restaurant_name: item.restaurant_name || item.name,
    positive_evidence:
      item.positive_evidence ||
      (Array.isArray(item.positive_findings) && item.positive_findings[0]) ||
      "",
    negative_evidence:
      item.negative_evidence ||
      (Array.isArray(item.negative_findings) && item.negative_findings[0]) ||
      null,
  }));

  const listWrap = document.createElement("div");
  listWrap.className = "chat-rec-list";
  listWrap.innerHTML = recs
    .map((rec, idx) => {
      const ratingTxt = rec.rating !== null && rec.rating !== undefined ? `${rec.rating}` : "Not rated";
      const costTxt = rec.cost !== null && rec.cost !== undefined ? `₹${rec.cost} for two` : "Cost unavailable";
      const locTxt = formatLocationDisplay(rec);
      const mapsUrl = rec.google_maps_url || buildGoogleMapsUrl(rec);
      const mapsHtml = mapsUrl
        ? `<a href="${escapeHtml(mapsUrl)}" target="_blank" rel="noopener noreferrer" class="chat-maps-link">📍 ${escapeHtml(getI18nText("card_maps"))} →</a>`
        : "";
      const hasAspects =
        rec.food_score != null ||
        rec.ambience_score != null ||
        rec.service_score != null ||
        rec.value_score != null;
      const aspectPill = (label, val) =>
        `<div class="chat-aspect-pill"><span>${escapeHtml(label)}</span><strong>${val != null ? `${escapeHtml(val)}/5` : "N/A"}</strong></div>`;
      const confHtml =
        rec.confidence != null
          ? `<span class="chat-confidence-badge">${escapeHtml(getI18nText("card_confidence"))} ${escapeHtml(Math.round(Number(rec.confidence) * 100))}%</span>`
          : "";

      return `
        <div class="chat-rec-card">
          <div class="chat-rec-head">
            <strong>${escapeHtml(rec.restaurant_name)}</strong>
            <div class="chat-card-icon-actions">
              ${confHtml}
              <button type="button" class="card-icon-btn fav-heart-btn" data-restaurant-id="${escapeHtml(getRestaurantStableId(rec))}" data-favorited="${isFavoriteRestaurant(rec) ? "true" : "false"}" data-idx="${idx}" title="${isFavoriteRestaurant(rec) ? "Remove from Favorites" : "Add to Favorites"}" aria-label="${isFavoriteRestaurant(rec) ? "Remove from Favorites" : "Add to Favorites"}">
                ${heartIconSvg(isFavoriteRestaurant(rec), 14)}
              </button>
              <button type="button" class="card-icon-btn share-btn" data-idx="${idx}" title="Share restaurant" aria-label="Share restaurant">
                ${shareIconSvg(14)}
              </button>
            </div>
          </div>
          <div class="chat-rec-meta-list">
            <div>⭐ ${escapeHtml(ratingTxt)}</div>
            <div>💰 ${escapeHtml(costTxt)}</div>
            <div>📍 ${escapeHtml(locTxt)}</div>
          </div>
          ${rec.cuisine ? `<div style="color:var(--text-beige);">${escapeHtml(rec.cuisine)}</div>` : ""}
          ${
            hasAspects
              ? `<div class="chat-aspect-grid">
                  ${aspectPill(getI18nText("card_food"), rec.food_score)}
                  ${aspectPill(getI18nText("card_ambience"), rec.ambience_score)}
                  ${aspectPill(getI18nText("card_service"), rec.service_score)}
                  ${aspectPill(getI18nText("card_value"), rec.value_score)}
                </div>`
              : ""
          }
          ${rec.explanation ? `<div style="color:var(--text-cream);">${escapeHtml(cleanEvidenceText(rec.explanation))}</div>` : ""}
          ${rec.positive_evidence ? `<div><strong>${escapeHtml(getI18nText("card_pos_evidence"))}:</strong> ${escapeHtml(summarizeEvidenceText(rec.positive_evidence, 150))}</div>` : ""}
          ${rec.negative_evidence ? `<div style="color:var(--peach-coral);"><strong>${escapeHtml(getI18nText("card_neg_evidence"))}:</strong> ${escapeHtml(summarizeEvidenceText(rec.negative_evidence, 130))}</div>` : ""}
          ${mapsHtml}
          ${
            rec.vibe_dna
              ? `<div class="chat-rec-actions">
                  <button type="button" class="btn btn-soft btn-sm chat-explore-btn" data-idx="${idx}">Explore Restaurant</button>
                </div>`
              : ""
          }
        </div>
      `;
    })
    .join("");

  el.chatbotMessages.appendChild(listWrap);
  listWrap.querySelectorAll(".chat-explore-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = recs[Number(btn.dataset.idx)];
      if (rec) openDetailsModal(rec);
    });
  });
  listWrap.querySelectorAll(".fav-heart-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = recs[Number(btn.dataset.idx)];
      if (rec) toggleFavoriteRestaurant(rec);
    });
  });
  listWrap.querySelectorAll(".share-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = recs[Number(btn.dataset.idx)];
      if (rec) openShareModal(rec);
    });
  });
  el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
}

async function runChatRecommendationSearch() {
  if (state.isChatSubmitting) return;
  state.isChatSubmitting = true;
  const payload = buildChatRecommendPayload(chatState);
  const typingNode = appendChatMessage(CHAT_PROGRESS_STEPS[0], "bot");
  const stopProgress = startChatProgress(typingNode);
  if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = true;
  if (el.chatbotInput) el.chatbotInput.readOnly = true;

  try {
    const res = await fetch(`${API_BASE}/api/agentic/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    stopProgress();
    if (typingNode) typingNode.remove();
    renderChatRecommendations(data);
    chatState = createChatState();
    const list = data.restaurants || data.recommendations || [];
    const noMatches = list.length === 0;
    if (noMatches) {
      renderChatQuickReplies(
        [
          getI18nText("chat_opt_occasions"),
          getI18nText("chat_opt_mood"),
          getI18nText("chat_opt_cuisine"),
          getI18nText("chat_opt_budget"),
        ],
        (c) => handleChatInteraction(c, c)
      );
    } else {
      renderChatQuickReplies(["Start Over", "Back to Main Menu"], (c) => {
        if (c === "Start Over") resetChatbot();
        else showChatbotMainMenu();
      });
    }
  } catch {
    stopProgress();
    if (typingNode) typingNode.textContent = "Sorry, I couldn't fetch recommendations right now. Please try again.";
  } finally {
    state.isChatSubmitting = false;
    if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = false;
    if (el.chatbotInput) el.chatbotInput.readOnly = false;
  }
}

function showChatbotMainMenu() {
  chatState = createChatState();
  state.chatContext = { location: null, occasion: null, cuisine: null, max_cost: null };
  if (el.chatbotBackBtn) el.chatbotBackBtn.classList.add("hidden");
  renderChatQuickReplies([], () => {});
  const grid = document.createElement("div");
  grid.className = "chat-options-grid";
  grid.innerHTML = `
    <button type="button" class="chat-option-card" data-flow="occasions">Occasions 🎉</button>
    <button type="button" class="chat-option-card" data-flow="mood">Explore by Mood ❤️</button>
    <button type="button" class="chat-option-card" data-flow="cuisine">Food &amp; Cuisine 🍽️</button>
    <button type="button" class="chat-option-card" data-flow="budget">Budget 💰</button>
  `;
  appendChatMessage("What would you like to explore next?", "bot");
  el.chatbotMessages.appendChild(grid);
  grid.querySelectorAll(".chat-option-card").forEach((btn) => {
    btn.addEventListener("click", () => handleChatInteraction(btn.dataset.flow, btn.textContent.trim()));
  });
  el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
}

function resetChatbot() {
  chatState = createChatState();
  state.chatSessionId = "vf_" + Math.random().toString(36).slice(2, 10);
  state.chatContext = { location: null, occasion: null, cuisine: null, max_cost: null };
  if (el.chatbotBackBtn) el.chatbotBackBtn.classList.add("hidden");
  renderChatQuickReplies([], () => {});
  if (!el.chatbotMessages) return;
  el.chatbotMessages.innerHTML = `
    <div class="chat-msg chat-bot">Hi! Welcome to VibeFinder! 👋\nI'm your AI restaurant assistant. What are you looking for today?</div>
    <div class="chat-options-grid" id="chatbotMainOptions">
      <button type="button" class="chat-option-card" data-flow="occasions">Occasions 🎉</button>
      <button type="button" class="chat-option-card" data-flow="mood">Explore by Mood ❤️</button>
      <button type="button" class="chat-option-card" data-flow="cuisine">Food &amp; Cuisine 🍽️</button>
      <button type="button" class="chat-option-card" data-flow="budget">Budget 💰</button>
    </div>
  `;
  el.chatbotMessages.querySelectorAll(".chat-option-card").forEach((btn) => {
    btn.addEventListener("click", () => handleChatInteraction(btn.dataset.flow, btn.textContent.trim()));
  });
}

function handleChatInteraction(choiceKey, displayLabel) {
  appendChatMessage(displayLabel || choiceKey, "user");
  const outcome = processChatChoice(chatState, choiceKey, state.availableCuisines);
  chatState = outcome.state;
  if (el.chatbotBackBtn) el.chatbotBackBtn.classList.remove("hidden");
  if (outcome.reply) appendChatMessage(outcome.reply, "bot");
  renderChatQuickReplies(outcome.quickReplies, (c) => handleChatInteraction(c, c));
  if (outcome.readyToSearch) {
    runChatRecommendationSearch();
  }
}

function initChatbot() {
  if (state.chatbotBound) return;
  if (!el.chatbotToggleBtn || !el.chatbotPanel || !el.chatbotCloseBtn || !el.chatbotForm) return;
  state.chatbotBound = true;

  // Never open automatically: panel remains hidden until explicit user click
  el.chatbotToggleBtn.addEventListener("click", () => {
    document.body.classList.add("chatbot-split-open");
    el.chatbotPanel.classList.remove("hidden");
    el.chatbotPanel.setAttribute("aria-hidden", "false");
    el.chatbotToggleBtn.classList.add("hidden");
    el.chatbotToggleBtn.setAttribute("aria-expanded", "true");
    if (el.chatbotInput) el.chatbotInput.focus();
  });

  el.chatbotCloseBtn.addEventListener("click", () => {
    document.body.classList.remove("chatbot-split-open");
    el.chatbotPanel.classList.add("hidden");
    el.chatbotPanel.setAttribute("aria-hidden", "true");
    el.chatbotToggleBtn.classList.remove("hidden");
    el.chatbotToggleBtn.setAttribute("aria-expanded", "false");
  });

  if (el.chatbotBackBtn) {
    el.chatbotBackBtn.addEventListener("click", showChatbotMainMenu);
  }
  if (el.chatbotResetBtn) {
    el.chatbotResetBtn.addEventListener("click", resetChatbot);
  }

  document.querySelectorAll("#chatbotMainOptions .chat-option-card").forEach((btn) => {
    btn.addEventListener("click", () => handleChatInteraction(btn.dataset.flow, btn.textContent.trim()));
  });

  el.chatbotForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.isChatSubmitting || (el.chatbotSendBtn && el.chatbotSendBtn.disabled)) return;
    const msg = (el.chatbotInput.value || "").trim();
    if (!msg) return;

    el.chatbotInput.value = "";

    // If user is answering an active step (e.g. party size or location), route through state machine
    if (chatState.step === "ask_party_size") {
      handleChatInteraction(msg, msg);
      return;
    }
    if (chatState.step === "ask_cuisine_or_search") {
      chatState.location = msg;
      appendChatMessage(msg, "user");
      runChatRecommendationSearch();
      return;
    }

    state.isChatSubmitting = true;
    appendChatMessage(msg, "user");
    if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = true;
    if (el.chatbotInput) el.chatbotInput.readOnly = true;
    const typingNode = appendChatMessage(CHAT_PROGRESS_STEPS[0], "bot");
    const stopProgress = startChatProgress(typingNode);

    try {
      const chatFilters = {};
      if (state.chatContext.location) chatFilters.location = state.chatContext.location;
      if (state.chatContext.cuisine) chatFilters.cuisine = state.chatContext.cuisine;
      if (state.chatContext.max_cost !== null && state.chatContext.max_cost !== undefined) {
        chatFilters.max_cost = state.chatContext.max_cost;
      }
      const chatPayload = {
        message: msg,
        language: state.language || "en",
        conversation_id: state.chatSessionId,
        session_id: state.chatSessionId,
        occasion: state.chatContext.occasion || null,
        filters: Object.keys(chatFilters).length > 0 ? chatFilters : null,
      };
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(chatPayload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.conversation_id || data.session_id) {
        state.chatSessionId = data.conversation_id || data.session_id;
      }
      stopProgress();
      if (data.recommendations && data.recommendations.length > 0) {
        const isComparisonReply = Boolean(
          data.reply &&
            (data.reply.includes("1. Best overall:") ||
              data.reply.startsWith("Comparing ") ||
              data.reply.startsWith("Here are the verified details") ||
              data.reply.startsWith("The cheapest option") ||
              data.reply.startsWith("For "))
        );
        if (typingNode) {
          if (isComparisonReply) {
            typingNode.style.whiteSpace = "pre-line";
            typingNode.textContent = data.reply;
          } else {
            typingNode.textContent = data.reply ? data.reply.split("\n")[0] : "Here are the top evidence-grounded matches I found:";
          }
        }
        renderChatRecommendations(data);
      } else if (data.status === "insufficient_evidence" || data.status === "vibe_rescue" || data.status === "ok" || data.status === "fallback") {
        if (typingNode) typingNode.remove();
        renderChatRecommendations({ recommendations: [] });
        renderChatQuickReplies(
          [
            getI18nText("chat_opt_occasions"),
            getI18nText("chat_opt_mood"),
            getI18nText("chat_opt_cuisine"),
            getI18nText("chat_opt_budget"),
          ],
          (c) => handleChatInteraction(c, c)
        );
      } else {
        if (typingNode) typingNode.textContent = data.reply || "No response received.";
      }
    } catch {
      stopProgress();
      if (typingNode) typingNode.textContent = "Sorry, I couldn't reach VibeFinder right now. Please try again.";
    } finally {
      state.isChatSubmitting = false;
      if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = false;
      if (el.chatbotInput) el.chatbotInput.readOnly = false;
      if (el.chatbotMessages) el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
    }
  });
}

function initIntroLanding() {
  const overlay = document.getElementById("introOverlay");
  const skipBtn = document.getElementById("skipIntroBtn");
  const stage = document.getElementById("introStage");
  if (!overlay) return;

  let autoTimer = null;
  const dismissIntro = (immediate = false) => {
    if (autoTimer) {
      clearTimeout(autoTimer);
      autoTimer = null;
    }
    if (overlay.classList.contains("hidden")) return;
    document.body.classList.remove("intro-active");
    if (immediate) {
      overlay.classList.add("hidden");
      overlay.setAttribute("aria-hidden", "true");
      return;
    }
    overlay.classList.add("intro-exit");
    setTimeout(() => {
      overlay.classList.add("hidden");
      overlay.setAttribute("aria-hidden", "true");
    }, 700);
  };

  if (skipBtn) {
    skipBtn.addEventListener("click", () => dismissIntro(true));
  }

  const reducedMotion =
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 4-5 second title sequence auto-transitions smoothly into the VibeFinder homepage
  autoTimer = setTimeout(() => dismissIntro(reducedMotion), reducedMotion ? 900 : 4400);

  if (stage && !reducedMotion) {
    overlay.addEventListener("mousemove", (e) => {
      if (overlay.classList.contains("hidden") || window.innerWidth <= 768) return;
      const dx = (e.clientX / window.innerWidth - 0.5) * 12;
      const dy = (e.clientY / window.innerHeight - 0.5) * 10;
      stage.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    });
  }
}

const SPEECH_LOCALE_FALLBACK = {
  en: "en-IN",
  kn: "kn-IN",
  hi: "hi-IN",
  ta: "ta-IN",
  te: "te-IN",
  ml: "ml-IN",
  mr: "mr-IN",
  bn: "bn-IN",
};

const voiceSession = {
  recognition: null,
  activeTarget: null,
  statusState: "idle",
  clearTimer: null,
  silenceTimer: null,
  noSpeechTimer: null,
  hadFinalResult: false,
  hadAnyResult: false,
  hadError: false,
  baseText: "",
  bound: false,
};

function getSpeechLocale(langOverride) {
  const api = getI18nApi();
  const lang = langOverride || state.language || "en";
  if (api && typeof api.getSpeechLocale === "function") {
    return api.getSpeechLocale(lang);
  }
  return SPEECH_LOCALE_FALLBACK[lang] || "en-IN";
}

function getSpeechRecognitionConstructor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function mapSpeechErrorToKey(errorCode) {
  const code = String(errorCode || "").toLowerCase();
  if (code === "not-allowed" || code === "service-not-allowed") return "voice_err_permission";
  if (code === "no-speech") return "voice_err_no_speech";
  if (code === "audio-capture") return "voice_err_unavailable";
  if (code === "aborted") return null;
  return "voice_err_network";
}

function getVoiceElements(target) {
  if (target === "chat") {
    return {
      btn: el.chatbotMicBtn,
      input: el.chatbotInput,
      statusBox: el.chatbotVoiceStatus,
    };
  }
  return {
    btn: el.searchMicBtn,
    input: el.queryInput,
    statusBox: el.searchVoiceStatus,
  };
}

function setVoiceUiState(target, nextState, statusText = "") {
  voiceSession.statusState = nextState;
  const { btn, statusBox } = getVoiceElements(target);
  if (btn) {
    btn.setAttribute("data-voice-state", nextState);
    const isListening = nextState === "listening";
    btn.setAttribute("aria-pressed", isListening ? "true" : "false");
    const tipKey = isListening ? "voice_stop_tooltip" : "voice_tooltip";
    const tip = getI18nText(tipKey);
    btn.setAttribute("title", tip);
    btn.setAttribute("aria-label", tip);
  }
  if (statusBox) {
    statusBox.classList.remove("voice-status-listening", "voice-status-error");
    if (!statusText || nextState === "idle") {
      if (!statusText) {
        statusBox.classList.add("hidden");
        statusBox.textContent = "";
      } else {
        statusBox.textContent = statusText;
        statusBox.classList.remove("hidden");
      }
    } else {
      statusBox.textContent = statusText;
      statusBox.classList.remove("hidden");
      if (nextState === "listening") statusBox.classList.add("voice-status-listening");
      if (nextState === "error") statusBox.classList.add("voice-status-error");
    }
  }
}

function updateVoiceLanguage(lang) {
  const tip = getI18nText("voice_tooltip", lang);
  [el.searchMicBtn, el.chatbotMicBtn].forEach((btn) => {
    if (!btn) return;
    if (btn.getAttribute("data-voice-state") !== "listening") {
      btn.setAttribute("title", tip);
      btn.setAttribute("aria-label", tip);
    }
  });
  if (voiceSession.recognition) {
    voiceSession.recognition.lang = getSpeechLocale(lang);
  }
}

function clearVoiceTimers() {
  if (voiceSession.clearTimer) {
    clearTimeout(voiceSession.clearTimer);
    voiceSession.clearTimer = null;
  }
  if (voiceSession.silenceTimer) {
    clearTimeout(voiceSession.silenceTimer);
    voiceSession.silenceTimer = null;
  }
  if (voiceSession.noSpeechTimer) {
    clearTimeout(voiceSession.noSpeechTimer);
    voiceSession.noSpeechTimer = null;
  }
}

function stopVoiceRecognition(abortSession = false) {
  clearVoiceTimers();
  const prevTarget = voiceSession.activeTarget;
  const rec = voiceSession.recognition;
  const hadText = voiceSession.hadFinalResult;
  voiceSession.recognition = null;
  voiceSession.activeTarget = null;
  if (rec) {
    try {
      if (abortSession && typeof rec.abort === "function") {
        rec.abort();
      } else if (typeof rec.stop === "function") {
        rec.stop();
      }
    } catch {
      // Ignore already-stopped recognition errors
    }
  }
  if (prevTarget) {
    setVoiceUiState(prevTarget, "idle", hadText && !abortSession ? getI18nText("voice_ready_edit") : "");
  }
}

function startVoiceRecognition(target) {
  clearVoiceTimers();

  // Clicking the active mic button manually stops the current recording session
  if (voiceSession.activeTarget === target && voiceSession.recognition) {
    stopVoiceRecognition(false);
    return;
  }

  // Prevent simultaneous sessions across search and chatbot inputs
  if (voiceSession.recognition) {
    stopVoiceRecognition(true);
  }

  const SpeechRecognitionCtor = getSpeechRecognitionConstructor();
  if (!SpeechRecognitionCtor) {
    setVoiceUiState(target, "error", getI18nText("voice_err_unsupported"));
    return;
  }

  const { input } = getVoiceElements(target);
  const recognition = new SpeechRecognitionCtor();
  recognition.lang = getSpeechLocale(state.language);
  recognition.interimResults = true;
  recognition.continuous = false;
  recognition.maxAlternatives = 1;

  voiceSession.recognition = recognition;
  voiceSession.activeTarget = target;
  voiceSession.hadFinalResult = false;
  voiceSession.hadAnyResult = false;
  voiceSession.hadError = false;
  voiceSession.baseText = input && input.value ? input.value.trim() : "";

  const safeStopForSilence = () => {
    if (voiceSession.recognition !== recognition) return;
    try {
      if (typeof recognition.stop === "function") {
        recognition.stop();
      }
    } catch {
      // Ignore already-stopped errors
    }
  };

  setVoiceUiState(target, "listening", getI18nText("voice_listening"));

  recognition.onstart = () => {
    if (voiceSession.recognition !== recognition) return;
    setVoiceUiState(target, "listening", getI18nText("voice_listening"));
    // Guard against browsers that hang indefinitely when user stays completely silent
    voiceSession.noSpeechTimer = setTimeout(() => {
      if (voiceSession.recognition === recognition && !voiceSession.hadAnyResult) {
        voiceSession.hadError = true;
        voiceSession.recognition = null;
        voiceSession.activeTarget = null;
        clearVoiceTimers();
        try {
          if (typeof recognition.stop === "function") recognition.stop();
        } catch {
          // ignore
        }
        setVoiceUiState(target, "error", getI18nText("voice_err_no_speech"));
      }
    }, 7000);
  };

  recognition.onspeechstart = () => {
    if (voiceSession.noSpeechTimer) {
      clearTimeout(voiceSession.noSpeechTimer);
      voiceSession.noSpeechTimer = null;
    }
  };

  recognition.onspeechend = () => {
    if (voiceSession.recognition !== recognition) return;
    setVoiceUiState(target, "processing", getI18nText("voice_processing"));
    if (voiceSession.silenceTimer) clearTimeout(voiceSession.silenceTimer);
    voiceSession.silenceTimer = setTimeout(safeStopForSilence, 2000);
  };

  recognition.onresult = (event) => {
    if (voiceSession.recognition !== recognition) return;
    voiceSession.hadAnyResult = true;
    if (voiceSession.noSpeechTimer) {
      clearTimeout(voiceSession.noSpeechTimer);
      voiceSession.noSpeechTimer = null;
    }
    if (voiceSession.silenceTimer) {
      clearTimeout(voiceSession.silenceTimer);
      voiceSession.silenceTimer = null;
    }

    let finalChunk = "";
    let interimChunk = "";
    const results = event?.results || [];
    for (let i = 0; i < results.length; i += 1) {
      const res = results[i];
      const piece = res && res[0] && res[0].transcript ? String(res[0].transcript) : "";
      if (!piece) continue;
      if (res.isFinal) {
        finalChunk += (finalChunk && !finalChunk.endsWith(" ") && !piece.startsWith(" ") ? " " : "") + piece;
      } else {
        interimChunk += (interimChunk && !interimChunk.endsWith(" ") && !piece.startsWith(" ") ? " " : "") + piece;
      }
    }

    const spokenText = [finalChunk.trim(), interimChunk.trim()].filter(Boolean).join(" ").trim();
    if (input && spokenText) {
      input.value = voiceSession.baseText ? `${voiceSession.baseText} ${spokenText}` : spokenText;
      if (typeof input.dispatchEvent === "function" && typeof Event === "function") {
        input.dispatchEvent(new Event("input", { bubbles: true }));
      }
    }

    if (finalChunk.trim() && !interimChunk.trim()) {
      voiceSession.hadFinalResult = true;
      setVoiceUiState(target, "processing", getI18nText("voice_processing"));
      if (input && typeof input.focus === "function") {
        input.focus();
      }
      // Automatically stop recognition shortly after final utterance so mic never stays stuck listening
      voiceSession.silenceTimer = setTimeout(safeStopForSilence, 350);
    } else {
      // Auto-stop if user stops speaking for 2.5s after an interim result
      voiceSession.silenceTimer = setTimeout(safeStopForSilence, 2500);
    }
  };

  recognition.onerror = (event) => {
    if (voiceSession.recognition !== recognition) return;
    clearVoiceTimers();
    voiceSession.hadError = true;
    voiceSession.recognition = null;
    voiceSession.activeTarget = null;
    const errKey = mapSpeechErrorToKey(event?.error);
    if (!errKey) {
      setVoiceUiState(target, "idle", "");
      return;
    }
    setVoiceUiState(target, "error", getI18nText(errKey));
  };

  recognition.onend = () => {
    clearVoiceTimers();
    if (voiceSession.recognition === recognition) {
      voiceSession.recognition = null;
      voiceSession.activeTarget = null;
    }
    if (!voiceSession.hadError) {
      const msg = voiceSession.hadFinalResult ? getI18nText("voice_ready_edit") : "";
      setVoiceUiState(target, "idle", msg);
      if (msg) {
        voiceSession.clearTimer = setTimeout(() => {
          setVoiceUiState(target, "idle", "");
        }, 4500);
      }
    }
  };

  try {
    recognition.start();
  } catch {
    clearVoiceTimers();
    voiceSession.recognition = null;
    voiceSession.activeTarget = null;
    setVoiceUiState(target, "error", getI18nText("voice_err_unavailable"));
  }
}

function initVoiceInput() {
  if (voiceSession.bound) return;
  voiceSession.bound = true;

  if (el.searchMicBtn) {
    el.searchMicBtn.addEventListener("click", () => startVoiceRecognition("search"));
  }
  if (el.chatbotMicBtn) {
    el.chatbotMicBtn.addEventListener("click", () => startVoiceRecognition("chat"));
  }
  updateVoiceLanguage(state.language || "en");
}

const FAVORITES_STORAGE_KEY = "vibefinder_favorites_v1";
let toastTimer = null;

function heartIconSvg(filled = false, size = 16) {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="${filled ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>`;
}

function shareIconSvg(size = 16) {
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>`;
}

function showToast(message) {
  if (!el.vfToast) return;
  el.vfToast.textContent = message;
  el.vfToast.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    if (el.vfToast) el.vfToast.classList.add("hidden");
  }, 2600);
}

function getRestaurantStableId(rec) {
  if (rec && rec.restaurant_id && String(rec.restaurant_id).trim()) {
    return String(rec.restaurant_id).trim();
  }
  const name = String(rec?.restaurant_name || rec?.name || "").trim().toLowerCase();
  const loc = String(rec?.location || rec?.address || "").trim().toLowerCase();
  return `${name}::${loc}`;
}

function normalizeFavoriteRecord(rec) {
  const id = getRestaurantStableId(rec);
  return {
    restaurant_id: id,
    restaurant_name: rec.restaurant_name || rec.name || "Restaurant",
    rating: rec.rating ?? null,
    cost: rec.cost ?? null,
    cuisine: rec.cuisine || null,
    location: rec.location || null,
    address: rec.address || null,
    listed_in_city: rec.listed_in_city || null,
    image_url: rec.image_url || null,
    match_reason: rec.match_reason || rec.explanation || "",
    positive_evidence: rec.positive_evidence || "",
    negative_evidence: rec.negative_evidence || null,
    occasion_suitability: rec.occasion_suitability || "",
    evidence_confidence: rec.evidence_confidence || "medium",
    google_maps_url: rec.google_maps_url || buildGoogleMapsUrl(rec),
    vibe_dna: rec.vibe_dna || null,
    vibe_truth: rec.vibe_truth || null,
    emotion_occasion: rec.emotion_occasion || null,
  };
}

function loadFavorites() {
  if (typeof localStorage === "undefined") return [];
  try {
    const raw = localStorage.getItem(FAVORITES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const seen = new Set();
    return parsed.filter((item) => {
      if (!item || typeof item !== "object") return false;
      const id = getRestaurantStableId(item);
      if (!id || seen.has(id)) return false;
      seen.add(id);
      return true;
    });
  } catch {
    return [];
  }
}

function saveFavorites(list) {
  if (typeof localStorage === "undefined") return false;
  try {
    localStorage.setItem(FAVORITES_STORAGE_KEY, JSON.stringify(list));
    return true;
  } catch {
    return false;
  }
}

function isFavoriteRestaurant(rec) {
  const id = getRestaurantStableId(rec);
  if (!id) return false;
  return loadFavorites().some((item) => getRestaurantStableId(item) === id);
}

function syncHeartButtons() {
  if (typeof document === "undefined") return;
  const favIds = new Set(loadFavorites().map((item) => getRestaurantStableId(item)));
  document.querySelectorAll(".fav-heart-btn").forEach((btn) => {
    const id = btn.getAttribute("data-restaurant-id") || "";
    const isFav = favIds.has(id);
    btn.setAttribute("data-favorited", isFav ? "true" : "false");
    const label = isFav ? "Remove from Favorites" : "Add to Favorites";
    btn.setAttribute("title", label);
    btn.setAttribute("aria-label", label);
    const size = btn.closest(".chat-card-icon-actions") ? 14 : 16;
    btn.innerHTML = heartIconSvg(isFav, size);
  });
  if (el.favCountBadge) {
    el.favCountBadge.textContent = String(favIds.size);
  }
}

function toggleFavoriteRestaurant(rec) {
  const normalized = normalizeFavoriteRecord(rec);
  const id = getRestaurantStableId(normalized);
  const list = loadFavorites();
  const existingIdx = list.findIndex((item) => getRestaurantStableId(item) === id);
  let added = false;
  if (existingIdx >= 0) {
    list.splice(existingIdx, 1);
  } else {
    list.unshift(normalized);
    added = true;
  }
  saveFavorites(list);
  syncHeartButtons();
  renderFavoritesSection();
  showToast(added ? "Added to Favorites ❤️" : "Removed from Favorites");
  return added;
}

function renderFavoritesSection() {
  if (!el.favoritesGrid || !el.favoritesEmptyState) return;
  const favs = loadFavorites();
  if (el.favCountBadge) el.favCountBadge.textContent = String(favs.length);

  if (favs.length === 0) {
    el.favoritesGrid.innerHTML = "";
    el.favoritesGrid.classList.add("hidden");
    el.favoritesEmptyState.classList.remove("hidden");
    return;
  }

  el.favoritesEmptyState.classList.add("hidden");
  el.favoritesGrid.classList.remove("hidden");
  el.favoritesGrid.innerHTML = favs
    .map((rec, idx) => {
      const ratingText = rec.rating !== null && rec.rating !== undefined ? `${rec.rating} ★` : "Not rated";
      const costText = rec.cost !== null && rec.cost !== undefined ? `₹${rec.cost} for two` : "Cost unavailable";
      const locText = formatLocationDisplay(rec);
      const mapsUrl = rec.google_maps_url || buildGoogleMapsUrl(rec);
      return `
        <article class="rec-card animate-fade-up">
          <div class="rec-image-wrap">
            ${renderCardImageMarkup(rec)}
            <div class="rec-card-top-actions">
              <button type="button" class="card-icon-btn fav-heart-btn" data-restaurant-id="${escapeHtml(getRestaurantStableId(rec))}" data-favorited="true" data-fav-idx="${idx}" title="Remove from Favorites" aria-label="Remove from Favorites">
                ${heartIconSvg(true)}
              </button>
              <button type="button" class="card-icon-btn share-btn" data-fav-idx="${idx}" title="Share restaurant" aria-label="Share restaurant">
                ${shareIconSvg()}
              </button>
            </div>
            <span class="rec-rating-pill">${escapeHtml(ratingText)}</span>
          </div>
          <div class="rec-body">
            <div>
              <h3 class="rec-title">${escapeHtml(rec.restaurant_name)}</h3>
              <div class="rec-meta">${escapeHtml(rec.cuisine || "Cuisine unavailable")} • ${escapeHtml(costText)}</div>
            </div>
            <div class="location-row">
              <span class="loc-icon" aria-hidden="true">📍</span>
              <span>${escapeHtml(locText)}</span>
            </div>
            <div class="rec-footer">
              <div class="card-actions-row">
                <a href="${escapeHtml(mapsUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-maps">${escapeHtml(getI18nText("card_maps"))}</a>
                <button type="button" class="btn btn-soft fav-view-btn" data-fav-idx="${idx}">View Restaurant</button>
              </div>
              <button type="button" class="btn btn-ghost btn-sm fav-remove-btn" data-fav-idx="${idx}" style="width:100%;">
                Remove from Favorites
              </button>
            </div>
          </div>
        </article>
      `;
    })
    .join("");

  el.favoritesGrid.querySelectorAll(".fav-view-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = favs[Number(btn.dataset.favIdx)];
      if (rec) openDetailsModal(rec);
    });
  });
  el.favoritesGrid.querySelectorAll(".fav-remove-btn, .fav-heart-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = favs[Number(btn.dataset.favIdx)];
      if (rec) toggleFavoriteRestaurant(rec);
    });
  });
  el.favoritesGrid.querySelectorAll(".share-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = favs[Number(btn.dataset.favIdx)];
      if (rec) openShareModal(rec);
    });
  });
}

function isLocalhostUrl(url) {
  if (!url || typeof url !== "string") return true;
  const trimmed = url.trim();
  if (!trimmed || trimmed === "null") return true;
  try {
    const parsed = new URL(trimmed);
    const host = (parsed.hostname || "").toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "0.0.0.0" || host === "::1" || host === "[::1]";
  } catch {
    return true;
  }
}

function getPublicShareBaseUrl() {
  const candidates = [];
  if (typeof window !== "undefined" && window.VIBEFINDER_PUBLIC_URL) {
    candidates.push(String(window.VIBEFINDER_PUBLIC_URL));
  }
  if (state.publicBaseUrl) {
    candidates.push(String(state.publicBaseUrl));
  }
  if (typeof window !== "undefined" && window.location && window.location.origin) {
    candidates.push(String(window.location.origin));
  }
  for (const raw of candidates) {
    const clean = raw.trim().replace(/\/+$/, "");
    if (!isLocalhostUrl(clean) && /^https?:\/\//i.test(clean)) {
      return clean;
    }
  }
  return null;
}

async function loadPublicConfig() {
  if (typeof fetch !== "function") return;
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.public_base_url && !isLocalhostUrl(data.public_base_url)) {
      state.publicBaseUrl = String(data.public_base_url).trim().replace(/\/+$/, "");
    }
  } catch {
    // Non-blocking config lookup
  }
}

function buildRestaurantGoogleMapsUrl(rec) {
  if (!rec) return null;
  const existing = typeof rec.google_maps_url === "string" ? rec.google_maps_url.trim() : "";
  if (existing && /^https:\/\/(?:www\.|maps\.)?google\.com\/maps/i.test(existing)) {
    return existing;
  }
  const name = (rec.restaurant_name || rec.name || "").trim();
  const address = (rec.address || rec.location || "").trim();
  if (!name && !address) return null;
  const query = name && address ? `${name}, ${address}` : (name || address);
  return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(query)}`;
}

function buildShareUrl(rec) {
  const base = getPublicShareBaseUrl();
  if (!base) return null;
  const id = getRestaurantStableId(rec);
  return `${base}/?restaurant=${encodeURIComponent(id)}`;
}

function buildWhatsAppMessage(rec) {
  const mapsUrl = buildRestaurantGoogleMapsUrl(rec);
  const name = rec.restaurant_name || rec.name || "Restaurant";
  const ratingStr = rec.rating != null ? `${rec.rating}/5` : "Not rated";
  const priceStr = rec.cost != null ? `\u20B9${rec.cost} for two` : "Price unavailable";
  const addrStr = (rec.address || rec.location || formatLocationDisplay(rec) || "Address unavailable").trim();
  const lines = [
    "\uD83C\uDF7D\uFE0F Check out this restaurant!",
    "",
    `Restaurant: ${name}`,
    `\u2B50 Rating: ${ratingStr}`,
    `\uD83D\uDCB0 Price: ${priceStr}`,
    `\uD83D\uDCCD Address: ${addrStr}`,
  ];
  if (mapsUrl) {
    lines.push("", "\uD83D\uDDFA\uFE0F Open Location in Google Maps:", mapsUrl);
  }
  return lines.join("\n");
}

function buildWhatsAppShareUrl(rec) {
  const message = buildWhatsAppMessage(rec);
  return `https://api.whatsapp.com/send?text=${encodeURIComponent(message)}`;
}

function buildTelegramShareUrl(rec) {
  const mapsUrl = buildRestaurantGoogleMapsUrl(rec);
  const name = rec.restaurant_name || rec.name || "Restaurant";
  const ratingStr = rec.rating != null ? `${rec.rating}/5` : "Not rated";
  const priceStr = rec.cost != null ? `\u20B9${rec.cost} for two` : "Price unavailable";
  const addrStr = (rec.address || rec.location || formatLocationDisplay(rec) || "Address unavailable").trim();
  const summary = `\uD83C\uDF7D\uFE0F ${name} (\u2B50 ${ratingStr}, ${priceStr}) - ${addrStr}`;
  if (mapsUrl) {
    return `https://t.me/share/url?url=${encodeURIComponent(mapsUrl)}&text=${encodeURIComponent(summary)}`;
  }
  return `https://t.me/share/url?url=${encodeURIComponent("https://maps.google.com")}&text=${encodeURIComponent(buildWhatsAppMessage(rec))}`;
}

function closeShareModal() {
  if (el.shareModal) el.shareModal.classList.add("hidden");
}

function openShareModal(rec) {
  if (!el.shareModal || !el.shareModalBody) return;
  const mapsUrl = buildRestaurantGoogleMapsUrl(rec);
  const waUrl = buildWhatsAppShareUrl(rec);
  const tgUrl = buildTelegramShareUrl(rec);
  const shareTextPayload = buildWhatsAppMessage(rec);
  const copyPayload = mapsUrl || shareTextPayload;
  const ratingText = rec.rating != null ? `${rec.rating}/5` : "Not rated";
  const costText = rec.cost != null ? `\u20B9${rec.cost} for two` : "Cost unavailable";
  const locText = (rec.address || rec.location || formatLocationDisplay(rec) || "Address unavailable").trim();
  const descText = summarizeEvidenceText(rec.match_reason || rec.explanation || rec.positive_evidence || "", 150);
  const fallback = pickFallbackImage(rec);
  const imgSrc = isValidImageUrl(rec.image_url) ? rec.image_url : fallback.src;
  const supportsNative = typeof navigator !== "undefined" && typeof navigator.share === "function";

  const linkRowHtml = mapsUrl
    ? `
      <div class="share-link-row">
        <input type="text" class="share-link-input" id="shareLinkInput" value="${escapeHtml(mapsUrl)}" readonly aria-label="Google Maps restaurant link" />
        <button type="button" class="btn btn-primary btn-sm" id="copyShareLinkBtn">${escapeHtml(getI18nText("share_copy"))}</button>
      </div>
    `
    : `
      <div class="share-link-row">
        <input type="text" class="share-link-input" id="shareLinkInput" value="${escapeHtml(locText)}" readonly aria-label="Restaurant address" />
        <button type="button" class="btn btn-primary btn-sm" id="copyShareLinkBtn">Copy Details</button>
      </div>
    `;

  el.shareModalBody.innerHTML = `
    <div class="share-preview-box">
      <img src="${escapeHtml(imgSrc)}" alt="${escapeHtml(rec.restaurant_name || "Restaurant")}" class="share-preview-img" />
      <div>
        <h3 style="margin:0 0 4px;">${escapeHtml(rec.restaurant_name || rec.name)}</h3>
        <div style="font-size:0.84rem; color:var(--golden-amber); margin-bottom:4px;">\u2B50 ${escapeHtml(ratingText)} • \uD83D\uDCB0 ${escapeHtml(costText)}</div>
        <div style="font-size:0.82rem; color:var(--text-beige);">\uD83D\uDCCD ${escapeHtml(locText)}</div>
      </div>
    </div>
    ${descText ? `<p style="font-size:0.88rem; color:var(--text-cream); margin:0 0 12px;">${escapeHtml(descText)}</p>` : ""}
    ${linkRowHtml}
    <div class="share-actions-row">
      <a href="${escapeHtml(waUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-whatsapp">
        💬 ${escapeHtml(getI18nText("share_whatsapp"))}
      </a>
      <a href="${escapeHtml(tgUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-telegram">
        ✈️ Telegram
      </a>
      ${supportsNative ? `<button type="button" class="btn btn-soft btn-sm" id="nativeShareBtn">📤 ${escapeHtml(getI18nText("share_native"))}</button>` : ""}
    </div>
  `;

  el.shareModal.classList.remove("hidden");

  const copyBtn = document.getElementById("copyShareLinkBtn");
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
          await navigator.clipboard.writeText(copyPayload);
        } else {
          const inp = document.getElementById("shareLinkInput");
          if (inp && typeof inp.select === "function") {
            inp.select();
            document.execCommand("copy");
          }
        }
        showToast(mapsUrl ? "Google Maps link copied! 📋" : "Restaurant details copied! 📋");
      } catch {
        showToast(mapsUrl ? "Google Maps link copied! 📋" : "Restaurant details copied! 📋");
      }
    });
  }

  const nativeBtn = document.getElementById("nativeShareBtn");
  if (nativeBtn && supportsNative) {
    nativeBtn.addEventListener("click", async () => {
      try {
        const shareData = {
          title: `${rec.restaurant_name || "Restaurant"} – Google Maps`,
          text: shareTextPayload,
        };
        if (mapsUrl) shareData.url = mapsUrl;
        await navigator.share(shareData);
      } catch {
        // User cancelled native share sheet
      }
    });
  }
}

async function handleSharedRestaurantParam() {
  if (typeof window === "undefined" || !window.location) return false;
  const params = new URLSearchParams(window.location.search || "");
  const sharedId = (params.get("restaurant") || "").trim();
  if (!sharedId) return false;

  // Dismiss intro overlay immediately so shared restaurant is visible right away
  const overlay = document.getElementById("introOverlay");
  if (overlay) {
    overlay.classList.add("hidden");
    overlay.setAttribute("aria-hidden", "true");
    if (document.body) document.body.classList.remove("intro-active");
  }

  try {
    setLoading(true);
    const res = await fetch(`${API_BASE}/api/restaurants/${encodeURIComponent(sharedId)}`);
    if (!res.ok) {
      throw new Error("This shared restaurant link is invalid or no longer available in our dataset.");
    }
    const detail = await res.json();
    const rec = {
      ...detail,
      match_reason: detail.dish_liked
        ? `Popular dishes: ${detail.dish_liked}`
        : `Shared restaurant (${detail.rest_type || detail.cuisine || "Dining"})`,
      positive_evidence: detail.positive_evidence || "Verified restaurant details loaded from VibeFinder.",
      occasion_suitability: "General dining",
      evidence_confidence: "medium",
      source_chunk_ids: [],
    };
    const payload = { query: detail.restaurant_name, occasion: null };
    state.lastPayload = payload;
    const data = { status: "ok", recommendations: [rec] };
    renderSummary(data, payload);
    renderRecommendations(data);
    scrollToSearchResults(data);
    return true;
  } catch (err) {
    if (el.errorMessage && el.errorBanner) {
      el.errorMessage.textContent = err.message || "Restaurant unavailable.";
      el.errorBanner.classList.remove("hidden");
      el.errorBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    return false;
  } finally {
    setLoading(false);
  }
}

function initFavoritesAndSharing() {
  renderFavoritesSection();
  syncHeartButtons();

  if (el.exploreFromFavsBtn) {
    el.exploreFromFavsBtn.addEventListener("click", () => {
      const target = document.getElementById("searchSection") || document.getElementById("home");
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  }
  if (el.shareModalCloseBtn) {
    el.shareModalCloseBtn.addEventListener("click", closeShareModal);
  }
  if (el.shareModal) {
    el.shareModal.addEventListener("click", (e) => {
      if (e.target === el.shareModal) closeShareModal();
    });
  }
}

function initFeedbackForm() {
  const form = document.getElementById("feedbackForm");
  if (!form) return;

  const nameInput = document.getElementById("feedbackNameInput");
  const commentsInput = document.getElementById("feedbackCommentsInput");
  const submitBtn = document.getElementById("feedbackSubmitBtn");
  const errEl = document.getElementById("feedbackErrorMsg");
  const successEl = document.getElementById("feedbackSuccessState");
  const anotherBtn = document.getElementById("feedbackAnotherBtn");

  const feedbackState = {
    overall_rating: null,
    usability_rating: null,
    recommendation_rating: null,
    most_liked_feature: null,
    would_recommend: null,
    isSubmitting: false,
  };

  function showFeedbackError(msg) {
    if (!errEl) return;
    errEl.textContent = msg;
    errEl.classList.remove("hidden");
  }

  function clearFeedbackError() {
    if (!errEl) return;
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }

  function paintStars(group, value, cls) {
    const stars = group.querySelectorAll(".star-btn");
    stars.forEach((btn) => {
      const v = Number(btn.dataset.value || 0);
      btn.classList.toggle(cls, value !== null && v <= value);
    });
  }

  const starGroups = form.querySelectorAll(".star-rating");
  starGroups.forEach((group) => {
    const field = group.dataset.ratingField;
    const hint = document.getElementById(`${field}Hint`);
    const stars = group.querySelectorAll(".star-btn");
    stars.forEach((btn) => {
      btn.addEventListener("mouseenter", () => {
        paintStars(group, Number(btn.dataset.value || 0), "hovered");
      });
      btn.addEventListener("mouseleave", () => {
        paintStars(group, null, "hovered");
      });
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.value || 0);
        feedbackState[field] = val;
        paintStars(group, val, "active");
        if (hint) hint.textContent = `${val} / 5 stars`;
        clearFeedbackError();
      });
    });
  });

  const recBtns = form.querySelectorAll(".feedback-choice-btn");
  recBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      feedbackState.would_recommend = btn.dataset.recommend === "true";
      recBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("selected", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
      clearFeedbackError();
    });
  });

  const featureBtns = form.querySelectorAll(".feedback-chip-btn");
  featureBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      feedbackState.most_liked_feature = btn.dataset.feature || null;
      featureBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("selected", active);
      });
      clearFeedbackError();
    });
  });

  function resetFeedbackForm() {
    feedbackState.overall_rating = null;
    feedbackState.usability_rating = null;
    feedbackState.recommendation_rating = null;
    feedbackState.most_liked_feature = null;
    feedbackState.would_recommend = null;
    feedbackState.isSubmitting = false;
    if (nameInput) nameInput.value = "";
    if (commentsInput) commentsInput.value = "";
    starGroups.forEach((group) => {
      paintStars(group, null, "active");
      const hint = document.getElementById(`${group.dataset.ratingField}Hint`);
      if (hint) hint.textContent = "Select 1–5 stars";
    });
    recBtns.forEach((b) => {
      b.classList.remove("selected");
      b.setAttribute("aria-pressed", "false");
    });
    featureBtns.forEach((b) => b.classList.remove("selected"));
    clearFeedbackError();
    if (successEl) successEl.classList.add("hidden");
    form.classList.remove("hidden");
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = "Submit Feedback";
    }
  }

  if (anotherBtn) {
    anotherBtn.addEventListener("click", resetFeedbackForm);
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (feedbackState.isSubmitting) return;
    clearFeedbackError();

    if (
      !feedbackState.overall_rating ||
      !feedbackState.usability_rating ||
      !feedbackState.recommendation_rating
    ) {
      showFeedbackError("Please select 1–5 stars for Overall Experience, Website Usability, and Recommendation Quality.");
      return;
    }
    if (!feedbackState.most_liked_feature) {
      showFeedbackError("Please choose the feature you liked most.");
      return;
    }
    if (feedbackState.would_recommend === null) {
      showFeedbackError("Please let us know whether you would recommend VibeFinder to others.");
      return;
    }

    feedbackState.isSubmitting = true;
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Submitting...";
    }

    try {
      const res = await fetch(`${API_BASE}/api/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: nameInput ? nameInput.value.trim() || null : null,
          overall_rating: feedbackState.overall_rating,
          usability_rating: feedbackState.usability_rating,
          recommendation_rating: feedbackState.recommendation_rating,
          most_liked_feature: feedbackState.most_liked_feature,
          would_recommend: feedbackState.would_recommend,
          comments: commentsInput ? commentsInput.value.trim() || null : null,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data.status !== "saved") {
        const errDetail = data.detail || "Could not save your feedback. Please try again.";
        showFeedbackError(typeof errDetail === "string" ? errDetail : "Please check your feedback inputs and try again.");
        return;
      }
      form.classList.add("hidden");
      if (successEl) successEl.classList.remove("hidden");
      showToast("Thank you for your feedback! ⭐");
    } catch {
      showFeedbackError("Network error while submitting feedback. Please try again.");
    } finally {
      feedbackState.isSubmitting = false;
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Submit Feedback";
      }
    }
  });
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    initIntroLanding();
    initLanguage();
    initScrollEffects();
    initNavigation();
    initInteractions();
    initVoiceInput();
    initFavoritesAndSharing();
    initFeedbackForm();
    loadPublicConfig();
    loadFilters();
    handleSharedRestaurantParam();
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    formatLocationDisplay,
    buildGoogleMapsUrl,
    buildGoogleMapsDirectionsUrl,
    cleanEvidenceText,
    summarizeEvidenceText,
    isValidImageUrl,
    pickFallbackImage,
    renderCardImageMarkup,
    shouldShowOutOfDomainState,
    createChatState,
    processChatChoice,
    buildChatRecommendPayload,
    buildChatNoResultsMarkup,
    applyLanguage,
    getI18nText,
    state,
    buildSearchPayload,
    runSearch,
    initInteractions,
    setLoading,
    getSpeechLocale,
    getSpeechRecognitionConstructor,
    mapSpeechErrorToKey,
    startVoiceRecognition,
    stopVoiceRecognition,
    initVoiceInput,
    voiceSession,
    FAVORITES_STORAGE_KEY,
    loadFavorites,
    saveFavorites,
    isFavoriteRestaurant,
    toggleFavoriteRestaurant,
    renderFavoritesSection,
    buildRestaurantGoogleMapsUrl,
    buildShareUrl,
    buildWhatsAppMessage,
    buildWhatsAppShareUrl,
    buildTelegramShareUrl,
    isLocalhostUrl,
    getPublicShareBaseUrl,
    loadPublicConfig,
    openShareModal,
    handleSharedRestaurantParam,
    initFavoritesAndSharing,
    initFeedbackForm,
  };
}
