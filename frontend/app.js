/* VibeFinder Frontend Application (Phase 8) */
const API_BASE = (typeof window !== "undefined" && window.VIBEFINDER_API_BASE) || "";

const state = {
  selectedOccasion: null,
  lastRecommendations: [],
  lastData: null,
  lastPayload: null,
  userCoords: null,
  availableCuisines: [],
  language: "en",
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

  if (state.lastData && state.lastPayload) {
    renderResults(state.lastData, state.lastPayload);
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
  emptyState: document.getElementById("emptyState"),
  outOfDomainState: document.getElementById("outOfDomainState"),
  oodReason: document.getElementById("oodReason"),
  returnDiscoveryBtn: document.getElementById("returnDiscoveryBtn"),
  recommendationsGrid: document.getElementById("recommendationsGrid"),
  hiddenGemSection: document.getElementById("hiddenGemSection"),
  vibeRescueSection: document.getElementById("vibeRescueSection"),
  detailsModal: document.getElementById("detailsModal"),
  modalBody: document.getElementById("modalBody"),
  modalCloseBtn: document.getElementById("modalCloseBtn"),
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

function setLoading(isLoading) {
  el.loadingState.classList.toggle("hidden", !isLoading);
  if (isLoading) {
    el.emptyState.classList.add("hidden");
    if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
    el.errorBanner.classList.add("hidden");
    el.infoBanner.classList.add("hidden");
    el.recommendationsGrid.innerHTML = "";
    el.hiddenGemSection.classList.add("hidden");
    el.vibeRescueSection.classList.add("hidden");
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

  const statusLabel =
    data.status === "ok"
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
    el.emptyState.classList.add("hidden");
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
          noMatchReason.textContent =
            "We couldn't find a restaurant that closely matches your preferences. Try adjusting your location, relaxing your budget, or exploring a broader preference.";
        }
        if (noMatchState) noMatchState.classList.remove("hidden");
      }
    } else {
      if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
      if (noMatchState) noMatchState.classList.add("hidden");
    }
  } else {
    el.emptyState.classList.add("hidden");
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
        const occClass =
          occStatus === "aligned" ? "pill-aligned" : occStatus === "caution" ? "pill-caution" : "pill-unknown";

        const locationText = formatLocationDisplay(rec);
        const mapsUrl = buildGoogleMapsUrl(rec);
        const dirsUrl = buildGoogleMapsDirectionsUrl(rec, state.userCoords);

        return `
          <article class="rec-card animate-fade-up">
            <div class="rec-image-wrap">
              ${renderCardImageMarkup(rec)}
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
                <span class="pill-badge ${occClass}">Occasion: ${escapeHtml(occStatus)}</span>
              </div>

              <p style="margin:0; font-size:0.92rem;">${escapeHtml(rec.match_reason)}</p>

              <div class="evidence-box evidence-pos">
                <strong>${escapeHtml(getI18nText("card_pos_evidence"))}</strong>
                ${escapeHtml(summarizeEvidenceText(rec.positive_evidence) || "Not enough review evidence available yet.")}
              </div>

              ${
                rec.negative_evidence
                  ? `<div class="evidence-box evidence-neg">
                      <strong>${escapeHtml(getI18nText("card_neg_evidence"))}</strong>
                      ${escapeHtml(summarizeEvidenceText(rec.negative_evidence))}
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

  return {
    query: el.queryInput.value.trim(),
    occasion: state.selectedOccasion,
    filters: Object.keys(filters).length > 0 ? filters : null,
    top_k: 3,
    language: state.language || "en",
  };
}

async function runSearch() {
  const payload = buildSearchPayload();
  state.lastPayload = payload;
  if (!payload.query && !payload.occasion) {
    el.errorMessage.textContent = "Please enter a dining vibe description or select an occasion.";
    el.errorBanner.classList.remove("hidden");
    return;
  }

  setLoading(true);
  document.getElementById("results").scrollIntoView({ behavior: "smooth" });

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);

  try {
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
  } catch (err) {
    el.errorMessage.textContent =
      err.name === "AbortError"
        ? "The request timed out. Please try again."
        : err.message || "Unable to reach VibeFinder right now.";
    el.errorBanner.classList.remove("hidden");
  } finally {
    clearTimeout(timer);
    setLoading(false);
  }
}

function initInteractions() {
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
    document.querySelectorAll(".occasion-card").forEach((c) => c.classList.remove("selected"));
  });

  document.querySelectorAll(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      el.queryInput.value = chip.dataset.query || "";
      if (chip.dataset.occasion) {
        state.selectedOccasion = chip.dataset.occasion;
      }
      runSearch();
    });
  });

  document.querySelectorAll(".occasion-card").forEach((card) => {
    card.addEventListener("click", () => {
      const occ = card.dataset.occasion;
      const already = state.selectedOccasion === occ;
      document.querySelectorAll(".occasion-card").forEach((c) => c.classList.remove("selected"));
      if (already) {
        state.selectedOccasion = null;
      } else {
        state.selectedOccasion = occ;
        card.classList.add("selected");
        if (!el.queryInput.value.trim()) {
          el.queryInput.value = `Best restaurant experience for ${occ}`;
        }
        runSearch();
      }
    });
  });

  document.querySelectorAll(".mood-card").forEach((card) => {
    card.addEventListener("click", () => {
      el.queryInput.value = card.dataset.mood || "";
      runSearch();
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
      el.emptyState.classList.remove("hidden");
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

function renderChatRecommendations(data) {
  if (!el.chatbotMessages) return;
  const recs = data.recommendations || [];
  if (recs.length === 0) {
    const emptyWrap = document.createElement("div");
    emptyWrap.innerHTML = buildChatNoResultsMarkup();
    el.chatbotMessages.appendChild(emptyWrap.firstElementChild);
    el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
    return;
  }

  const listWrap = document.createElement("div");
  listWrap.className = "chat-rec-list";
  listWrap.innerHTML = recs
    .map((rec, idx) => {
      const ratingTxt = rec.rating !== null && rec.rating !== undefined ? `${rec.rating}` : "Not rated";
      const costTxt = rec.cost !== null && rec.cost !== undefined ? `₹${rec.cost} for two` : "Cost unavailable";
      const locTxt = formatLocationDisplay(rec);
      const mapsUrl = buildGoogleMapsUrl(rec);
      const mapsHtml = mapsUrl
        ? `<a href="${escapeHtml(mapsUrl)}" target="_blank" rel="noopener noreferrer" class="chat-maps-link">📍 View on Google Maps →</a>`
        : "";
      return `
        <div class="chat-rec-card">
          <div class="chat-rec-head">
            <strong>${escapeHtml(rec.restaurant_name)}</strong>
          </div>
          <div class="chat-rec-meta-list">
            <div>⭐ ${escapeHtml(ratingTxt)}</div>
            <div>💰 ${escapeHtml(costTxt)}</div>
            <div>📍 ${escapeHtml(locTxt)}</div>
          </div>
          ${rec.cuisine ? `<div style="color:var(--text-beige);">${escapeHtml(rec.cuisine)}</div>` : ""}
          ${
            rec.food_score != null || rec.ambience_score != null || rec.service_score != null || rec.value_score != null
              ? `<div style="font-size:0.78rem; color:var(--amber-orange);">
                  ${rec.food_score != null ? `Food ${escapeHtml(rec.food_score)}/5` : ""}
                  ${rec.ambience_score != null ? ` • Ambience ${escapeHtml(rec.ambience_score)}/5` : ""}
                  ${rec.service_score != null ? ` • Service ${escapeHtml(rec.service_score)}/5` : ""}
                  ${rec.value_score != null ? ` • Value ${escapeHtml(rec.value_score)}/5` : ""}
                </div>`
              : ""
          }
          ${rec.positive_evidence ? `<div>${escapeHtml(summarizeEvidenceText(rec.positive_evidence, 150))}</div>` : ""}
          ${rec.negative_evidence ? `<div style="color:var(--peach-coral);">Caution: ${escapeHtml(summarizeEvidenceText(rec.negative_evidence, 130))}</div>` : ""}
          ${mapsHtml}
          <div class="chat-rec-actions">
            <button type="button" class="btn btn-soft btn-sm chat-explore-btn" data-idx="${idx}">Explore Restaurant</button>
          </div>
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
  el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
}

async function runChatRecommendationSearch() {
  const payload = buildChatRecommendPayload(chatState);
  const typingNode = appendChatMessage("Searching customer reviews & AI recommendations...", "bot");
  if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = true;

  try {
    const res = await fetch(`${API_BASE}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (typingNode) typingNode.remove();
    renderChatRecommendations(data);
    chatState = createChatState();
    const noMatches = !(data.recommendations && data.recommendations.length > 0);
    if (noMatches) {
      renderChatQuickReplies(
        ["Occasions 🎉", "Explore by Mood ❤️", "Food & Cuisine 🍽️", "Budget 💰"],
        (c) => handleChatInteraction(c, c)
      );
    } else {
      renderChatQuickReplies(["Start Over", "Back to Main Menu"], (c) => {
        if (c === "Start Over") resetChatbot();
        else showChatbotMainMenu();
      });
    }
  } catch {
    if (typingNode) typingNode.textContent = "Sorry, I couldn't fetch recommendations right now. Please try again.";
  } finally {
    if (el.chatbotSendBtn) el.chatbotSendBtn.disabled = false;
  }
}

function showChatbotMainMenu() {
  chatState = createChatState();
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
  if (!el.chatbotToggleBtn || !el.chatbotPanel || !el.chatbotCloseBtn || !el.chatbotForm) return;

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

    appendChatMessage(msg, "user");
    el.chatbotSendBtn.disabled = true;
    const typingNode = appendChatMessage("Thinking...", "bot");

    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, language: state.language || "en" }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.recommendations && data.recommendations.length > 0) {
        if (typingNode) typingNode.textContent = "Here are the top evidence-grounded matches I found:";
        renderChatRecommendations(data);
      } else if (data.status === "insufficient_evidence" || data.status === "vibe_rescue" || data.status === "ok" || data.status === "fallback") {
        if (typingNode) typingNode.remove();
        renderChatRecommendations({ recommendations: [] });
        renderChatQuickReplies(
          ["Occasions 🎉", "Explore by Mood ❤️", "Food & Cuisine 🍽️", "Budget 💰"],
          (c) => handleChatInteraction(c, c)
        );
      } else {
        if (typingNode) typingNode.textContent = data.reply || "No response received.";
      }
    } catch {
      if (typingNode) typingNode.textContent = "Sorry, I couldn't reach VibeFinder right now. Please try again.";
    } finally {
      el.chatbotSendBtn.disabled = false;
      if (el.chatbotMessages) el.chatbotMessages.scrollTop = el.chatbotMessages.scrollHeight;
    }
  });
}

const AGENTIC_DEFAULT_STEPS = [
  { step_id: "coordinator", label: "1. Understanding user requirements" },
  { step_id: "review_extraction", label: "2. Extracting restaurant reviews" },
  { step_id: "food_analysis", label: "3. Analysing food quality" },
  { step_id: "experience_analysis", label: "4. Analysing ambience and service" },
  { step_id: "value_analysis", label: "5. Evaluating value for money" },
  { step_id: "evidence_verification", label: "6. Verifying evidence" },
  { step_id: "decision_ranking", label: "7. Generating final recommendations" },
];

function renderAgenticSteps(steps, isRunning = false) {
  const panel = document.getElementById("agenticStepsPanel");
  const list = document.getElementById("agenticStepsList");
  if (!panel || !list) return;
  panel.classList.remove("hidden");

  if (isRunning) {
    list.innerHTML = AGENTIC_DEFAULT_STEPS.map(
      (s) => `
        <li class="agentic-step-item status-running">
          <div class="agentic-step-top">
            <span>${escapeHtml(s.label)}</span>
            <span class="agentic-step-badge">Running</span>
          </div>
          <span style="color:var(--text-beige);">Waiting for backend agent completion...</span>
        </li>
      `
    ).join("");
    return;
  }

  const byId = new Map((steps || []).map((s) => [s.step_id, s]));
  list.innerHTML = AGENTIC_DEFAULT_STEPS.map((def, idx) => {
    const actual = byId.get(def.step_id);
    const status = actual ? actual.status : "skipped";
    const msTxt = actual && actual.duration_ms ? `${actual.duration_ms} ms` : "";
    const detail = actual ? actual.detail : "Not executed";
    return `
      <li class="agentic-step-item status-${escapeHtml(status)}">
        <div class="agentic-step-top">
          <span>${idx + 1}. ${escapeHtml(actual ? actual.label : def.label.replace(/^\d+\.\s*/, ""))}</span>
          <span class="agentic-step-badge">${escapeHtml(status)}</span>
        </div>
        <span style="color:var(--text-beige);">${escapeHtml(detail)}${msTxt ? ` (${escapeHtml(msTxt)})` : ""}</span>
      </li>
    `;
  }).join("");
}

function renderAgenticResults(data) {
  const grid = document.getElementById("agenticResultsGrid");
  const empty = document.getElementById("agenticEmptyState");
  const meta = document.getElementById("agenticMetaSummary");
  if (!grid || !empty) return;

  if (meta && data.execution_metadata) {
    const ms = data.execution_metadata.total_duration_ms;
    meta.textContent = ms != null ? `Completed in ${ms} ms` : "";
  }

  const restaurants = data.restaurants || [];
  if (restaurants.length === 0) {
    grid.innerHTML = "";
    empty.classList.remove("hidden");
    if (data.status === "out_of_domain" || data.status === "greeting") {
      empty.innerHTML = `<strong>VibeFinder Review Intelligence</strong><p style="margin:8px 0 0;">${escapeHtml(data.message || "Tell me your preferred cuisine, budget, or dining occasion.")}</p>`;
    } else {
      empty.innerHTML = `${buildChatNoResultsMarkup()}`;
    }
    return;
  }

  empty.classList.add("hidden");
  grid.innerHTML = restaurants
    .map((r) => {
      const scoreBadge = (label, val) =>
        `<div class="agentic-score-pill"><span>${escapeHtml(label)}</span><strong>${val != null ? `${escapeHtml(val)} / 5` : "N/A"}</strong></div>`;
      const ratingTxt = r.rating != null ? `${r.rating} ★` : "Not rated";
      const costTxt = r.cost != null ? `₹${r.cost} for two` : "Cost unavailable";
      const locTxt = formatLocationDisplay({ address: r.address, location: r.location });
      const mapsHtml = r.google_maps_url
        ? `<a href="${escapeHtml(r.google_maps_url)}" target="_blank" rel="noopener noreferrer" class="btn btn-maps btn-sm">📍 View on Google Maps</a>`
        : "";
      const posTxt = (r.positive_findings || []).map((x) => summarizeEvidenceText(x, 140)).join(" • ");
      const negTxt = (r.negative_findings || []).map((x) => summarizeEvidenceText(x, 120)).join(" • ");

      return `
        <article class="agentic-card">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
            <div>
              <h3 style="margin:0 0 4px; font-size:1.1rem;">${escapeHtml(r.name)}</h3>
              <div style="font-size:0.84rem; color:var(--text-beige);">${escapeHtml(r.cuisine || "Cuisine unavailable")} • ${escapeHtml(ratingTxt)} • ${escapeHtml(costTxt)}</div>
            </div>
            <span class="agentic-step-badge">Confidence ${escapeHtml(Number(r.confidence || 0).toFixed(2))}</span>
          </div>
          <div style="font-size:0.83rem; color:var(--text-beige);">📍 ${escapeHtml(locTxt)}</div>
          <div class="agentic-scores-grid">
            ${scoreBadge("Food", r.food_score)}
            ${scoreBadge("Ambience", r.ambience_score)}
            ${scoreBadge("Service", r.service_score)}
            ${scoreBadge("Value", r.value_score)}
          </div>
          <div style="font-size:0.86rem; color:var(--text-cream);">${escapeHtml(cleanEvidenceText(r.explanation))}</div>
          ${posTxt ? `<div class="evidence-box evidence-pos"><strong>Positive Findings</strong>${escapeHtml(posTxt)}</div>` : ""}
          ${negTxt ? `<div class="evidence-box evidence-neg"><strong>Caution Findings</strong>${escapeHtml(negTxt)}</div>` : ""}
          ${mapsHtml}
        </article>
      `;
    })
    .join("");
}

function initAgenticIntelligence() {
  const form = document.getElementById("agenticForm");
  const input = document.getElementById("agenticQueryInput");
  const runBtn = document.getElementById("agenticRunBtn");
  const empty = document.getElementById("agenticEmptyState");
  if (!form || !input || !runBtn) return;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = (input.value || "").trim();
    if (!query) return;

    runBtn.disabled = true;
    if (empty) empty.classList.add("hidden");
    renderAgenticSteps([], true);

    try {
      const res = await fetch(`${API_BASE}/api/agentic/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: 3, language: state.language || "en" }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderAgenticSteps(data.steps || [], false);
      renderAgenticResults(data);
    } catch {
      renderAgenticSteps([], false);
      if (empty) {
        empty.classList.remove("hidden");
        empty.textContent = "Unable to complete multi-agent analysis right now. Please try again.";
      }
    } finally {
      runBtn.disabled = false;
    }
  });
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    initLanguage();
    initScrollEffects();
    initNavigation();
    initInteractions();
    initAgenticIntelligence();
    loadFilters();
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
  };
}
