/* VibeFinder Frontend Application (Phase 8) */
const API_BASE = (typeof window !== "undefined" && window.VIBEFINDER_API_BASE) || "";

const state = {
  selectedOccasion: null,
  lastRecommendations: [],
  lastData: null,
  userCoords: null,
};

function haversineDistanceKm(lat1, lon1, lat2, lon2) {
  const toRad = (deg) => (deg * Math.PI) / 180;
  const R = 6371.0;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return R * c;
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

function formatDistanceDisplay(item, userCoords) {
  if (
    userCoords &&
    item.latitude !== null &&
    item.latitude !== undefined &&
    item.longitude !== null &&
    item.longitude !== undefined
  ) {
    const km = haversineDistanceKm(
      userCoords.lat,
      userCoords.lng,
      Number(item.latitude),
      Number(item.longitude)
    );
    return `Approximate distance: ${km.toFixed(1)} km`;
  }
  return "Distance unavailable";
}

function buildGoogleMapsUrl(item) {
  const parts = [item.restaurant_name, item.address || item.location || ""].filter(
    (p) => p && String(p).trim()
  );
  const query = parts.join(", ");
  return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(query)}`;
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
      }
    : {};

function cleanEvidenceText(text) {
  if (!text) return "";
  return String(text).replace(/^\[[0-9a-f]{8,24}\]\s*/i, "").trim();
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

function buildNeutralPlaceholderMarkup(restaurantName) {
  return `
    <div class="rec-image-placeholder" role="img" aria-label="${escapeHtml(restaurantName)} neutral restaurant placeholder">
      <svg viewBox="0 0 64 64" width="44" height="44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <circle cx="32" cy="32" r="28" fill="#151316" fill-opacity="0.85" stroke="#FF7138" stroke-width="2"/>
        <path d="M23 19V31C23 33.2 24.8 35 27 35V46M27 19V28M31 19V31C31 33.2 29.2 35 27 35" stroke="#F5BD70" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M40 19C42.5 22 42.5 27.5 40 31V46" stroke="#F5BD70" stroke-width="2.2" stroke-linecap="round"/>
      </svg>
      <span>No verified restaurant photo in dataset</span>
    </div>
  `;
}

function renderCardImageMarkup(rec) {
  const candidateUrl = rec.image_url || rec.photo_url || null;
  if (isValidImageUrl(candidateUrl)) {
    return `<img src="${escapeHtml(candidateUrl)}" alt="${escapeHtml(rec.restaurant_name)}" loading="lazy" onerror="window.handleCardImageError(this, '${escapeHtml(rec.restaurant_name)}')" />`;
  }
  return buildNeutralPlaceholderMarkup(rec.restaurant_name || "Restaurant");
}

function handleCardImageError(imgEl, restaurantName) {
  if (!imgEl || !imgEl.parentElement) return;
  const wrap = imgEl.parentElement;
  const ratingPill = wrap.querySelector(".rec-rating-pill");
  const pillHtml = ratingPill ? ratingPill.outerHTML : "";
  wrap.innerHTML = buildNeutralPlaceholderMarkup(restaurantName || "Restaurant") + pillHtml;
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
    if (shouldShowOutOfDomainState(data)) {
      if (el.oodReason) {
        el.oodReason.textContent =
          data.insufficient_evidence_reason ||
          (data.vibe_rescue && data.vibe_rescue.reason) ||
          "We couldn't find matching restaurant evidence for that request. Try one of these popular dining searches:";
      }
      if (el.outOfDomainState) el.outOfDomainState.classList.remove("hidden");
    } else if (el.outOfDomainState) {
      el.outOfDomainState.classList.add("hidden");
    }
  } else {
    el.emptyState.classList.add("hidden");
    if (el.outOfDomainState) el.outOfDomainState.classList.add("hidden");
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
        const distanceText = formatDistanceDisplay(rec, state.userCoords);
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

              <div class="distance-row">
                <span class="nav-icon" aria-hidden="true">🧭</span>
                <span>${escapeHtml(distanceText)}${distanceText === "Distance unavailable" ? " (use Google Maps for route distance)" : ""}</span>
              </div>

              <div class="badge-row">
                <span class="pill-badge ${truthClass}">${truthLabel}</span>
                <span class="pill-badge ${occClass}">Occasion: ${escapeHtml(occStatus)}</span>
              </div>

              <p style="margin:0; font-size:0.92rem;">${escapeHtml(rec.match_reason)}</p>

              <div class="evidence-box evidence-pos">
                <strong>Positive Review Evidence</strong>
                ${escapeHtml(cleanEvidenceText(rec.positive_evidence) || "Not enough review evidence available yet.")}
              </div>

              ${
                rec.negative_evidence
                  ? `<div class="evidence-box evidence-neg">
                      <strong>Negative / Caution Evidence</strong>
                      ${escapeHtml(cleanEvidenceText(rec.negative_evidence))}
                    </div>`
                  : ""
              }

              <div class="rec-footer">
                <div class="card-actions-row">
                  <a href="${escapeHtml(mapsUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-maps">
                    View on Google Maps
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
  if (data.vibe_rescue && data.vibe_rescue.triggered) {
    const vr = data.vibe_rescue;
    const altsHtml = (vr.alternatives || [])
      .map(
        (alt) => `
          <div class="rescue-alt-card">
            <h4 style="margin:0 0 4px;">${escapeHtml(alt.restaurant_name)}</h4>
            <div style="font-size:0.84rem; color:var(--text-muted); margin-bottom:8px;">
              ${escapeHtml(alt.location || "Location unavailable")} • ${escapeHtml(alt.cuisine || "Cuisine unavailable")} • ${alt.rating !== null && alt.rating !== undefined ? `${escapeHtml(alt.rating)} ★` : "Not rated"}
            </div>
            <p style="font-size:0.88rem; margin:0 0 8px;">${escapeHtml(alt.mismatch_explanation)}</p>
            ${alt.positive_evidence ? `<div style="font-size:0.82rem; margin-bottom:4px;"><strong>Positive:</strong> ${escapeHtml(alt.positive_evidence)}</div>` : ""}
            ${alt.negative_evidence ? `<div style="font-size:0.82rem;"><strong>Caution:</strong> ${escapeHtml(alt.negative_evidence)}</div>` : ""}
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
    <p style="font-size:0.86rem; color:var(--text-beige); margin-top:-6px;">🧭 ${escapeHtml(formatDistanceDisplay(rec, state.userCoords))}</p>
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
  };
}

async function runSearch() {
  const payload = buildSearchPayload();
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
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    initScrollEffects();
    initNavigation();
    initInteractions();
    loadFilters();
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    haversineDistanceKm,
    formatLocationDisplay,
    formatDistanceDisplay,
    buildGoogleMapsUrl,
    buildGoogleMapsDirectionsUrl,
    isValidImageUrl,
    renderCardImageMarkup,
    shouldShowOutOfDomainState,
  };
}
