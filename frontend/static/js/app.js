// DisasterLens AI — frontend application logic.
// Talks only to the real FastAPI backend (see config.js). No mock data.

(() => {
  "use strict";

  const DAMAGE_COLORS = {
    "no-damage": "#228b22",
    "minor-damage": "#f0d228",
    "major-damage": "#ff8c00",
    "destroyed": "#dc1414",
  };

  // Change-region colors follow the change-map's own legend (teal for
  // unchanged, gray for Stage1/Stage2 disagreement), not the damage-overlay
  // legend above - these regions live in the "Before vs After" section,
  // which already uses that palette (see the legend swatches in index.html).
  const REGION_STATUS_COLORS = {
    "no-damage": "#14b8a6",
    "minor-damage": "#f0d228",
    "major-damage": "#ff8c00",
    "destroyed": "#dc1414",
    "background": "#9ca3af",
  };

  const REVIEW_REASON_LABELS = {
    low_confidence: "Low confidence",
    ambiguous_margin: "Ambiguous margin",
    severe_damage_uncertain: "Severe damage, uncertain",
    stage_disagreement: "Stage disagreement",
  };
  const formatReviewReason = (reason) => REVIEW_REASON_LABELS[reason] || reason;

  // Sprint 4: priority is its own escalation scale (LOW calm -> CRITICAL
  // urgent), distinct from both the damage-class palette and the
  // confidence palette - see the data-priority CSS rules in style.css.
  const PRIORITY_COLORS = { LOW: "#9ca3af", MEDIUM: "#f0d228", HIGH: "#ffa733", CRITICAL: "#f87171" };
  const CONFIDENCE_DOT_COLORS = { HIGH: "#4ade80", MEDIUM: "#f0d228", LOW: "#f87171" };

  const state = {
    files: { pre: null, post: null },
    backendReady: false,
    lastResult: null,
    analysisId: null,
    historyEnabled: null,
    analysisInFlight: false,
    activeView: "original",
    inspectMode: "regions", // "regions" | "buildings" | "zones" - see the Inspect toggle (Sprint 2/4)
    buildingFilters: { reviewOnly: false, confidence: "all", priority: "all", severity: "all", sort: "priority" },
    selectedZoneId: null,
    selectedEntity: null, // { type: "building"|"zone", id } - single source of truth (Sprint 5)
    calibrationReport: null, // fetched once at init (Sprint 7) - describes the loaded checkpoint, not any one analysis
    backendDevice: null, // "mps" | "cuda" | "cpu" | null - from /health, used so the loading view never claims a device it isn't actually running on (Sprint 8)
  };

  // Sprint 8: the loading view's device claim must always reflect the
  // real /health response, never a hardcoded assumption (this pipeline
  // now also runs in Docker/CPU-only deployments, not just local Apple
  // Silicon dev machines - see README "Deployment").
  function formatDeviceLabel(device) {
    if (device === "mps") return "Apple Silicon (MPS)";
    if (device === "cuda") return "GPU (CUDA)";
    if (device === "cpu") return "CPU";
    return "the backend";
  }

  // ---------- DOM refs ----------
  const el = (id) => document.getElementById(id);
  const dashboardView = el("dashboardView");
  const loadingView = el("loadingView");
  const sectionNav = el("sectionNav");
  const sectionNavLinks = Array.from(document.querySelectorAll(".section-nav__link"));
  const loadingTitle = el("loadingTitle");
  const loadingSub = el("loadingSub");
  const resultsView = el("resultsView");
  const historyStatus = el("historyStatus");
  const historyList = el("historyList");
  const historyRefresh = el("historyRefresh");
  const historyMore = el("historyMore");
  let historyCursor = null;

  const dropzones = { pre: el("dropzonePre"), post: el("dropzonePost") };
  const fileInputs = { pre: el("filePre"), post: el("filePost") };
  const previews = { pre: el("previewPre"), post: el("previewPost") };
  const clearButtons = { pre: el("clearPre"), post: el("clearPost") };

  const thresholdInput = el("thresholdInput");
  const thresholdValue = el("thresholdValue");
  const minSamplesInput = el("minSamplesInput");
  const analyzeBtn = el("analyzeBtn");
  const modelNotice = el("modelNotice");
  const modelNoticeTitle = el("modelNoticeTitle");
  const modelNoticeMessage = el("modelNoticeMessage");

  const errorBanner = el("errorBanner");
  const errorBannerText = el("errorBannerText");
  const dismissError = el("dismissError");

  const viewerImage = el("viewerImage");
  const tabs = Array.from(document.querySelectorAll(".tab"));
  const newAnalysisBtn = el("newAnalysisBtn");

  const changeUnavailable = el("changeUnavailable");
  const changeUnavailableText = el("changeUnavailableText");
  const changeAvailableContent = el("changeAvailableContent");
  const comparePreImg = el("comparePreImg");
  const comparePostImg = el("comparePostImg");
  const changeMapImage = el("changeMapImage");

  const changeRegionsOverlay = el("changeRegionsOverlay");
  const changeRegionsList = el("changeRegionsList");
  const changeRegionsEmpty = el("changeRegionsEmpty");
  const changeRegionsFilteredEmpty = el("changeRegionsFilteredEmpty");
  const inspectModeHint = el("inspectModeHint");
  const inspectHintLabel = el("inspectHintLabel");
  const inspectToggleButtons = Array.from(document.querySelectorAll(".inspect-toggle__btn"));

  const inspectControls = el("inspectControls");
  const reviewOnlyFilter = el("reviewOnlyFilter");
  const confidenceFilter = el("confidenceFilter");
  const priorityFilter = el("priorityFilter");
  const severityFilter = el("severityFilter");
  const buildingSort = el("buildingSort");
  const clearFiltersBtn = el("clearFiltersBtn");

  const priorityDashboard = el("priorityDashboard");
  const dashTotalBuildings = el("dashTotalBuildings");
  const dashCriticalHigh = el("dashCriticalHigh");
  const dashZoneCount = el("dashZoneCount");
  const dashReviewCount = el("dashReviewCount");
  const dashAvgConfidence = el("dashAvgConfidence");
  const dashSevereCount = el("dashSevereCount");
  const dashCriticalHighTile = el("dashCriticalHighTile");
  const dashZoneCountTile = el("dashZoneCountTile");
  const dashReviewCountTile = el("dashReviewCountTile");
  const dashSevereCountTile = el("dashSevereCountTile");
  const inspectSectionAnchor = el("changeRegionsSection");

  const distributionPanel = el("distributionPanel");
  const priorityDistBar = el("priorityDistBar");
  const priorityDistLegend = el("priorityDistLegend");
  const confidenceDistBar = el("confidenceDistBar");
  const confidenceDistLegend = el("confidenceDistLegend");
  const damageDistBar = el("damageDistBar");
  const damageDistLegend = el("damageDistLegend");

  const zoneDetailPanel = el("zoneDetailPanel");
  const zoneDetailTitle = el("zoneDetailTitle");
  const zoneDetailClose = el("zoneDetailClose");
  const zoneDetailList = el("zoneDetailList");

  const operationalMapSection = el("operationalMapSection");
  const mapViewport = el("mapViewport");
  const mapWorld = el("mapWorld");
  const mapBaseImage = el("mapBaseImage");
  const mapZoneLayer = el("mapZoneLayer");
  const mapMarkerLayer = el("mapMarkerLayer");
  const mapZoomIn = el("mapZoomIn");
  const mapZoomOut = el("mapZoomOut");
  const mapResetView = el("mapResetView");
  const mapEmpty = el("mapEmpty");
  const mapShowZones = el("mapShowZones");
  const mapReviewOnlyFilter = el("mapReviewOnlyFilter");
  const mapPriorityFilter = el("mapPriorityFilter");
  const mapSeverityFilter = el("mapSeverityFilter");
  const mapSelectionEmpty = el("mapSelectionEmpty");
  const mapSelectionContent = el("mapSelectionContent");

  const calibrationPanel = el("calibrationPanel");
  const calibrationSubtitle = el("calibrationSubtitle");
  const calTemperature = el("calTemperature");
  const calEceRaw = el("calEceRaw");
  const calEceCalibrated = el("calEceCalibrated");
  const calValPixels = el("calValPixels");
  const calibrationChart = el("calibrationChart");
  const calibrationUnavailableNote = el("calibrationUnavailableNote");

  const severityUnavailable = el("severityUnavailable");
  const severityUnavailableText = el("severityUnavailableText");
  const severityAvailableContent = el("severityAvailableContent");
  const severityMapImage = el("severityMapImage");

  const generateReportBtn = el("generateReportBtn");
  const reportErrorBanner = el("reportErrorBanner");
  const reportErrorBannerText = el("reportErrorBannerText");
  const reportDismissError = el("reportDismissError");

  const apiKeyModal = el("apiKeyModal");
  const apiKeyInput = el("apiKeyInput");
  const apiKeyModalError = el("apiKeyModalError");
  const apiKeyCancelBtn = el("apiKeyCancelBtn");
  const apiKeySubmitBtn = el("apiKeySubmitBtn");

  const apiStatusDot = document.querySelector("#apiStatus .status-dot");
  const apiStatusText = document.querySelector("#apiStatus .status-text");

  const apiUrl = (path) => `${APP_CONFIG.API_BASE_URL}${path}`;

  // ---------- API key auth (Sprint 12) ----------
  // Only relevant when the server has TERRASHIELD_API_KEY configured (see
  // api/auth.py) - a no-op for the vast majority of local/dev
  // deployments, which have no key set. sessionStorage (not localStorage):
  // cleared when the tab closes, never silently persists a secret across
  // browser sessions.
  const API_KEY_STORAGE_KEY = "terrashield_api_key";

  function getStoredApiKey() {
    try {
      return sessionStorage.getItem(API_KEY_STORAGE_KEY) || "";
    } catch {
      return ""; // storage can throw in locked-down contexts (e.g. private browsing) - fail open to "no key"
    }
  }
  function setStoredApiKey(key) {
    try {
      sessionStorage.setItem(API_KEY_STORAGE_KEY, key);
    } catch {
      /* best-effort - see getStoredApiKey */
    }
  }
  function authHeaders() {
    const key = getStoredApiKey();
    return key ? { "X-API-Key": key } : {};
  }

  let pendingAuthRetry = null;

  function showApiKeyModal(retryFn) {
    pendingAuthRetry = retryFn;
    apiKeyModalError.hidden = true;
    apiKeyInput.value = "";
    apiKeyModal.hidden = false;
    apiKeyInput.focus();
  }
  function hideApiKeyModal() {
    apiKeyModal.hidden = true;
    pendingAuthRetry = null;
  }
  apiKeyCancelBtn.addEventListener("click", hideApiKeyModal);
  apiKeyModal.addEventListener("keydown", (e) => {
    if (e.key === "Escape") hideApiKeyModal();
  });
  apiKeySubmitBtn.addEventListener("click", () => {
    const key = apiKeyInput.value.trim();
    if (!key) {
      apiKeyModalError.textContent = "Enter an API key.";
      apiKeyModalError.hidden = false;
      return;
    }
    setStoredApiKey(key);
    const retry = pendingAuthRetry;
    hideApiKeyModal();
    if (retry) retry();
  });
  apiKeyInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") apiKeySubmitBtn.click();
  });

  // ---------- Backend health check ----------
  // Sprint 6: polled on an interval (not just once on load) so a backend
  // that dies or recovers mid-session is reflected without a page reload.
  // Paused while the tab is hidden (no point polling a page nobody is
  // looking at) and forced immediately on refocus for a snappy update.
  const HEALTH_POLL_INTERVAL_MS = 20000;

  async function checkBackend() {
    try {
      const res = await fetch(
        apiUrl(APP_CONFIG.HEALTH_ENDPOINT),
        { cache: "no-store" }
      );

      if (!res.ok) {
        throw new Error(`Health check failed: ${res.status}`);
      }

      const data = await res.json();
      state.backendReady = data.status === "ok";
      state.backendDevice = state.backendReady ? data.device : null;

      if (state.backendReady) {
        apiStatusDot.dataset.state = "ok";
        apiStatusText.textContent =
          `Backend ready · ${formatDeviceLabel(data.device)}`;

        modelNotice.dataset.state = "ready";
        modelNoticeTitle.textContent = "AI Models Ready";
        modelNoticeMessage.textContent =
          "Upload two satellite images to start an analysis.";
      } else {
        apiStatusDot.dataset.state = "error";
        apiStatusText.textContent = "AI models unavailable";

        modelNotice.dataset.state = "offline";
        modelNoticeTitle.textContent = "AI Models Unavailable";
        modelNoticeMessage.textContent =
          "The server is online, but the inference models could not start. " +
          "Saved analyses are still available when history is configured.";
      }
    } catch (err) {
      state.backendReady = false;
      state.backendDevice = null;

      apiStatusDot.dataset.state = "error";
      apiStatusText.textContent = "Backend unreachable";

      modelNotice.dataset.state = "offline";
      modelNoticeTitle.textContent = "Connection Unavailable";
      modelNoticeMessage.textContent =
        "Cannot connect to the server. Check whether FastAPI " +
        "is running. The application will check again automatically.";
    }

    updateAnalyzeState();
  }
  function startHealthPolling() {
    setInterval(() => {
      if (!document.hidden) checkBackend();
    }, HEALTH_POLL_INTERVAL_MS);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) checkBackend();
    });
  }

  // ---------- Upload zones ----------
  function setupDropzone(role) {
    const zone = dropzones[role];
    const input = fileInputs[role];
    const preview = previews[role];
    const clearBtn = clearButtons[role];
    const body = zone.querySelector(".dropzone__body");

    const openPicker = () => input.click();
    body.addEventListener("click", openPicker);
    preview.addEventListener("click", openPicker);
    zone.addEventListener("keydown", (e) => {
      if (e.target === zone && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        openPicker();
      }
    });

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) setFile(role, input.files[0]);
    });

    ["dragenter", "dragover"].forEach((evt) =>
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      zone.addEventListener(evt, (e) => {
        e.preventDefault();
        zone.classList.remove("dragover");
      })
    );
    zone.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) setFile(role, file);
    });

    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      clearFile(role);
    });
  }

  const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/jpg", "image/webp", "image/tiff"];

  function setFile(role, file) {
    if (!ACCEPTED_TYPES.includes(file.type)) {
      showError(`Unsupported file type "${file.type || "unknown"}". Use PNG, JPEG, WEBP, or TIFF.`);
      return;
    }
    state.files[role] = file;

    const zone = dropzones[role];
    const preview = previews[role];
    const body = zone.querySelector(".dropzone__body");
    const clearBtn = clearButtons[role];

    // Revoke the previous preview's object URL (if the user swaps files
    // without clearing first) to avoid leaking blob memory for the session.
    if (preview.src) URL.revokeObjectURL(preview.src);

    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.hidden = false;
    body.hidden = true;
    clearBtn.hidden = false;
    zone.classList.add("filled");

    updateAnalyzeState();
  }

  function clearFile(role) {
    state.files[role] = null;
    fileInputs[role].value = "";

    const zone = dropzones[role];
    const preview = previews[role];
    const body = zone.querySelector(".dropzone__body");
    const clearBtn = clearButtons[role];

    if (preview.src) URL.revokeObjectURL(preview.src);
    preview.removeAttribute("src");
    preview.hidden = true;
    body.hidden = false;
    clearBtn.hidden = true;
    zone.classList.remove("filled");

    updateAnalyzeState();
  }

  function updateAnalyzeState() {
    analyzeBtn.disabled = !(
      state.files.pre &&
      state.files.post &&
      state.backendReady &&
      state.historyEnabled !== null &&
      !state.analysisInFlight
    );
  }

  // ---------- Threshold ----------
  thresholdInput.addEventListener("input", () => {
    thresholdValue.textContent = Number(thresholdInput.value).toFixed(2);
  });

  // Sprint 15: DBSCAN min_samples (Sprint 14 API param, previously not
  // exposed in the UI at all - server default was the only option). Clamp
  // on blur so a cleared/out-of-range field can't reach the request as
  // empty or invalid; typing itself stays unrestricted for a normal
  // editing experience.
  minSamplesInput.addEventListener("change", () => {
    const min = Number(minSamplesInput.min);
    const max = Number(minSamplesInput.max);
    const value = Math.round(Number(minSamplesInput.value));
    minSamplesInput.value = Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : min;
  });

  // ---------- Error banner ----------
  function showError(message) {
    errorBannerText.textContent = message;
    errorBanner.hidden = false;
  }
  function hideError() {
    errorBanner.hidden = true;
  }
  dismissError.addEventListener("click", hideError);

  // ---------- View switching ----------
  function showView(view) {
    dashboardView.hidden = view !== "dashboard";
    loadingView.hidden = view !== "loading";
    resultsView.hidden = view !== "results";
    sectionNav.hidden = view !== "results";
  }

  // A failed fetch() (backend down/unreachable) throws a generic TypeError
  // whose message ("Failed to fetch") is a browser internal, not something
  // a user should see - HTTP-level errors thrown below are plain Error
  // objects with an actual parsed detail message. Shared by both the
  // analyze and report-generation flows so this fallback logic exists in
  // exactly one place.
  function friendlyErrorMessage(err, networkFallback) {
    if (err instanceof TypeError) return networkFallback;
    return err.message || "Something went wrong. Please try again.";
  }

  async function getHistoryJson(path) {
    const res = await fetch(apiUrl(path), {
      headers: authHeaders(), cache: "no-store", signal: AbortSignal.timeout(10000),
    });
    if (res.status === 401) return null;
    if (!res.ok) {
      const body = await safeJson(res);
      throw new Error(body?.detail ? formatDetail(body.detail) : `History request failed (HTTP ${res.status})`);
    }
    return res.json();
  }

  async function loadHistory(append = false, promptForKey = false) {
    if (historyRefresh.disabled) return;
    historyRefresh.disabled = true;
    historyMore.disabled = true;
    historyStatus.textContent = "Loading analysis history…";
    try {
      if (!append) {
        const info = await getHistoryJson(APP_CONFIG.INFO_ENDPOINT);
        state.historyEnabled = Boolean(info?.history_enabled);
        updateAnalyzeState();
      }
      if (!state.historyEnabled) {
        historyList.replaceChildren();
        historyMore.hidden = true;
        historyStatus.textContent = "History is unavailable on this server. Analyses are shown for the current session.";
        return;
      }
      const query = append ? `?cursor=${encodeURIComponent(historyCursor)}` : "";
      const page = await getHistoryJson(APP_CONFIG.ANALYSES_ENDPOINT + query);
      if (!page) {
        historyList.replaceChildren();
        historyMore.hidden = true;
        historyStatus.textContent = "An API key is required. Select Refresh history to enter it.";
        if (promptForKey) showApiKeyModal(() => loadHistory(false, true));
        return;
      }
      if (!append) historyList.replaceChildren();
      for (const analysis of page.items) {
        const row = document.createElement("li");
        const summary = document.createElement("span");
        summary.textContent = `${new Date(analysis.created_at).toLocaleString()} · Severity ${analysis.severity}`;
        const open = document.createElement("button");
        open.type = "button";
        open.className = "btn";
        open.textContent = "View analysis";
        open.setAttribute("aria-label", `View analysis from ${summary.textContent}`);
        open.addEventListener("click", () => openHistoryAnalysis(analysis.id));
        row.append(summary, open);
        historyList.append(row);
      }
      historyCursor = page.next_cursor;
      historyMore.hidden = !historyCursor;
      historyStatus.textContent = historyList.children.length ? "" : "No analyses have been saved yet.";
    } catch (err) {
      historyStatus.textContent = friendlyErrorMessage(err, "Could not load history. Select Refresh history to retry.");
    } finally {
      historyRefresh.disabled = false;
      historyMore.disabled = false;
    }
  }

  async function openHistoryAnalysis(id) {
    if (state.analysisInFlight) return;
    state.analysisInFlight = true;
    updateAnalyzeState();
    historyStatus.textContent = "Opening saved analysis…";
    try {
      const analysis = await getHistoryJson(`${APP_CONFIG.ANALYSES_ENDPOINT}/${encodeURIComponent(id)}`);
      if (!analysis) {
        historyStatus.textContent = "An API key is required to open this analysis.";
        showApiKeyModal(() => openHistoryAnalysis(id));
        return;
      }
      state.analysisId = analysis.id;
      state.lastResult = analysis.result;
      renderResults(analysis.result);
      showView("results");
      historyStatus.textContent = "";
      const overview = el("overview");
      overview.tabIndex = -1;
      overview.focus();
    } catch (err) {
      historyStatus.textContent = friendlyErrorMessage(err, "Could not open the analysis. Select View analysis to retry.");
    } finally {
      state.analysisInFlight = false;
      updateAnalyzeState();
    }
  }

  historyRefresh.addEventListener("click", () => loadHistory(false, true));
  historyMore.addEventListener("click", () => loadHistory(true, true));

  // ---------- Analyze ----------
  analyzeBtn.addEventListener("click", runAnalysis);

  async function runAnalysis() {
    if (!state.files.pre || !state.files.post || !state.backendReady || state.analysisInFlight) return;
    state.analysisInFlight = true;
    hideError();
    showView("loading");
    analyzeBtn.disabled = true;

    // Sprint 8: honest, device-aware loading copy - never claims a
    // specific device unless /health actually reported one, and calls
    // out that CPU-only deployments (e.g. Docker without GPU passthrough)
    // are genuinely slower, not a fabricated ETA.
    if (state.backendDevice) {
      loadingSub.textContent = `Processing on ${formatDeviceLabel(state.backendDevice)}…`;
      if (state.backendDevice === "cpu") {
        loadingSub.textContent += " CPU-only inference can take noticeably longer than GPU/MPS.";
      }
    } else {
      loadingSub.textContent = "Contacting the backend…";
    }

    const formData = new FormData();
    formData.append("pre_image", state.files.pre);
    formData.append("post_image", state.files.post);
    formData.append("building_threshold", thresholdInput.value);
    formData.append("min_samples", minSamplesInput.value);

    try {
      const persistent = state.historyEnabled === true;
      const endpoint = persistent ? APP_CONFIG.ANALYSES_ENDPOINT : APP_CONFIG.PREDICT_ENDPOINT;
      const res = await fetch(apiUrl(endpoint), {
        method: "POST",
        headers: authHeaders(),
        body: formData,
      });

      if (res.status === 401) {
        showView("dashboard");
        showApiKeyModal(runAnalysis);
        return;
      }

      if (!res.ok) {
        const errBody = await safeJson(res);
        const detail = errBody && errBody.detail ? formatDetail(errBody.detail) : `Request failed (HTTP ${res.status})`;
        throw new Error(detail);
      }

      const payload = await res.json();
      const data = persistent ? payload.result : payload;
      state.analysisId = persistent ? payload.id : null;
      if (persistent) loadHistory();
      state.lastResult = data;
      renderResults(data);
      showView("results");
    } catch (err) {
      showView("dashboard");
      showError(
        friendlyErrorMessage(err, "Could not reach the backend. Make sure the server is running, then try again.")
      );
    } finally {
      state.analysisInFlight = false;
      updateAnalyzeState();
    }
  }

  async function safeJson(res) {
    try {
      return await res.json();
    } catch {
      return null;
    }
  }

  function formatDetail(detail) {
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    }
    return JSON.stringify(detail);
  }

  // ---------- Render results ----------
  function renderResults(data) {
    // Viewer tabs
    state.activeView = "original";
    tabs.forEach((t) => t.setAttribute("aria-selected", t.dataset.view === "original" ? "true" : "false"));
    setViewerImage("original");

    // Building card
    const buildingBadge = el("buildingBadge");
    const buildingDetected = data.building.pixel_fraction > 0.005; // >0.5% of pixels
    buildingBadge.textContent = buildingDetected ? "Building Detected" : "No Building Detected";
    buildingBadge.className = `badge ${buildingDetected ? "badge--yes" : "badge--no"}`;
    el("buildingProb").textContent = `${(data.building.mean_probability * 100).toFixed(1)}%`;
    el("buildingMeter").style.width = `${Math.min(100, data.building.mean_probability * 100)}%`;
    el("thresholdUsed").textContent = data.building.threshold.toFixed(2);

    // Damage classes
    const damageBadgesEl = el("damageBadges");
    damageBadgesEl.innerHTML = "";
    if (data.damage.classes_present.length === 0) {
      damageBadgesEl.innerHTML = `<span class="muted">No damage classes detected</span>`;
    } else {
      data.damage.classes_present.forEach((cls) => {
        const span = document.createElement("span");
        span.className = "badge badge--damage";
        span.style.background = DAMAGE_COLORS[cls] || "#999";
        span.textContent = formatClassName(cls);
        damageBadgesEl.appendChild(span);
      });
    }

    // Damage breakdown bars (skip background)
    const barsEl = el("damageBars");
    barsEl.innerHTML = "";
    data.damage.per_class
      .filter((c) => c.class_name !== "background")
      .forEach((c) => {
        const pct = (c.pixel_fraction * 100).toFixed(2);
        const wrap = document.createElement("div");
        wrap.innerHTML = `
          <div class="bar-item__label">
            <span>${formatClassName(c.class_name)}</span>
            <span>${pct}%</span>
          </div>
          <div class="bar-item__track">
            <div class="bar-item__fill" style="width:${pct}%; background:${DAMAGE_COLORS[c.class_name] || "#888"}"></div>
          </div>`;
        barsEl.appendChild(wrap);
      });

    // Image / timing / model info
    el("imageRes").textContent = `${data.image.width} × ${data.image.height}`;
    el("inferTime").textContent = `${data.inference_time_sec.toFixed(2)}s`;
    el("modelInfo").textContent =
      `stage1 epoch ${data.model_info.stage1_epoch} · stage2 epoch ${data.model_info.stage2_epoch} · ${data.model_info.device}`;

    renderPriorityDashboard(data);
    renderDistributionCharts(data);
    renderOperationalMap(data);
    renderChangeAnalysis(data);
    renderSeverity(data);
  }

  function formatPct(fraction) {
    return `${(fraction * 100).toFixed(1)}%`;
  }

  // ---------- Priority dashboard (Sprint 4) ----------
  // Real aggregate stats computed from the actual response - never
  // placeholder numbers. Hidden entirely if building_assessment isn't
  // available (e.g. an edge-case failure - see api/service.py), matching
  // the same available/unavailable contract every other section follows.
  function renderPriorityDashboard(data) {
    const ba = data.building_assessment;
    const za = data.zone_assessment;

    if (!ba || !ba.available || !ba.buildings.length) {
      priorityDashboard.hidden = true;
      return;
    }
    priorityDashboard.hidden = false;

    const buildings = ba.buildings;
    const criticalHigh = buildings.filter((b) => b.priority_level === "CRITICAL" || b.priority_level === "HIGH").length;
    const severeCount = buildings.filter((b) => b.damage_class === "major-damage" || b.damage_class === "destroyed").length;
    const meanConf = buildings.reduce((sum, b) => sum + b.confidence, 0) / buildings.length;

    dashTotalBuildings.textContent = ba.building_count.toLocaleString();
    dashCriticalHigh.textContent = criticalHigh.toLocaleString();
    dashZoneCount.textContent = za && za.available ? za.zone_count.toLocaleString() : "—";
    dashReviewCount.textContent = ba.review_required_count.toLocaleString();
    dashAvgConfidence.textContent = formatPct(meanConf);
    dashSevereCount.textContent = severeCount.toLocaleString();
  }

  // ---------- Distribution (Sprint 11) ----------
  // Full-spread stacked-bar view across every building in this analysis -
  // complements the Triage Overview tiles above (which only show specific
  // slices) with the whole picture in one comparative glance. Pure
  // frontend aggregation of building_assessment.buildings, already in the
  // response - no new backend data. Each bucket reuses the exact color
  // constants (PRIORITY_COLORS/CONFIDENCE_DOT_COLORS/DAMAGE_COLORS)
  // already used everywhere else in the app, so a color always means the
  // same thing regardless of which surface it appears on.
  const DAMAGE_CLASS_ORDER = ["no-damage", "minor-damage", "major-damage", "destroyed", "background"];
  const DAMAGE_DIST_COLORS = { ...DAMAGE_COLORS, background: "var(--dmg-uncertain)" };

  function renderStackedBar(barEl, legendEl, order, counts, colorMap, total, onSegmentClick) {
    barEl.innerHTML = "";
    legendEl.innerHTML = "";

    if (total === 0) {
      barEl.innerHTML = `<span class="stacked-bar__empty">No data</span>`;
      return;
    }

    order.forEach((key) => {
      const count = counts[key] || 0;
      if (count === 0) return;
      const pct = (count / total) * 100;
      const label = formatClassName(key);

      const segment = document.createElement("button");
      segment.type = "button";
      segment.className = "stacked-bar__segment";
      segment.style.background = colorMap[key] || "#9ca3af";
      segment.style.flexBasis = `${pct}%`;
      segment.setAttribute("aria-label", `${label}: ${count} building${count === 1 ? "" : "s"} (${pct.toFixed(1)}%)`);
      segment.title = `${label}: ${count} (${pct.toFixed(1)}%)`;
      segment.addEventListener("click", () => onSegmentClick(key));
      barEl.appendChild(segment);

      const legendItem = document.createElement("button");
      legendItem.type = "button";
      legendItem.className = "distribution-legend-item";
      legendItem.innerHTML =
        `<span class="distribution-legend-item__dot" style="background:${colorMap[key] || "#9ca3af"}"></span>` +
        `${label} <span class="distribution-legend-item__count">${count}</span>`;
      legendItem.addEventListener("click", () => onSegmentClick(key));
      legendEl.appendChild(legendItem);
    });
  }

  function renderDistributionCharts(data) {
    const ba = data.building_assessment;
    if (!ba || !ba.available || !ba.buildings.length) {
      distributionPanel.hidden = true;
      return;
    }
    distributionPanel.hidden = false;

    const buildings = ba.buildings;
    const total = buildings.length;

    const priorityCounts = {};
    const confidenceCounts = {};
    const damageCounts = {};
    for (const b of buildings) {
      priorityCounts[b.priority_level] = (priorityCounts[b.priority_level] || 0) + 1;
      confidenceCounts[b.confidence_level] = (confidenceCounts[b.confidence_level] || 0) + 1;
      damageCounts[b.damage_class] = (damageCounts[b.damage_class] || 0) + 1;
    }

    renderStackedBar(
      priorityDistBar, priorityDistLegend, ["CRITICAL", "HIGH", "MEDIUM", "LOW"], priorityCounts, PRIORITY_COLORS, total,
      (level) => jumpToInspect("buildings", { sort: "priority", priority: level })
    );
    renderStackedBar(
      confidenceDistBar, confidenceDistLegend, ["HIGH", "MEDIUM", "LOW"], confidenceCounts, CONFIDENCE_DOT_COLORS, total,
      (level) => jumpToInspect("buildings", { sort: "confidence", confidence: level })
    );
    renderStackedBar(
      damageDistBar, damageDistLegend, DAMAGE_CLASS_ORDER, damageCounts, DAMAGE_DIST_COLORS, total,
      (cls) => jumpToInspect("buildings", { sort: "severity", damage: cls })
    );
  }

  // ---------- Model Calibration (Sprint 7) ----------
  // Fetched once at init, not per-analysis - this describes the loaded
  // Stage 2 checkpoint itself (see GET /api/v1/calibration), not any one
  // uploaded image pair, so it never needs to be re-fetched or re-rendered
  // between analyses.
  const CALIBRATION_BUCKET_MIDPOINTS = {
    "0.20-0.50": 0.35,
    "0.50-0.80": 0.65,
    "0.80-0.95": 0.875,
    "0.95-1.00": 0.975,
  };

  async function fetchCalibrationReport() {
    try {
      const res = await fetch(apiUrl(APP_CONFIG.CALIBRATION_ENDPOINT));
      const data = await res.json();
      state.calibrationReport = res.ok ? data : { available: false };
    } catch {
      state.calibrationReport = { available: false };
    }
    renderCalibrationPanel();
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  }

  function renderReliabilityChart(report) {
    calibrationChart.innerHTML = "";
    const left = 34, right = 310, top = 10, bottom = 200;
    const x = (v) => left + v * (right - left);
    const y = (v) => bottom - v * (bottom - top);

    // Gridlines + axis labels (0/25/50/75/100%)
    for (let pct = 0; pct <= 100; pct += 25) {
      const gy = y(pct / 100);
      calibrationChart.appendChild(
        svgEl("line", { x1: left, y1: gy, x2: right, y2: gy, stroke: "var(--border)", "stroke-width": 1 })
      );
      const label = svgEl("text", { x: left - 6, y: gy + 3, "text-anchor": "end", class: "calibration-chart__axis-label" });
      label.textContent = `${pct}%`;
      calibrationChart.appendChild(label);
    }
    for (const [lbl, mid] of Object.entries(CALIBRATION_BUCKET_MIDPOINTS)) {
      const label = svgEl("text", { x: x(mid), y: bottom + 16, "text-anchor": "middle", class: "calibration-chart__axis-label" });
      label.textContent = lbl.split("-")[0];
      calibrationChart.appendChild(label);
    }
    const xTitle = svgEl("text", { x: (left + right) / 2, y: bottom + 32, "text-anchor": "middle", class: "calibration-chart__axis-title" });
    xTitle.textContent = "confidence bucket";
    calibrationChart.appendChild(xTitle);

    // Perfect-calibration diagonal (accuracy == confidence)
    calibrationChart.appendChild(
      svgEl("line", {
        x1: x(0), y1: y(0), x2: x(1), y2: y(1),
        stroke: "var(--text-muted)", "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.6,
      })
    );

    const series = [
      { data: report.bucket_accuracy_raw, color: "var(--warn)" },
      { data: report.bucket_accuracy_calibrated, color: "var(--ok)" },
    ];
    for (const { data: buckets, color } of series) {
      if (!buckets) continue;
      const points = Object.entries(CALIBRATION_BUCKET_MIDPOINTS)
        .map(([label, mid]) => ({ mid, acc: buckets[label] && buckets[label].accuracy }))
        .filter((p) => p.acc !== null && p.acc !== undefined);
      if (points.length > 1) {
        const path = points.map((p) => `${x(p.mid)},${y(p.acc)}`).join(" ");
        calibrationChart.appendChild(svgEl("polyline", { points: path, fill: "none", stroke: color, "stroke-width": 2 }));
      }
      points.forEach((p) => {
        calibrationChart.appendChild(svgEl("circle", { cx: x(p.mid), cy: y(p.acc), r: 4, fill: color }));
      });
    }
  }

  function renderCalibrationPanel() {
    const report = state.calibrationReport;
    if (!report || !report.available) {
      calibrationPanel.hidden = false;
      calibrationSubtitle.textContent = "Confidence values are a relative ranking signal only - not a calibrated probability of correctness.";
      calibrationUnavailableNote.hidden = false;
      calTemperature.textContent = "1.00";
      calEceRaw.textContent = "—";
      calEceCalibrated.textContent = "—";
      calValPixels.textContent = "—";
      calibrationChart.innerHTML = "";
      return;
    }

    calibrationPanel.hidden = false;
    calibrationUnavailableNote.hidden = true;
    calibrationSubtitle.textContent =
      `Stage 2's raw softmax confidence is temperature-scaled (T = ${report.temperature.toFixed(2)}) against ` +
      `${report.val_true_building_pixels.toLocaleString()} real validation-split pixels, closing part of the ` +
      `gap between stated confidence and measured accuracy - not perfect calibration, but a measured improvement.`;
    calTemperature.textContent = report.temperature.toFixed(2);
    calEceRaw.textContent = report.ece_raw.toFixed(3);
    calEceCalibrated.textContent = report.ece_calibrated.toFixed(3);
    calValPixels.textContent = report.val_true_building_pixels.toLocaleString();
    renderReliabilityChart(report);
  }

  // ---------- Change analysis ----------
  function renderChangeAnalysis(data) {
    const ca = data.change_analysis;

    if (!ca || !ca.available) {
      changeUnavailable.hidden = false;
      changeAvailableContent.hidden = true;
      changeUnavailableText.textContent =
        (ca && ca.message) || "Change analysis is not available for this image pair.";
      return;
    }

    changeUnavailable.hidden = true;
    changeAvailableContent.hidden = false;

    // Side-by-side: reuse the already-loaded pre-disaster preview (no new
    // blob URL needed) and the post-disaster image already returned by
    // the API for the viewer tabs.
    comparePreImg.src = previews.pre.src || "";
    comparePostImg.src = `data:image/png;base64,${data.visualizations.original_post}`;

    // Change map image is independently optional (rendering can fail even
    // when the underlying statistics succeeded) - degrade just this one
    // panel, not the whole section.
    const changeMapPanel = changeMapImage.closest(".viewer");
    if (data.visualizations.change_map) {
      changeMapImage.src = `data:image/png;base64,${data.visualizations.change_map}`;
      changeMapPanel.hidden = false;
    } else {
      changeMapPanel.hidden = true;
    }

    el("caAffectedLine").textContent = formatPct(ca.affected_building_fraction);
    el("caMajorDestroyedLine").textContent = formatPct(ca.major_destroyed_fraction);

    const levelBadge = el("caLevelBadge");
    levelBadge.textContent = ca.overall_change_level;
    levelBadge.dataset.level = ca.overall_change_level;

    el("caDetectedArea").textContent = formatPct(ca.detected_building_area_fraction);
    el("caUnchangedArea").textContent = formatPct(ca.unchanged_building_fraction);
    el("caAffectedArea").textContent = formatPct(ca.affected_building_fraction);
    el("caMajorDestroyedArea").textContent = formatPct(ca.major_destroyed_fraction);

    renderInspectPanel(data);
  }

  // ---------- Change regions (Sprint 1) & buildings (Sprint 2) ----------
  // .viewer__frame is fixed to aspect-ratio: 1/1 in CSS (style.css), so
  // object-fit:contain's letterboxing math reduces to a pure ratio
  // calculation independent of actual pixel size - no resize listener or
  // getBoundingClientRect() needed, and it stays correct for non-square
  // uploads (the API only requires pre/post to match each other, not to
  // be square).
  function computeContainRectPercent(imgW, imgH) {
    let wPct, hPct;
    if (imgW >= imgH) {
      wPct = 100;
      hPct = (imgH / imgW) * 100;
    } else {
      hPct = 100;
      wPct = (imgW / imgH) * 100;
    }
    return { leftPct: (100 - wPct) / 2, topPct: (100 - hPct) / 2, wPct, hPct };
  }

  // Sprint 1-4's Inspect panel only ever showed one item type on screen at
  // a time (Regions OR Buildings OR Zones), so matching by bare numeric id
  // was safe. Sprint 5's map shows buildings AND zones simultaneously, and
  // their id sequences are independent (a "building 3" and a "zone 3" can
  // both exist) - so selection must match on (type, id) together, never
  // id alone. This is the SINGLE selection mechanism every surface (list
  // rows, image overlay boxes, map markers, map zone shapes) goes through.
  function selectItem(type, id, item) {
    document.querySelectorAll("[data-item-type][data-item-id]").forEach((node) => {
      const match = node.dataset.itemType === type && Number(node.dataset.itemId) === Number(id);
      node.classList.toggle("active", match);
    });
    state.selectedEntity = { type, id };
    if (type === "building" || type === "zone") updateMapSelectionCard(type, item);
  }

  // Normalizes a ChangeRegion, BuildingInstance, or AffectedZone into the
  // small common shape the box/row renderer needs, so all three modes
  // share one rendering path instead of three near-duplicate ones.
  // `badgeAttr`/`badgeValue` picks which badge color language applies
  // (see style.css: data-level for change/severity, data-confidence for
  // Sprint 3, data-priority for Sprint 4 - each scale means something
  // different, so they're deliberately separate attributes, never reused
  // for a different scale's values).
  function regionItemView(r) {
    return {
      type: "region",
      id: r.region_id,
      color: REGION_STATUS_COLORS[r.dominant_class] || "#9ca3af",
      label: formatClassName(r.dominant_class),
      refText: "",
      ariaLabel: `Region ${r.region_id}: ${formatClassName(r.dominant_class)}, ${r.status}, ${formatPct(r.affected_fraction)} affected`,
      sizeText: `${r.area.toLocaleString()} px`,
      badgeAttr: "level",
      badgeValue: r.change_level,
      badgeText: r.change_level,
      metricText: r.severity_score !== null ? r.severity_score.toFixed(1) : "—",
      flagged: false,
      flagTitle: "",
      dotColor: null,
    };
  }

  function buildingItemView(b) {
    const flagTitle = b.review_required
      ? `Needs review: ${b.review_reasons.map(formatReviewReason).join(", ")}`
      : "";
    return {
      type: "building",
      id: b.building_id,
      color: PRIORITY_COLORS[b.priority_level] || "#9ca3af",
      label: formatClassName(b.damage_class),
      refText: `region ${b.region_id}`,
      ariaLabel:
        `Building ${b.building_id}: ${formatClassName(b.damage_class)}, priority ${b.priority_level}, ` +
        `confidence ${formatPct(b.confidence)} (${b.confidence_level}), calibrated ${formatPct(b.calibrated_confidence)}` +
        (b.review_required ? `, ${flagTitle}` : ""),
      sizeText: `${b.area.toLocaleString()} px`,
      badgeAttr: "priority",
      badgeValue: b.priority_level,
      badgeText: b.priority_level,
      metricText: b.priority_score.toFixed(0),
      flagged: b.review_required,
      flagTitle,
      dotColor: CONFIDENCE_DOT_COLORS[b.confidence_level] || "#9ca3af",
    };
  }

  function zoneItemView(z) {
    const flagTitle = z.review_required_count > 0 ? `${z.review_required_count} building(s) need review` : "";
    return {
      type: "zone",
      id: z.zone_id,
      color: PRIORITY_COLORS[z.priority_level] || "#9ca3af",
      label: formatClassName(z.dominant_damage_class),
      refText: `${z.affected_building_count}/${z.building_count} affected` + (z.dense_affected_zone ? " · dense" : ""),
      ariaLabel:
        `Zone ${z.zone_id}: ${z.building_count} buildings, ${z.affected_building_count} affected, ` +
        `priority ${z.priority_level}`,
      sizeText: `${z.building_count.toLocaleString()} bldg${z.building_count === 1 ? "" : "s"}`,
      badgeAttr: "priority",
      badgeValue: z.priority_level,
      badgeText: z.priority_level,
      metricText: z.priority_score.toFixed(0),
      flagged: z.review_required_count > 0,
      flagTitle,
      dotColor: null,
    };
  }

  function applyBuildingFilters(buildings) {
    const { reviewOnly, confidence, priority, severity, sort } = state.buildingFilters;
    let list = buildings;
    if (reviewOnly) list = list.filter((b) => b.review_required);
    if (confidence !== "all") list = list.filter((b) => b.confidence_level === confidence);
    if (priority !== "all") list = list.filter((b) => b.priority_level === priority);
    if (severity !== "all") list = list.filter((b) => b.damage_class === severity);

    const sorted = list.slice();
    if (sort === "priority") {
      sorted.sort((a, b) => b.priority_score - a.priority_score); // most urgent first
    } else if (sort === "confidence") {
      sorted.sort((a, b) => a.confidence - b.confidence); // least confident first - triage order
    } else if (sort === "severity") {
      sorted.sort((a, b) => (b.severity_score ?? -1) - (a.severity_score ?? -1));
    } else {
      sorted.sort((a, b) => b.area - a.area);
    }
    return sorted;
  }

  // Sprint 11: one-click reset once any filter narrows the Buildings list
  // (via the Inspect controls, the Sprint 8 KPI tiles, or the Sprint 11
  // Distribution bars - all three write into the same state.
  // buildingFilters, so one clear path covers every entry point). Leaves
  // `sort` alone - that's a display preference, not a filter narrowing
  // what's shown.
  function updateClearFiltersVisibility() {
    const f = state.buildingFilters;
    const active = f.reviewOnly || f.confidence !== "all" || f.priority !== "all" || f.severity !== "all";
    clearFiltersBtn.hidden = !active;
  }

  clearFiltersBtn.addEventListener("click", () => {
    state.buildingFilters.reviewOnly = false;
    state.buildingFilters.confidence = "all";
    state.buildingFilters.priority = "all";
    state.buildingFilters.severity = "all";
    reviewOnlyFilter.checked = false;
    confidenceFilter.value = "all";
    priorityFilter.value = "all";
    severityFilter.value = "all";
    mapReviewOnlyFilter.checked = false;
    mapPriorityFilter.value = "all";
    mapSeverityFilter.value = "all";
    if (state.lastResult) renderInspectPanel(state.lastResult);
    if (!operationalMapSection.hidden) renderMapMarkers();
  });

  function renderInspectPanel(data) {
    const mode = state.inspectMode;
    const ca = data.change_analysis;
    const ba = data.building_assessment;
    const za = data.zone_assessment;
    const allRegions = (ca && ca.available && ca.regions) || [];
    const allBuildings = (ba && ba.available && ba.buildings) || [];
    const allZones = (za && za.available && za.zones) || [];

    const modeLabels = { regions: "change regions", buildings: "buildings", zones: "affected zones" };
    inspectHintLabel.textContent = modeLabels[mode];
    const modeHints = {
      regions: "Each region is a discrete connected component of the detected building area.",
      buildings: "Each building is a status-homogeneous sub-cluster within one change region — a connected-component approximation, not true building-instance segmentation (see README).",
      zones: "Each zone is a spatially-connected group of buildings containing at least one affected building — a model-derived grouping for triage, not an official boundary (see README).",
    };
    inspectModeHint.textContent = modeHints[mode];

    inspectControls.hidden = mode !== "buildings";
    updateClearFiltersVisibility();
    if (mode !== "zones") {
      zoneDetailPanel.hidden = true;
      state.selectedZoneId = null;
    }

    let items;
    let itemView;
    let totalAvailable;

    if (mode === "buildings") {
      itemView = buildingItemView;
      totalAvailable = allBuildings.length;
      items = applyBuildingFilters(allBuildings);
    } else if (mode === "zones") {
      itemView = zoneItemView;
      totalAvailable = allZones.length;
      items = allZones;
    } else {
      itemView = regionItemView;
      totalAvailable = allRegions.length;
      items = allRegions;
    }

    changeRegionsOverlay.innerHTML = "";
    changeRegionsList.innerHTML = "";

    if (!totalAvailable) {
      changeRegionsEmpty.hidden = false;
      changeRegionsFilteredEmpty.hidden = true;
      changeRegionsOverlay.hidden = true;
      changeRegionsList.hidden = true;
      return;
    }
    changeRegionsEmpty.hidden = true;

    if (!items.length) {
      // Real items exist, but the current filter combination matched none.
      changeRegionsFilteredEmpty.hidden = false;
      changeRegionsOverlay.hidden = true;
      changeRegionsList.hidden = true;
      return;
    }
    changeRegionsFilteredEmpty.hidden = true;
    changeRegionsList.hidden = false;

    // The overlay draws on top of the change-map image, so it only makes
    // sense to show when that image actually rendered (independent
    // degradation - see api/service.py's change_map_arr handling).
    const changeMapAvailable = !!data.visualizations.change_map;
    if (changeMapAvailable) {
      changeRegionsOverlay.hidden = false;
      const rect = computeContainRectPercent(data.image.width, data.image.height);
      changeRegionsOverlay.style.left = `${rect.leftPct}%`;
      changeRegionsOverlay.style.top = `${rect.topPct}%`;
      changeRegionsOverlay.style.width = `${rect.wPct}%`;
      changeRegionsOverlay.style.height = `${rect.hPct}%`;

      items.forEach((item) => {
        const view = itemView(item);
        const [x, y, w, h] = item.bbox;

        const box = document.createElement("button");
        box.type = "button";
        box.className = "region-box" + (view.flagged ? " needs-review" : "");
        box.dataset.itemType = view.type;
        box.dataset.itemId = view.id;
        box.style.left = `${(x / data.image.width) * 100}%`;
        box.style.top = `${(y / data.image.height) * 100}%`;
        box.style.width = `${(w / data.image.width) * 100}%`;
        box.style.height = `${(h / data.image.height) * 100}%`;
        box.style.borderColor = view.color;
        box.setAttribute("aria-label", view.ariaLabel);
        if (view.flagTitle) box.title = view.flagTitle;
        box.innerHTML = `<span class="region-box__label" style="background:${view.color}">${view.id}</span>`;
        box.addEventListener("click", () => handleItemClick(item, view));
        changeRegionsOverlay.appendChild(box);
      });
    } else {
      changeRegionsOverlay.hidden = true;
    }

    items.forEach((item) => {
      const row = buildItemRow(itemView(item));
      row.addEventListener("click", () => handleItemClick(item, itemView(item)));
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          handleItemClick(item, itemView(item));
        }
      });
      changeRegionsList.appendChild(row);
    });
  }

  // Builds one list row for the main Inspect list AND the zone-detail
  // drill-down list, so both share exactly the same markup/labels instead
  // of two hand-maintained templates. Takes only `view` (not the raw
  // item) - regions/buildings/zones each format their own size text
  // (px area vs. building count) into view.sizeText, so this function
  // stays agnostic to which item type it's rendering.
  function buildItemRow(view) {
    const row = document.createElement("div");
    row.className = "region-row" + (view.flagged ? " needs-review" : "");
    row.dataset.itemType = view.type;
    row.dataset.itemId = view.id;
    row.tabIndex = 0;
    row.setAttribute("role", "listitem");
    if (view.flagTitle) row.title = view.flagTitle;
    const dot = view.dotColor ? `<span class="confidence-dot" style="background:${view.dotColor}"></span>` : "";
    const flag = view.flagged ? '<span class="region-row__flag" aria-hidden="true">⚑</span>' : "";
    row.innerHTML = `
      <span class="region-row__id" style="background:${view.color}">${view.id}</span>
      <span class="region-row__class">${dot}${flag}${view.label}</span>
      <span class="region-row__area">${view.sizeText}</span>
      <span class="region-row__ref">${view.refText}</span>
      <span class="badge" data-${view.badgeAttr}="${view.badgeValue}">${view.badgeText}</span>
      <span class="region-row__severity">${view.metricText}</span>
    `;
    return row;
  }

  // Selecting an item always highlights it everywhere it appears (list
  // row, image-overlay box, map marker/zone shape) and updates the map's
  // Selection panel; selecting a zone additionally opens the Inspect
  // panel's zone -> building drill-down. Checked on the item's own type,
  // not the current Inspect mode, since Sprint 5's map can select a zone
  // while Buildings (or no) Inspect mode is active.
  function handleItemClick(item, view) {
    selectItem(view.type, view.id, item);
    if (view.type === "zone") showZoneDetail(item);
  }

  function showZoneDetail(zone) {
    state.selectedZoneId = zone.zone_id;
    const ba = state.lastResult && state.lastResult.building_assessment;
    const members = ba && ba.available ? ba.buildings.filter((b) => b.zone_id === zone.zone_id) : [];

    zoneDetailTitle.textContent =
      `Zone ${zone.zone_id} — ${zone.building_count} building${zone.building_count === 1 ? "" : "s"}, ` +
      `${zone.affected_building_count} affected`;
    zoneDetailList.innerHTML = "";
    members
      .slice()
      .sort((a, b) => b.priority_score - a.priority_score)
      .forEach((b) => {
        const row = buildItemRow(buildingItemView(b));
        row.addEventListener("click", () => handleItemClick(b, buildingItemView(b)));
        zoneDetailList.appendChild(row);
      });
    zoneDetailPanel.hidden = false;
  }

  // ---------- Operational Map (Sprint 5) ----------
  // An IMAGE-SPACE pan/zoom map: building/zone markers are plotted using
  // their real pixel bbox/centroid coordinates, already computed
  // server-side, on top of the analyzed image itself as the "basemap".
  // This pipeline has no geographic resolution for uploaded images (no
  // GSD, no lat/lon), so this is explicitly an image-space operational
  // map, never presented as real-world geographic coordinates - see
  // README "Operational Map".
  const mapState = {
    zoom: 1,
    panX: 0,
    panY: 0,
    imgW: 0,
    imgH: 0,
    minZoom: 1,
    maxZoom: 8,
    dragging: false,
    dragMoved: false,
    dragStartClientX: 0,
    dragStartClientY: 0,
    dragStartPanX: 0,
    dragStartPanY: 0,
  };

  function computeMapBaseRect() {
    const vpW = mapViewport.clientWidth || 1;
    const vpH = mapViewport.clientHeight || 1;
    const { imgW, imgH } = mapState;
    if (!imgW || !imgH) return { left: 0, top: 0, width: vpW, height: vpH };
    const scale = Math.min(vpW / imgW, vpH / imgH);
    const width = imgW * scale;
    const height = imgH * scale;
    return { left: (vpW - width) / 2, top: (vpH - height) / 2, width, height };
  }

  function applyMapTransform() {
    const rect = computeMapBaseRect();
    mapWorld.style.left = `${rect.left}px`;
    mapWorld.style.top = `${rect.top}px`;
    mapWorld.style.width = `${rect.width}px`;
    mapWorld.style.height = `${rect.height}px`;
    mapWorld.style.transform = `translate(${mapState.panX}px, ${mapState.panY}px) scale(${mapState.zoom})`;
    if (mapState.imgW && mapState.imgH) {
      mapZoneLayer.setAttribute("viewBox", `0 0 ${mapState.imgW} ${mapState.imgH}`);
    }
  }

  // Cursor/center-anchored zoom: keeps the point under the cursor (or the
  // viewport center, for the +/- buttons) fixed on screen while the zoom
  // level changes - the standard feel for any pan/zoom map control.
  function setMapZoom(newZoom, anchorClientX, anchorClientY) {
    const vpRect = mapViewport.getBoundingClientRect();
    const vx = anchorClientX != null ? anchorClientX - vpRect.left : mapViewport.clientWidth / 2;
    const vy = anchorClientY != null ? anchorClientY - vpRect.top : mapViewport.clientHeight / 2;
    const base = computeMapBaseRect();
    const oldZoom = mapState.zoom;
    const localX = (vx - base.left - mapState.panX) / oldZoom;
    const localY = (vy - base.top - mapState.panY) / oldZoom;
    const clamped = Math.min(mapState.maxZoom, Math.max(mapState.minZoom, newZoom));

    mapState.panX = vx - base.left - localX * clamped;
    mapState.panY = vy - base.top - localY * clamped;
    mapState.zoom = clamped;
    applyMapTransform();
  }

  mapZoomIn.addEventListener("click", () => setMapZoom(mapState.zoom * 1.4));
  mapZoomOut.addEventListener("click", () => setMapZoom(mapState.zoom / 1.4));
  mapResetView.addEventListener("click", () => {
    mapState.zoom = 1;
    mapState.panX = 0;
    mapState.panY = 0;
    applyMapTransform();
  });

  mapViewport.addEventListener(
    "wheel",
    (e) => {
      if (!mapState.imgW) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      setMapZoom(mapState.zoom * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  mapViewport.addEventListener("mousedown", (e) => {
    if (e.target.closest(".map-marker") || e.target.closest(".map-zone-shape")) return;
    mapState.dragging = true;
    mapState.dragMoved = false;
    mapState.dragStartClientX = e.clientX;
    mapState.dragStartClientY = e.clientY;
    mapState.dragStartPanX = mapState.panX;
    mapState.dragStartPanY = mapState.panY;
    mapViewport.classList.add("grabbing");
  });
  window.addEventListener("mousemove", (e) => {
    if (!mapState.dragging) return;
    const dx = e.clientX - mapState.dragStartClientX;
    const dy = e.clientY - mapState.dragStartClientY;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) mapState.dragMoved = true;
    mapState.panX = mapState.dragStartPanX + dx;
    mapState.panY = mapState.dragStartPanY + dy;
    applyMapTransform();
  });
  window.addEventListener("mouseup", () => {
    if (mapState.dragging) {
      mapState.dragging = false;
      mapViewport.classList.remove("grabbing");
    }
  });

  window.addEventListener("resize", () => {
    if (!operationalMapSection.hidden) applyMapTransform();
  });

  function renderOperationalMap(data) {
    const ba = data.building_assessment;
    if (!ba || !ba.available || !ba.buildings.length) {
      operationalMapSection.hidden = true;
      return;
    }
    operationalMapSection.hidden = false;

    mapState.imgW = data.image.width;
    mapState.imgH = data.image.height;
    mapState.zoom = 1;
    mapState.panX = 0;
    mapState.panY = 0;
    mapBaseImage.src = `data:image/png;base64,${data.visualizations.original_post}`;
    // renderResults() runs while resultsView is still hidden (showView("results")
    // happens after), so mapViewport has no layout box yet here - defer the
    // rect-dependent transform to the next frame, once the section is visible.
    requestAnimationFrame(() => applyMapTransform());
    renderMapMarkers();
  }

  // Redraws only the marker/zone-shape layers (filters, zone-outline
  // toggle) without touching the base image or the user's current
  // pan/zoom - reuses applyBuildingFilters() (Sprint 4) exactly, the same
  // filter state the Buildings Inspect list uses, so there is one filter
  // engine, not a second copy for the map.
  function renderMapMarkers() {
    const data = state.lastResult;
    if (!data) return;
    const ba = data.building_assessment;
    const za = data.zone_assessment;
    const allBuildings = (ba && ba.available && ba.buildings) || [];
    const zones = (za && za.available && za.zones) || [];

    mapMarkerLayer.innerHTML = "";
    mapZoneLayer.innerHTML = "";

    if (mapShowZones.checked) {
      zones.forEach((z) => {
        const [x, y, w, h] = z.bbox;
        const color = PRIORITY_COLORS[z.priority_level] || "#9ca3af";
        const isActive = state.selectedEntity && state.selectedEntity.type === "zone" && state.selectedEntity.id === z.zone_id;

        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", x);
        rect.setAttribute("y", y);
        rect.setAttribute("width", w);
        rect.setAttribute("height", h);
        rect.setAttribute("rx", 6);
        rect.setAttribute("fill", color);
        rect.setAttribute("fill-opacity", "0.12");
        rect.setAttribute("stroke", color);
        rect.setAttribute("stroke-width", 2);
        rect.setAttribute("class", "map-zone-shape" + (isActive ? " active" : ""));
        rect.dataset.itemType = "zone";
        rect.dataset.itemId = z.zone_id;
        rect.addEventListener("click", () => handleItemClick(z, zoneItemView(z)));
        mapZoneLayer.appendChild(rect);

        const fontSize = Math.max(16, Math.min(w, h) * 0.15);
        const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
        label.setAttribute("x", x + 6);
        label.setAttribute("y", y + fontSize + 4);
        label.setAttribute("class", "map-zone-label");
        label.setAttribute("fill", color);
        label.setAttribute("font-size", fontSize);
        label.textContent = `Zone ${z.zone_id}`;
        mapZoneLayer.appendChild(label);
      });
    }

    const filtered = applyBuildingFilters(allBuildings).slice().reverse(); // paint low priority first, high priority last (on top)

    if (!filtered.length) {
      mapEmpty.hidden = false;
      mapEmpty.textContent = allBuildings.length
        ? "No buildings match the current map filters."
        : "No buildings to place on the map for this pair.";
    } else {
      mapEmpty.hidden = true;
    }

    filtered.forEach((b) => {
      const view = buildingItemView(b);
      const isActive = state.selectedEntity && state.selectedEntity.type === "building" && state.selectedEntity.id === b.building_id;

      const marker = document.createElement("button");
      marker.type = "button";
      marker.className = "map-marker" + (b.review_required ? " needs-review" : "") + (isActive ? " active" : "");
      marker.style.left = `${(b.centroid[0] / mapState.imgW) * 100}%`;
      marker.style.top = `${(b.centroid[1] / mapState.imgH) * 100}%`;
      marker.style.background = view.color;
      marker.dataset.itemType = "building";
      marker.dataset.itemId = b.building_id;
      marker.setAttribute("aria-label", view.ariaLabel);
      if (view.flagTitle) marker.title = view.flagTitle;
      marker.addEventListener("click", () => handleItemClick(b, view));
      mapMarkerLayer.appendChild(marker);
    });
  }

  function mapStatRow(label, value) {
    return `<div class="map-selection__row"><span>${label}</span><span>${value}</span></div>`;
  }

  // Sprint 11: severity_score's color band reuses the exact documented
  // 25/50/75 cut points from inference/severity.py's SEVERITY_LEVEL_
  // THRESHOLDS (also echoed in the API response as severity.level_
  // thresholds, and the same cut points priority_level already reuses
  // for buildings) - not a new classification, just visualizing an
  // existing, established one. Colors match the .badge[data-level] CSS.
  const SEVERITY_LEVEL_THRESHOLDS = { LOW: 25, MODERATE: 50, HIGH: 75 };
  const SEVERITY_GAUGE_COLORS = { LOW: "#4ade80", MODERATE: "#f0d228", HIGH: "#ffa733", CRITICAL: "#f87171" };
  function severityGaugeColor(score) {
    if (score < SEVERITY_LEVEL_THRESHOLDS.LOW) return SEVERITY_GAUGE_COLORS.LOW;
    if (score < SEVERITY_LEVEL_THRESHOLDS.MODERATE) return SEVERITY_GAUGE_COLORS.MODERATE;
    if (score < SEVERITY_LEVEL_THRESHOLDS.HIGH) return SEVERITY_GAUGE_COLORS.HIGH;
    return SEVERITY_GAUGE_COLORS.CRITICAL;
  }

  function mapGaugeRow(label, value, max, color) {
    const pct = Math.max(0, Math.min(100, (value / max) * 100));
    return `
      <div class="map-selection__gauge-row">
        <div class="map-selection__row"><span>${label}</span><span>${value.toFixed(1)} / ${max}</span></div>
        <div class="map-selection__gauge"><div class="map-selection__gauge-fill" style="width:${pct}%; background:${color}"></div></div>
      </div>
    `;
  }

  // Populates the map's own Selection card - reachable regardless of
  // which surface (map marker, Inspect list row, image-overlay box)
  // triggered the selection, so the map is never "out of sync" with the
  // rest of the dashboard (Sprint 5 requirement: single source of truth).
  function updateMapSelectionCard(type, item) {
    mapSelectionEmpty.hidden = true;
    mapSelectionContent.hidden = false;
    mapSelectionContent.innerHTML = "";

    if (type === "building") {
      const b = item;
      const color = PRIORITY_COLORS[b.priority_level] || "#9ca3af";
      const confColor = CONFIDENCE_DOT_COLORS[b.confidence_level] || "#9ca3af";
      const header = document.createElement("div");
      header.innerHTML = `
        <div class="map-selection__title">
          <span class="region-row__id" style="background:${color}">${b.building_id}</span>
          <strong>${formatClassName(b.damage_class)}</strong>
          <span class="badge" data-priority="${b.priority_level}">${b.priority_level}</span>
        </div>
        ${mapStatRow("Status", formatClassName(b.status))}
        ${mapStatRow("Confidence (raw)", `<span class="confidence-dot" style="background:${confColor}"></span>${formatPct(b.confidence)} (${b.confidence_level})`)}
        ${mapStatRow("Confidence (calibrated)", formatPct(b.calibrated_confidence))}
        ${b.severity_score !== null
          ? mapGaugeRow("Severity", b.severity_score, 100, severityGaugeColor(b.severity_score))
          : mapStatRow("Severity", "—")}
        ${mapStatRow("Priority score", b.priority_score.toFixed(0))}
        ${mapStatRow("Area", `${b.area.toLocaleString()} px`)}
        ${mapStatRow("Region", `region ${b.region_id}`)}
        ${mapStatRow("Zone", b.zone_id !== null ? `zone ${b.zone_id}` : "—")}
      `;
      mapSelectionContent.appendChild(header);

      if (b.review_required || b.priority_reasons.includes("dense_affected_zone")) {
        const reasons = document.createElement("div");
        reasons.className = "map-selection__reasons";
        reasons.innerHTML =
          (b.review_required
            ? `<span class="badge" style="background:rgba(245,158,11,0.18); color:var(--warn)">⚑ Needs review</span>` +
              b.review_reasons.map((r) => `<span class="badge badge--muted-label">${formatReviewReason(r)}</span>`).join("")
            : "") +
          // Sprint 15: surfaces Sprint 13's zone-density priority bonus,
          // previously computed server-side but never shown in the UI.
          (b.priority_reasons.includes("dense_affected_zone")
            ? `<span class="badge badge--muted-label" title="This building's zone is in the densest quartile of affected zones in this analysis - see README 'Zone-density priority bonus'">◆ Dense zone bonus</span>`
            : "");
        mapSelectionContent.appendChild(reasons);
      }
    } else if (type === "zone") {
      const z = item;
      const color = PRIORITY_COLORS[z.priority_level] || "#9ca3af";
      const header = document.createElement("div");
      header.innerHTML = `
        <div class="map-selection__title">
          <span class="region-row__id" style="background:${color}">${z.zone_id}</span>
          <strong>Zone ${z.zone_id}</strong>
          <span class="badge" data-priority="${z.priority_level}">${z.priority_level}</span>
        </div>
        ${mapStatRow("Buildings", z.building_count)}
        ${mapStatRow("Affected", z.affected_building_count)}
        ${mapStatRow("Severe", z.severe_building_count)}
        ${mapStatRow("Need review", z.review_required_count)}
        ${mapStatRow("Avg. confidence", formatPct(z.average_confidence))}
        ${z.average_severity !== null
          ? mapGaugeRow("Avg. severity", z.average_severity, 100, severityGaugeColor(z.average_severity))
          : mapStatRow("Avg. severity", "—")}
        ${mapStatRow("Dominant damage", formatClassName(z.dominant_damage_class))}
        ${mapStatRow("Density", `${z.density.toExponential(2)} bldg/px²${z.dense_affected_zone ? " (dense)" : ""}`)}
      `;
      mapSelectionContent.appendChild(header);

      if (z.dense_affected_zone) {
        const denseNote = document.createElement("div");
        denseNote.className = "map-selection__reasons";
        denseNote.innerHTML =
          `<span class="badge badge--muted-label" title="Density is relative to the other zones in THIS analysis only - image-space buildings/pixel², not a real-world density (see README 'Zone-density priority bonus')">` +
          `◆ Densest quartile - members get a +${state.lastResult.zone_assessment.density_bonus} priority bonus</span>`;
        mapSelectionContent.appendChild(denseNote);
      }

      const ba = state.lastResult && state.lastResult.building_assessment;
      const members = ba && ba.available ? ba.buildings.filter((b) => b.zone_id === z.zone_id) : [];
      const listWrap = document.createElement("div");
      listWrap.className = "region-list map-selection__buildings";
      members
        .slice()
        .sort((a, b) => b.priority_score - a.priority_score)
        .forEach((b) => {
          const row = buildItemRow(buildingItemView(b));
          row.addEventListener("click", () => handleItemClick(b, buildingItemView(b)));
          listWrap.appendChild(row);
        });
      mapSelectionContent.appendChild(listWrap);
    }
  }

  mapShowZones.addEventListener("change", renderMapMarkers);
  mapReviewOnlyFilter.addEventListener("change", () => {
    state.buildingFilters.reviewOnly = mapReviewOnlyFilter.checked;
    reviewOnlyFilter.checked = mapReviewOnlyFilter.checked;
    renderMapMarkers();
    if (state.lastResult) renderInspectPanel(state.lastResult);
  });
  mapPriorityFilter.addEventListener("change", () => {
    state.buildingFilters.priority = mapPriorityFilter.value;
    priorityFilter.value = mapPriorityFilter.value;
    renderMapMarkers();
    if (state.lastResult) renderInspectPanel(state.lastResult);
  });
  mapSeverityFilter.addEventListener("change", () => {
    state.buildingFilters.severity = mapSeverityFilter.value;
    severityFilter.value = mapSeverityFilter.value;
    renderMapMarkers();
    if (state.lastResult) renderInspectPanel(state.lastResult);
  });

  zoneDetailClose.addEventListener("click", () => {
    zoneDetailPanel.hidden = true;
    state.selectedZoneId = null;
    state.selectedEntity = null;
    document.querySelectorAll("[data-item-type][data-item-id].active").forEach((n) => n.classList.remove("active"));
  });

  inspectToggleButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.mode === state.inspectMode) return;
      state.inspectMode = btn.dataset.mode;
      inspectToggleButtons.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
      if (state.lastResult) renderInspectPanel(state.lastResult);
    });
  });

  // Sprint 8: Triage Overview tiles double as quick-jump shortcuts into
  // the Inspect panel below - a real "go investigate this" action, not
  // just a static count. Deliberately never fakes a combined filter this
  // UI can't actually express (e.g. "Critical OR High" - priorityFilter
  // is single-select) - those jump by SORT instead, so every building the
  // tile counted is still visible, just not filtered down to a value that
  // would misrepresent the tile's own label.
  function jumpToInspect(mode, { reviewOnly, sort, priority, damage, confidence } = {}) {
    state.inspectMode = mode;
    inspectToggleButtons.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
    if (reviewOnly !== undefined && reviewOnlyFilter.checked !== reviewOnly) {
      reviewOnlyFilter.checked = reviewOnly;
      reviewOnlyFilter.dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (sort && buildingSort.value !== sort) {
      buildingSort.value = sort;
      buildingSort.dispatchEvent(new Event("change", { bubbles: true }));
    }
    // Sprint 11: unlike the Sprint 8 KPI tiles above (which deliberately
    // avoid setting an exact priority/damage value - "Critical / High"
    // can't be expressed as one dropdown option), the Distribution bars
    // below represent exactly one priority_level/damage_class/
    // confidence_level each, so filtering to that exact value is accurate,
    // not an approximation.
    if (priority && priorityFilter.value !== priority) {
      priorityFilter.value = priority;
      priorityFilter.dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (damage && severityFilter.value !== damage) {
      severityFilter.value = damage;
      severityFilter.dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (confidence && confidenceFilter.value !== confidence) {
      confidenceFilter.value = confidence;
      confidenceFilter.dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (state.lastResult) renderInspectPanel(state.lastResult);
    // "instant" (see the section-nav comment above, Sprint 9): a smooth
    // scroll across a page this tall was observed to sometimes stop
    // short of its target.
    if (inspectSectionAnchor) inspectSectionAnchor.scrollIntoView({ behavior: "instant", block: "start" });
  }

  dashCriticalHighTile.addEventListener("click", () => jumpToInspect("buildings", { sort: "priority" }));
  dashReviewCountTile.addEventListener("click", () => jumpToInspect("buildings", { reviewOnly: true, sort: "priority" }));
  dashSevereCountTile.addEventListener("click", () => jumpToInspect("buildings", { sort: "severity" }));
  dashZoneCountTile.addEventListener("click", () => jumpToInspect("zones"));

  reviewOnlyFilter.addEventListener("change", () => {
    state.buildingFilters.reviewOnly = reviewOnlyFilter.checked;
    mapReviewOnlyFilter.checked = reviewOnlyFilter.checked;
    if (state.lastResult) renderInspectPanel(state.lastResult);
    if (!operationalMapSection.hidden) renderMapMarkers();
  });
  confidenceFilter.addEventListener("change", () => {
    state.buildingFilters.confidence = confidenceFilter.value;
    if (state.lastResult) renderInspectPanel(state.lastResult);
  });
  priorityFilter.addEventListener("change", () => {
    state.buildingFilters.priority = priorityFilter.value;
    mapPriorityFilter.value = priorityFilter.value;
    if (state.lastResult) renderInspectPanel(state.lastResult);
    if (!operationalMapSection.hidden) renderMapMarkers();
  });
  severityFilter.addEventListener("change", () => {
    state.buildingFilters.severity = severityFilter.value;
    mapSeverityFilter.value = severityFilter.value;
    if (state.lastResult) renderInspectPanel(state.lastResult);
    if (!operationalMapSection.hidden) renderMapMarkers();
  });
  buildingSort.addEventListener("change", () => {
    state.buildingFilters.sort = buildingSort.value;
    if (state.lastResult) renderInspectPanel(state.lastResult);
  });

  // ---------- Severity assessment ----------
  function renderSeverity(data) {
    const sev = data.severity;
    const ca = data.change_analysis;

    if (!sev || !sev.available) {
      severityUnavailable.hidden = false;
      severityAvailableContent.hidden = true;
      severityUnavailableText.textContent =
        (sev && sev.message) || "Severity assessment is not available for this image pair.";
      return;
    }

    severityUnavailable.hidden = true;
    severityAvailableContent.hidden = false;

    // Severity map reuses the existing damage_overlay visualization -
    // same underlying prediction, no new image to generate or duplicate.
    severityMapImage.src = `data:image/png;base64,${data.visualizations.damage_overlay}`;

    el("severityScoreValue").textContent = sev.severity_score.toFixed(1);
    const levelBadge = el("severityLevelBadge");
    levelBadge.textContent = sev.severity_label;
    levelBadge.dataset.level = sev.severity_label;

    el("severityBuildingsDetected").textContent = sev.buildings_detected.toLocaleString();

    // Reuse the change_analysis stats instead of recalculating -
    // these are the same building-area percentages already computed there.
    if (ca && ca.available) {
      el("severityDetectedArea").textContent = formatPct(ca.detected_building_area_fraction);
      el("severityAffectedArea").textContent = formatPct(ca.affected_building_fraction);
      el("severityMajorDestroyed").textContent = formatPct(ca.major_destroyed_fraction);
    } else {
      el("severityDetectedArea").textContent = "—";
      el("severityAffectedArea").textContent = "—";
      el("severityMajorDestroyed").textContent = "—";
    }

    // Per-class area bars reuse the existing damage.per_class stats (same
    // data already shown in the "Damage Class Breakdown" card above).
    const barsEl = el("severityClassBars");
    barsEl.innerHTML = "";
    data.damage.per_class
      .filter((c) => c.class_name !== "background")
      .forEach((c) => {
        const pct = (c.pixel_fraction * 100).toFixed(2);
        const wrap = document.createElement("div");
        wrap.innerHTML = `
          <div class="bar-item__label">
            <span>${formatClassName(c.class_name)}</span>
            <span>${pct}%</span>
          </div>
          <div class="bar-item__track">
            <div class="bar-item__fill" style="width:${pct}%; background:${DAMAGE_COLORS[c.class_name] || "#888"}"></div>
          </div>`;
        barsEl.appendChild(wrap);
      });
  }

  function formatClassName(name) {
    return name.replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  }

  const VIEW_ALT_TEXT = {
    original: "Post-disaster satellite image, unmodified",
    building_overlay: "Pre-disaster image with detected building footprints highlighted in blue",
    damage_overlay: "Post-disaster image with per-pixel damage severity colored: green=no damage, yellow=minor, orange=major, red=destroyed",
    combined_overlay: "Post-disaster image with building footprints and damage severity overlaid together",
  };

  function setViewerImage(view) {
    if (!state.lastResult) return;
    const map = {
      original: state.lastResult.visualizations.original_post,
      building_overlay: state.lastResult.visualizations.building_overlay,
      damage_overlay: state.lastResult.visualizations.damage_overlay,
      combined_overlay: state.lastResult.visualizations.combined_overlay,
    };
    viewerImage.src = `data:image/png;base64,${map[view]}`;
    viewerImage.alt = VIEW_ALT_TEXT[view] || "Model output visualization";
    state.activeView = view;
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.setAttribute("aria-selected", "false"));
      tab.setAttribute("aria-selected", "true");
      setViewerImage(tab.dataset.view);
    });
  });

  // ---------- Analyze another ----------
  newAnalysisBtn.addEventListener("click", () => {
    clearFile("pre");
    clearFile("post");
    showView("dashboard");
  });

  // ---------- Generate Assessment Report ----------
  let reportInFlight = false;
  let reportSuccessTimeout = null;

  function showReportError(message) {
    reportErrorBannerText.textContent = message;
    reportErrorBanner.hidden = false;
  }
  function hideReportError() {
    reportErrorBanner.hidden = true;
  }
  reportDismissError.addEventListener("click", hideReportError);

  async function generateReport() {
    if (reportInFlight || !state.lastResult) return;
    reportInFlight = true;
    clearTimeout(reportSuccessTimeout);
    generateReportBtn.classList.remove("btn--success");
    hideReportError();
    generateReportBtn.disabled = true;
    generateReportBtn.textContent = "Generating Report…";

    try {
      const storedReport = state.analysisId &&
        `${APP_CONFIG.ANALYSES_ENDPOINT}/${encodeURIComponent(state.analysisId)}/report`;
      const res = await fetch(apiUrl(storedReport || APP_CONFIG.REPORT_ENDPOINT), storedReport
        ? { headers: authHeaders() }
        : {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify(state.lastResult),
        });

      if (res.status === 401) {
        generateReportBtn.textContent = "Generate Assessment Report";
        showApiKeyModal(generateReport);
        return;
      }

      if (!res.ok) {
        const errBody = await safeJson(res);
        const detail = errBody && errBody.detail ? formatDetail(errBody.detail) : `Request failed (HTTP ${res.status})`;
        throw new Error(detail);
      }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "disasterlens-assessment-report.pdf";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);

      // Success state (Sprint 10): the download itself is silent browser
      // chrome the user might not notice - confirm explicitly, briefly,
      // then return to the normal resting state.
      generateReportBtn.classList.add("btn--success");
      generateReportBtn.textContent = "Downloaded ✓";
      reportSuccessTimeout = setTimeout(() => {
        generateReportBtn.classList.remove("btn--success");
        generateReportBtn.textContent = "Generate Assessment Report";
      }, 2500);
    } catch (err) {
      showReportError(
        friendlyErrorMessage(err, "Could not reach the backend. Make sure the server is running, then try again.")
      );
      generateReportBtn.textContent = "Generate Assessment Report";
    } finally {
      reportInFlight = false;
      generateReportBtn.disabled = false;
    }
  }
  generateReportBtn.addEventListener("click", generateReport);

  // ---------- Section nav (Sprint 9) ----------
  // Explicit scrollIntoView rather than relying on native <a href="#id">
  // fragment-jump: with a sticky topbar stacked above a second sticky nav
  // bar, native anchor scrolling was observed to under-scroll (stopping
  // well short of the target) in testing. "instant" rather than "smooth":
  // on this page's longer section-to-section distances, a smooth scroll
  // was observed to sometimes get interrupted partway and never reach
  // the target - instant is guaranteed-correct, and a long animated
  // scroll across most of the page isn't the kind of restrained
  // micro-interaction worth the risk anyway.
  sectionNavLinks.forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      const target = el(link.dataset.target);
      if (!target) return;
      target.scrollIntoView({ behavior: "instant", block: "start" });
      history.replaceState(null, "", `#${link.dataset.target}`);
      // Set directly rather than waiting on the scroll listener below - a
      // scroll event was observed to not always follow a script-triggered
      // instant scrollIntoView promptly enough to rely on for this.
      setActiveSectionLink(link.dataset.target);
    });
  });

  // The six .ops-section wrappers are static in the DOM (only their inner
  // content toggles hidden/visible per response), so one observer set up
  // once at init is enough - no need to re-create it per render.
  function setActiveSectionLink(id) {
    sectionNavLinks.forEach((link) => link.classList.toggle("active", link.dataset.target === id));
  }
  if ("IntersectionObserver" in window) {
    const sectionObserver = new IntersectionObserver(
      (entries) => {
        // Scrollspy's usual edge case: the last section can be shorter
        // than the "-70% bottom" detection band ever reaches once the
        // page is scrolled all the way down (nothing to intersect with,
        // no matter how tall the section actually is on screen) - handle
        // that explicitly rather than tuning rootMargin percentages to
        // chase every possible section-height combination.
        const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
        if (atBottom) {
          const opsSections = document.querySelectorAll(".ops-section");
          setActiveSectionLink(opsSections[opsSections.length - 1].id);
          return;
        }
        const visible = entries.filter((e) => e.isIntersecting);
        if (visible.length === 0) return;
        const topmost = visible.reduce((a, b) => (a.boundingClientRect.top < b.boundingClientRect.top ? a : b));
        setActiveSectionLink(topmost.target.id);
      },
      { rootMargin: "-120px 0px -70% 0px", threshold: 0 }
    );
    document.querySelectorAll(".ops-section").forEach((section) => sectionObserver.observe(section));
    window.addEventListener("scroll", () => {
      if (!sectionNav.hidden && window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) {
        const opsSections = document.querySelectorAll(".ops-section");
        setActiveSectionLink(opsSections[opsSections.length - 1].id);
      }
    }, { passive: true });
  }

  // ---------- Init ----------
  setupDropzone("pre");
  setupDropzone("post");
  showView("dashboard");
  checkBackend();
  startHealthPolling();
  loadHistory();
  fetchCalibrationReport();
})();
