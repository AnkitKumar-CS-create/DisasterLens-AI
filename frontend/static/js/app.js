// DisasterVision AI — frontend application logic.
// Talks only to the real FastAPI backend (see config.js). No mock data.

(() => {
  "use strict";

  const DAMAGE_COLORS = {
    "no-damage": "#228b22",
    "minor-damage": "#f0d228",
    "major-damage": "#ff8c00",
    "destroyed": "#dc1414",
  };

  const state = {
    files: { pre: null, post: null },
    lastResult: null,
    activeView: "original",
  };

  // ---------- DOM refs ----------
  const el = (id) => document.getElementById(id);
  const dashboardView = el("dashboardView");
  const loadingView = el("loadingView");
  const resultsView = el("resultsView");

  const dropzones = { pre: el("dropzonePre"), post: el("dropzonePost") };
  const fileInputs = { pre: el("filePre"), post: el("filePost") };
  const previews = { pre: el("previewPre"), post: el("previewPost") };
  const clearButtons = { pre: el("clearPre"), post: el("clearPost") };

  const thresholdInput = el("thresholdInput");
  const thresholdValue = el("thresholdValue");
  const analyzeBtn = el("analyzeBtn");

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

  const severityUnavailable = el("severityUnavailable");
  const severityUnavailableText = el("severityUnavailableText");
  const severityAvailableContent = el("severityAvailableContent");
  const severityMapImage = el("severityMapImage");

  const generateReportBtn = el("generateReportBtn");
  const reportErrorBanner = el("reportErrorBanner");
  const reportErrorBannerText = el("reportErrorBannerText");
  const reportDismissError = el("reportDismissError");

  const apiStatusDot = document.querySelector("#apiStatus .status-dot");
  const apiStatusText = document.querySelector("#apiStatus .status-text");

  const apiUrl = (path) => `${APP_CONFIG.API_BASE_URL}${path}`;

  // ---------- Backend health check ----------
  async function checkBackend() {
    try {
      const res = await fetch(apiUrl(APP_CONFIG.HEALTH_ENDPOINT));
      const data = await res.json();
      if (res.ok && data.status === "ok") {
        apiStatusDot.dataset.state = "ok";
        apiStatusText.textContent = `Backend ready (${data.device})`;
      } else {
        apiStatusDot.dataset.state = "error";
        apiStatusText.textContent = "Backend not ready";
      }
    } catch (err) {
      apiStatusDot.dataset.state = "error";
      apiStatusText.textContent = "Backend unreachable";
    }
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
    analyzeBtn.disabled = !(state.files.pre && state.files.post);
  }

  // ---------- Threshold ----------
  thresholdInput.addEventListener("input", () => {
    thresholdValue.textContent = Number(thresholdInput.value).toFixed(2);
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

  // ---------- Analyze ----------
  analyzeBtn.addEventListener("click", runAnalysis);

  async function runAnalysis() {
    if (!state.files.pre || !state.files.post) return;
    hideError();
    showView("loading");
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append("pre_image", state.files.pre);
    formData.append("post_image", state.files.post);
    formData.append("building_threshold", thresholdInput.value);

    try {
      const res = await fetch(apiUrl(APP_CONFIG.PREDICT_ENDPOINT), {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errBody = await safeJson(res);
        const detail = errBody && errBody.detail ? formatDetail(errBody.detail) : `Request failed (HTTP ${res.status})`;
        throw new Error(detail);
      }

      const data = await res.json();
      state.lastResult = data;
      renderResults(data);
      showView("results");
    } catch (err) {
      showView("dashboard");
      showError(
        friendlyErrorMessage(err, "Could not reach the backend. Make sure the server is running, then try again.")
      );
    } finally {
      analyzeBtn.disabled = !(state.files.pre && state.files.post);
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

    renderChangeAnalysis(data);
    renderSeverity(data);
  }

  function formatPct(fraction) {
    return `${(fraction * 100).toFixed(1)}%`;
  }

  // ---------- Change analysis (Feature 1) ----------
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
  }

  // ---------- Severity assessment (Feature 2) ----------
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

    // Reuse Feature 1 (change_analysis) stats instead of recalculating -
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

  // ---------- Generate Assessment Report (Feature 3) ----------
  let reportInFlight = false;

  function showReportError(message) {
    reportErrorBannerText.textContent = message;
    reportErrorBanner.hidden = false;
  }
  function hideReportError() {
    reportErrorBanner.hidden = true;
  }
  reportDismissError.addEventListener("click", hideReportError);

  generateReportBtn.addEventListener("click", async () => {
    if (reportInFlight || !state.lastResult) return;
    reportInFlight = true;
    hideReportError();
    generateReportBtn.disabled = true;
    generateReportBtn.textContent = "Generating Report…";

    try {
      const res = await fetch(apiUrl(APP_CONFIG.REPORT_ENDPOINT), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.lastResult),
      });

      if (!res.ok) {
        const errBody = await safeJson(res);
        const detail = errBody && errBody.detail ? formatDetail(errBody.detail) : `Request failed (HTTP ${res.status})`;
        throw new Error(detail);
      }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "disastervision-assessment-report.pdf";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      showReportError(
        friendlyErrorMessage(err, "Could not reach the backend. Make sure the server is running, then try again.")
      );
    } finally {
      reportInFlight = false;
      generateReportBtn.disabled = false;
      generateReportBtn.textContent = "Generate Assessment Report";
    }
  });

  // ---------- Init ----------
  setupDropzone("pre");
  setupDropzone("post");
  showView("dashboard");
  checkBackend();
})();
