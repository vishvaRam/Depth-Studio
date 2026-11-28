// Depth Studio frontend: upload, history, compare slider, server-rendered previews.

import { api, maskPreviewUrl, resultUrl } from "./api.js";
import { modelPanel } from "./models.js";
import {
  $,
  $$,
  debounce,
  escapeHtml,
  formatDuration,
  paintSlider,
  timeAgo,
  toast,
} from "./ui.js";

const DEFAULT_FOCUS = 0.8;
const DEFAULT_FEATHER = 0;
const DEFAULT_BLUR = 55;
const DRAG_CLASSES = ["border-sky-400/80", "bg-sky-400/[0.07]"];
// The viewer shows a server-rendered preview at this long side, so the image on
// screen comes from the same code path as the full-resolution download.
const PREVIEW_MAX_SIDE = 1440;
const RENDER_DEBOUNCE = 140;

const state = {
  job: null,
  jobs: [],
  view: "result",
  blur: DEFAULT_BLUR,
  focus: DEFAULT_FOCUS,
  feather: DEFAULT_FEATHER,
  split: 50,
  uploading: false,
};

const els = {};
let estimateTimer = null;
let uploadPhase = "idle";
let renderSeq = 0;

function cacheEls() {
  Object.assign(els, {
    sidebar: $("#sidebar"),
    scrim: $("#sidebar-scrim"),
    historyList: $("#history-list"),
    historyCount: $("#history-count"),
    empty: $("#empty-state"),
    dropzone: $("#dropzone"),
    dropzoneLock: $("#dropzone-lock"),
    dropzoneLockText: $("#dropzone-lock-text"),
    uploadState: $("#upload-state"),
    uploadStatus: $("#upload-status"),
    uploadBar: $("#upload-bar"),
    uploadHint: $("#upload-hint"),
    viewer: $("#viewer"),
    jobName: $("#job-name"),
    jobMeta: $("#job-meta"),
    stage: $("#stage"),
    compare: $("#compare"),
    before: $("#compare-before"),
    result: $("#compare-result"),
    renderIndicator: $("#render-indicator"),
    handle: $("#compare-handle"),
    afterBadge: $("#after-badge"),
    blurSlider: $("#blur-slider"),
    focusSlider: $("#focus-slider"),
    featherSlider: $("#feather-slider"),
    blurValue: $("#blur-value"),
    focusValue: $("#focus-value"),
    featherValue: $("#feather-value"),
    download: $("#download-button"),
    fileInput: $("#file-input"),
    deviceName: $("#device-name"),
    modelDot: $("#model-dot"),
    modelChipLabel: $("#model-chip-label"),
  });
}

/* ------------------------------------------------------------------ models */

function shortDeviceName(name) {
  return String(name || "CPU")
    .replace(/^NVIDIA\s+/i, "")
    .replace(/\s+Blackwell.*$/i, "")
    .trim();
}

function renderModelChip(snapshot) {
  if (!snapshot) return;
  const active = snapshot.models.find((model) => model.id === snapshot.active_model);
  const loading = snapshot.models.find((model) => model.status === "loading");
  const downloading = snapshot.models.find((model) => model.status === "downloading");

  let dot = "bg-slate-500";
  let label = "Select model";

  if (loading) {
    dot = "bg-amber-300 animate-pulse";
    label = `Loading ${loading.label} · ${Math.round(loading.progress * 100)}%`;
  } else if (downloading) {
    dot = "bg-amber-300 animate-pulse";
    label = `Downloading ${downloading.label} · ${Math.round(downloading.progress * 100)}%`;
  } else if (active?.status === "ready") {
    dot = "bg-emerald-400";
    label = `Model ${active.label}`;
  } else if (active) {
    dot = "bg-sky-400";
    label = `Model ${active.label} · ${active.status.replace("_", " ")}`;
  }

  els.modelDot.className = `h-[7px] w-[7px] rounded-full shadow-[0_0_0_3px_rgba(255,255,255,0.06)] ${dot}`;
  els.modelChipLabel.textContent = label;

  const device = snapshot.device;
  const memory = device.total_memory_gb ? ` · ${device.total_memory_gb} GB` : "";
  els.deviceName.textContent = `${shortDeviceName(device.name)} · ${device.precision}${memory}`;
}

function updateDropzoneLock(snapshot) {
  const ready = modelPanel.isReady();
  const busy = snapshot?.models.find(
    (model) => model.status === "loading" || model.status === "downloading",
  );
  const anyDownloaded = snapshot?.models.some((model) => model.downloaded);

  if (ready) {
    els.dropzoneLock.style.display = "none";
    return;
  }

  els.dropzoneLock.style.display = "flex";
  if (busy) {
    const percent = Math.round(busy.progress * 100);
    els.dropzoneLockText.textContent =
      busy.status === "loading"
        ? `Loading model ${busy.label}… ${percent}%`
        : `Downloading model ${busy.label}… ${percent}%`;
  } else if (anyDownloaded) {
    els.dropzoneLockText.textContent = "Select a depth model to start editing.";
  } else {
    els.dropzoneLockText.textContent =
      "A depth model needs to be downloaded before you can edit.";
  }
}

function onModels(snapshot) {
  renderModelChip(snapshot);
  updateDropzoneLock(snapshot);
}

/* ------------------------------------------------------------------ upload */

function setUploadProgress(fraction, status, hint) {
  els.uploadBar.style.width = `${Math.max(0, Math.min(100, fraction * 100))}%`;
  if (status) els.uploadStatus.textContent = status;
  if (hint !== undefined) els.uploadHint.textContent = hint;
}

function showUploadOverlay() {
  els.empty.classList.remove("hidden");
  els.viewer.classList.add("hidden");
  els.uploadState.classList.remove("hidden");
  setUploadProgress(0, "Uploading image…", "Sending the file to the local server");
}

function hideUploadOverlay() {
  els.uploadState.classList.add("hidden");
  stopEstimateTimer();
  uploadPhase = "idle";
}

function startEstimateTimer() {
  stopEstimateTimer();
  const started = performance.now();
  estimateTimer = setInterval(() => {
    if (uploadPhase !== "estimate") return;
    const seconds = (performance.now() - started) / 1000;
    els.uploadHint.textContent = `${seconds.toFixed(1)} s elapsed · keeping everything on this machine`;
  }, 200);
}

function stopEstimateTimer() {
  if (estimateTimer) clearInterval(estimateTimer);
  estimateTimer = null;
}

function modelUnavailableMessage() {
  if (modelPanel.isBusy()) {
    toast("The depth model is still loading. Try again in a moment.", "info");
    return;
  }
  toast("Download and activate a depth model first.", "error");
  modelPanel.show();
}

function pickFile() {
  if (!modelPanel.isReady()) {
    modelUnavailableMessage();
    return;
  }
  els.fileInput.click();
}

async function handleFile(file) {
  if (!file) return;
  const looksLikeImage =
    file.type.startsWith("image/") || /\.(jpe?g|png|webp|avif|heic|heif|tiff?|bmp)$/i.test(file.name);
  if (!looksLikeImage) {
    toast("That does not look like an image file.", "error");
    return;
  }
  if (!modelPanel.isReady()) {
    modelUnavailableMessage();
    return;
  }
  if (state.uploading) return;

  state.uploading = true;
  uploadPhase = "upload";
  const modelLabel = modelPanel.activeLabel() || "model";
  showUploadOverlay();

  try {
    const job = await api.upload(file, (fraction) => {
      if (fraction >= 0.999) {
        if (uploadPhase !== "estimate") {
          uploadPhase = "estimate";
          setUploadProgress(0.92, "Estimating depth…", `Model ${modelLabel} is reading the scene`);
          startEstimateTimer();
        }
        return;
      }
      setUploadProgress(fraction * 0.88, `Uploading… ${Math.round(fraction * 100)}%`, "");
    });

    uploadPhase = "idle";
    stopEstimateTimer();
    await openJob(job);
    toast(
      `Bokeh ready in ${formatDuration(job.inference_ms)} · model ${job.model_label}`,
      "success",
    );
  } catch (error) {
    toast(error.message || "Could not process this image.", "error");
    if (state.job) showViewer();
    else showEmpty();
  } finally {
    state.uploading = false;
    hideUploadOverlay();
  }
}

/* ------------------------------------------------------------------ viewer */

function showEmpty() {
  els.empty.classList.remove("hidden");
  els.viewer.classList.add("hidden");
}

function showViewer() {
  els.empty.classList.add("hidden");
  els.viewer.classList.remove("hidden");
}

function setSliderValue(input, value, label, suffix = "") {
  input.value = String(value);
  paintSlider(input);
  label.textContent = `${value}${suffix}`;
}

function syncControls() {
  setSliderValue(els.blurSlider, Math.round(state.blur), els.blurValue, "%");
  setSliderValue(els.focusSlider, Math.round(state.focus * 100), els.focusValue, "%");
  setSliderValue(els.featherSlider, Math.round(state.feather * 100), els.featherValue, "%");
}

function layoutCompare() {
  if (!state.job) return;
  const maxWidth = els.stage.clientWidth;
  const maxHeight = els.stage.clientHeight;
  if (!maxWidth || !maxHeight) return;

  const ratio = state.job.width / state.job.height;
  let width = maxWidth;
  let height = width / ratio;
  if (height > maxHeight) {
    height = maxHeight;
    width = height * ratio;
  }

  els.compare.style.width = `${Math.max(1, Math.round(width))}px`;
  els.compare.style.height = `${Math.max(1, Math.round(height))}px`;
}

function afterUrl() {
  const job = state.job;
  if (!job) return null;
  if (state.view === "depth") return job.urls.depth;
  if (state.view === "mask") {
    return maskPreviewUrl(job.id, state.focus, state.feather);
  }
  return resultUrl(job.id, {
    blur: state.blur,
    focus: state.focus,
    feather: state.feather,
    max: PREVIEW_MAX_SIDE,
    preview: true,
  });
}

function setRendering(active) {
  els.renderIndicator.classList.toggle("hidden", !active);
  els.renderIndicator.classList.toggle("flex", active);
}

function renderAfter() {
  const url = afterUrl();
  if (!url) return;
  // Re-assigning the same src would reload an image that is already correct.
  if (url === els.result.getAttribute("src") && els.result.naturalWidth > 0) return;

  const token = ++renderSeq;
  setRendering(true);
  els.result.onload = () => {
    if (token === renderSeq) setRendering(false);
  };
  els.result.onerror = () => {
    if (token !== renderSeq) return;
    setRendering(false);
    toast("Could not render this preview.", "error");
  };
  els.result.src = url;
}

const scheduleRender = debounce(renderAfter, RENDER_DEBOUNCE);

function setSplit(percent) {
  const clamped = Math.max(0, Math.min(100, percent));
  state.split = clamped;
  // The clip itself lives in CSS (`clip-path: inset(0 0 0 var(--split))`), so the
  // before/after panes always share one geometry and cannot drift apart.
  els.compare.style.setProperty("--split", `${clamped}%`);
  els.handle.style.left = `${clamped}%`;
  els.handle.setAttribute("aria-valuenow", String(Math.round(clamped)));
}

function setView(view) {
  state.view = view;
  $$("[data-view]").forEach((button) =>
    button.setAttribute("aria-selected", String(button.dataset.view === view)),
  );
  const labels = {
    result: ["After", "Bokeh result"],
    depth: ["Depth", "Estimated depth map"],
    mask: ["Mask", "Subject mask"],
  };
  const [badge, alt] = labels[view] || labels.result;
  els.afterBadge.textContent = badge;
  els.result.alt = alt;
  renderAfter();
}

function updateDownload() {
  const job = state.job;
  if (!job) return;
  els.download.href = resultUrl(job.id, {
    blur: state.blur,
    focus: state.focus,
    feather: state.feather,
    fmt: "jpeg",
  });
}

async function openJob(job) {
  if (!job) return;
  state.job = job;
  // The sliders always start from the app defaults (mirrored in app/config.py).
  state.blur = DEFAULT_BLUR;
  state.focus = DEFAULT_FOCUS;
  state.feather = DEFAULT_FEATHER;
  state.split = 50;

  els.jobName.textContent = job.name;
  els.jobMeta.textContent = `${job.width} × ${job.height} · model ${job.model_label} · ${formatDuration(
    job.inference_ms,
  )}`;

  els.before.src = job.urls.original;
  els.result.removeAttribute("src");

  syncControls();
  setSplit(50);
  setView("result");
  updateDownload();
  showViewer();

  const exists = state.jobs.some((entry) => entry.id === job.id);
  if (!exists) state.jobs.unshift(job);
  renderHistory();
  requestAnimationFrame(layoutCompare);
}

/* ------------------------------------------------------------------ history */

function renderHistory() {
  els.historyCount.textContent = String(state.jobs.length);

  if (!state.jobs.length) {
    els.historyList.innerHTML = `
      <div class="mt-4 rounded-2xl border border-dashed border-white/10 px-4 py-8 text-center">
        <p class="text-xs font-medium text-slate-400">No images yet</p>
        <p class="mt-1 text-[11px] leading-relaxed text-slate-600">Uploaded photos will show up here with a thumbnail.</p>
      </div>`;
    return;
  }

  els.historyList.innerHTML = state.jobs
    .map((job) => {
      const active = state.job?.id === job.id;
      const itemState = active
        ? "border-sky-400/30 bg-sky-400/[0.08]"
        : "border-transparent hover:border-white/[0.06] hover:bg-white/[0.04]";
      return `
        <div class="group flex w-full cursor-pointer items-center gap-2.5 rounded-[13px] border p-1.5 text-left transition ${itemState}" data-job-id="${job.id}" role="button" tabindex="0"
          aria-label="Open ${escapeHtml(job.name)}">
          <img class="h-14 w-14 flex-none rounded-[10px] border border-white/[0.06] bg-ink-850 object-cover" src="${job.urls.thumbnail}" alt="" loading="lazy" />
          <div class="min-w-0 flex-1">
            <p class="truncate text-[12px] font-medium ${active ? "text-white" : "text-slate-300"}">${escapeHtml(job.name)}</p>
            <p class="mt-0.5 text-[10px] text-slate-500">${timeAgo(job.created_at)} · model ${job.model_label}</p>
          </div>
          <button type="button" class="grid h-7 w-7 flex-none place-items-center rounded-lg text-slate-500 transition hover:text-red-400 ${active ? "opacity-100" : "opacity-0 group-hover:opacity-100"}" data-delete="${job.id}" title="Delete" aria-label="Delete ${escapeHtml(job.name)}">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 7h16M9 7V5h6v2M6 7l1 13h10l1-13"/></svg>
          </button>
        </div>`;
    })
    .join("");
}

async function loadHistory() {
  try {
    state.jobs = await api.jobs();
  } catch (error) {
    state.jobs = [];
    toast(`Could not load history: ${error.message}`, "error");
  }
  renderHistory();
}

async function deleteJob(jobId) {
  if (!window.confirm("Delete this image and its depth data?")) return;
  try {
    await api.deleteJob(jobId);
    state.jobs = state.jobs.filter((job) => job.id !== jobId);
    if (state.job?.id === jobId) {
      state.job = null;
      showEmpty();
    }
    renderHistory();
    toast("Removed from history");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function clearHistory() {
  if (!state.jobs.length) return;
  if (!window.confirm("Clear the whole history? Stored images and depth maps are deleted.")) return;
  try {
    await api.clearJobs();
    state.jobs = [];
    state.job = null;
    renderHistory();
    showEmpty();
    toast("History cleared");
  } catch (error) {
    toast(error.message, "error");
  }
}

/* ------------------------------------------------------------------ sidebar */

function openSidebar() {
  els.sidebar.style.transform = "translateX(0)";
  els.scrim.classList.remove("hidden");
}

function closeSidebar() {
  els.sidebar.style.transform = "";
  els.scrim.classList.add("hidden");
}

/* ------------------------------------------------------------------ events */

function wireCompare() {
  let dragging = false;

  const moveTo = (clientX) => {
    const rect = els.compare.getBoundingClientRect();
    if (!rect.width) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  };

  els.compare.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    dragging = true;
    els.compare.setPointerCapture(event.pointerId);
    moveTo(event.clientX);
    event.preventDefault();
  });
  els.compare.addEventListener("pointermove", (event) => {
    if (dragging) moveTo(event.clientX);
  });
  const stop = () => {
    dragging = false;
  };
  els.compare.addEventListener("pointerup", stop);
  els.compare.addEventListener("pointercancel", stop);

  els.handle.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") {
      setSplit(state.split - 2);
      event.preventDefault();
    } else if (event.key === "ArrowRight") {
      setSplit(state.split + 2);
      event.preventDefault();
    }
  });
}

function wireEvents() {
  wireCompare();

  els.dropzone.addEventListener("click", pickFile);
  els.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      pickFile();
    }
  });

  for (const type of ["dragenter", "dragover"]) {
    els.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      els.dropzone.classList.add(...DRAG_CLASSES);
    });
  }
  for (const type of ["dragleave", "drop"]) {
    els.dropzone.addEventListener(type, () => els.dropzone.classList.remove(...DRAG_CLASSES));
  }
  els.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });
  els.viewer.addEventListener("dragover", (event) => event.preventDefault());
  els.viewer.addEventListener("drop", (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files?.[0];
    els.fileInput.value = "";
    if (file) handleFile(file);
  });

  $("#new-image").addEventListener("click", pickFile);
  $("#history-toggle").addEventListener("click", openSidebar);
  $("#close-sidebar").addEventListener("click", closeSidebar);
  els.scrim.addEventListener("click", closeSidebar);
  $("#clear-history").addEventListener("click", clearHistory);

  els.historyList.addEventListener("click", (event) => {
    const remove = event.target.closest("[data-delete]");
    if (remove) {
      event.stopPropagation();
      deleteJob(remove.dataset.delete);
      return;
    }
    const item = event.target.closest("[data-job-id]");
    if (!item) return;
    const job = state.jobs.find((entry) => entry.id === item.dataset.jobId);
    if (job) {
      openJob(job);
      closeSidebar();
    }
  });
  els.historyList.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target.closest("[data-delete]")) return;
    const item = event.target.closest("[data-job-id]");
    if (!item) return;
    event.preventDefault();
    const job = state.jobs.find((entry) => entry.id === item.dataset.jobId);
    if (job) openJob(job);
  });

  els.blurSlider.addEventListener("input", () => {
    state.blur = Number(els.blurSlider.value);
    els.blurValue.textContent = `${state.blur}%`;
    paintSlider(els.blurSlider);
    updateDownload();
    scheduleRender();
  });

  els.focusSlider.addEventListener("input", () => {
    state.focus = Number(els.focusSlider.value) / 100;
    els.focusValue.textContent = `${els.focusSlider.value}%`;
    paintSlider(els.focusSlider);
    updateDownload();
    scheduleRender();
  });

  els.featherSlider.addEventListener("input", () => {
    state.feather = Number(els.featherSlider.value) / 100;
    els.featherValue.textContent = `${els.featherSlider.value}%`;
    paintSlider(els.featherSlider);
    updateDownload();
    scheduleRender();
  });

  $$("[data-view]").forEach((button) =>
    button.addEventListener("click", () => setView(button.dataset.view)),
  );

  $("#reset-button").addEventListener("click", () => {
    if (!state.job) return;
    state.blur = DEFAULT_BLUR;
    state.focus = DEFAULT_FOCUS;
    state.feather = DEFAULT_FEATHER;
    syncControls();
    setSplit(50);
    setView("result");
    updateDownload();
  });

  new ResizeObserver(() => layoutCompare()).observe(els.stage);
  window.addEventListener("resize", layoutCompare);
}

/* ------------------------------------------------------------------ boot */

async function main() {
  cacheEls();
  wireEvents();
  syncControls();

  try {
    await modelPanel.init(onModels);
  } catch (error) {
    toast(`Could not reach the server: ${error.message}`, "error");
  }

  await loadHistory();

  if (state.jobs.length) {
    await openJob(state.jobs[0]);
  } else {
    showEmpty();
  }

  if (!modelPanel.snapshot?.models.some((model) => model.downloaded)) {
    modelPanel.show();
  }
}

main();
