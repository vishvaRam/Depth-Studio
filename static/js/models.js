// Model catalog UI: download progress, activation, device badge.

import { api } from "./api.js";
import { $, $$, escapeHtml, formatBytes, toast } from "./ui.js";

const POLL_INTERVAL = 600;

let snapshot = null;
let onUpdate = () => {};
let pollTimer = null;
let wired = false;
let watchId = null;

const modal = () => $("#model-modal");
const grid = () => $("#model-grid");

function isBusy(model) {
  return model.status === "downloading" || model.status === "loading";
}

function statusLabel(model) {
  switch (model.status) {
    case "not_downloaded":
      return "Not downloaded";
    case "downloading":
      return `${Math.round(model.progress * 100)}% downloaded`;
    case "downloaded":
      return "Ready to load";
    case "loading":
      return `Loading ${Math.round(model.progress * 100)}%`;
    case "ready":
      return model.active ? "Active" : "Ready";
    case "error":
      return "Failed";
    default:
      return model.status;
  }
}

function dotClass(model) {
  if (model.status === "error") return "bg-red-400";
  if (model.active && model.status === "ready") return "bg-emerald-400";
  if (isBusy(model)) return "bg-amber-300 animate-pulse";
  if (model.downloaded) return "bg-sky-400";
  return "bg-slate-600";
}

function actionMarkup(model) {
  const base =
    "inline-flex w-full items-center justify-center gap-2 rounded-lg px-3 py-1.5 text-[11px] font-semibold transition sm:w-auto";

  if (isBusy(model)) {
    return `<button type="button" disabled class="${base} border border-white/10 bg-white/5 text-slate-400">
      <span class="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/20 border-t-sky-300"></span>${model.status === "loading" ? "Loading" : "Downloading"}
    </button>`;
  }
  if (model.status === "ready" && model.active) {
    return `<span class="${base} border border-emerald-400/25 bg-emerald-400/10 text-emerald-200">
      <span class="h-1.5 w-1.5 rounded-full bg-emerald-400"></span>Active
    </span>`;
  }
  if (model.status === "not_downloaded" || model.status === "error") {
    return `<button type="button" data-model-action="download" data-model-id="${model.id}"
      class="${base} border border-sky-400/30 bg-sky-400/10 text-sky-200 hover:bg-sky-400/20">
      ${model.status === "error" ? "Retry download" : `Download ${model.size_label}`}
    </button>`;
  }
  return `<button type="button" data-model-action="load" data-model-id="${model.id}"
    class="${base} border border-white/20 bg-white/[0.06] text-white hover:bg-white/[0.12]">
    Use model
  </button>`;
}

function cardMarkup(model) {
  const active = model.active && model.status === "ready";
  const progress = isBusy(model) ? Math.round(model.progress * 100) : null;
  const cardState = active
    ? "border-sky-400/50 bg-sky-400/[0.06] shadow-[0_0_0_1px_rgba(56,189,248,0.15),0_20px_60px_-40px_rgba(56,189,248,0.7)]"
    : model.status === "error"
      ? "border-red-400/30 bg-red-400/[0.05]"
      : "border-white/[0.08] bg-white/[0.02] hover:border-white/[0.14] hover:bg-white/[0.035]";
  const detail =
    model.status === "error"
      ? `<p class="mt-2 line-clamp-2 text-[11px] text-red-300/90">${escapeHtml(model.error || "Download failed.")}</p>`
      : isBusy(model) && model.message
        ? `<p class="mt-2 line-clamp-1 text-[11px] text-slate-500">${escapeHtml(model.message)}</p>`
        : "";

  return `
    <article class="relative rounded-2xl border p-4 transition ${cardState}">
      <div class="flex items-start justify-between gap-3">
        <div class="flex items-center gap-2.5">
          <span class="grid h-9 w-9 place-items-center rounded-xl border border-white/10 bg-white/[0.04] text-sm font-semibold text-white">${model.label}</span>
          <div>
            <p class="text-xs font-semibold text-slate-200">${model.repo.split("/").pop()}</p>
            <p class="text-[11px] text-slate-500">${model.parameters} parameters · ${model.size_label}</p>
          </div>
        </div>
        <span class="flex items-center gap-1.5 rounded-full border border-white/10 bg-black/20 px-2 py-1 text-[10px] font-medium text-slate-400">
          <span class="h-[7px] w-[7px] rounded-full shadow-[0_0_0_3px_rgba(255,255,255,0.06)] ${dotClass(model)}"></span>${statusLabel(model)}
        </span>
      </div>
      <p class="mt-2.5 text-[11px] leading-relaxed text-slate-500">${escapeHtml(model.description)}</p>
      ${detail}
      ${
        progress !== null
          ? `<div class="mt-2.5 h-1.5 overflow-hidden rounded-full bg-white/10"><div class="h-full rounded-full bg-gradient-to-r from-sky-400 to-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.6)] transition-[width] duration-300" style="width:${progress}%"></div></div>
             ${
               model.status === "downloading"
                 ? `<p class="mt-1.5 text-[10px] tabular-nums text-slate-500">${formatBytes(model.downloaded_bytes)} / ${formatBytes(model.total_bytes)}</p>`
                 : ""
             }`
          : ""
      }
      <div class="mt-3 flex items-center justify-between gap-2">
        <span class="text-[10px] text-slate-600">${model.downloaded ? "Stored in ./Models" : model.repo}</span>
        ${actionMarkup(model)}
      </div>
    </article>
  `;
}

function render() {
  if (!snapshot) return;
  grid().innerHTML = snapshot.models.map(cardMarkup).join("");

  const device = snapshot.device;
  const memory = device.total_memory_gb ? ` · ${device.total_memory_gb} GB VRAM` : "";
  $("#modal-device").textContent = `${device.name} · ${device.precision}${memory} · torch ${device.torch_version}`;
}

function anyBusy() {
  return Boolean(snapshot?.models.some(isBusy));
}

function watchSettled() {
  if (!watchId) return true;
  const model = snapshot?.models.find((entry) => entry.id === watchId);
  return Boolean(model && (model.status === "ready" || model.status === "error"));
}

function schedulePoll() {
  clearTimeout(pollTimer);
  if (anyBusy() || !watchSettled()) {
    pollTimer = setTimeout(() => refresh(), POLL_INTERVAL);
  }
}

async function refresh() {
  try {
    snapshot = await api.models();
    if (watchId && watchSettled()) watchId = null;
    render();
    onUpdate(snapshot);
    schedulePoll();
    return snapshot;
  } catch (error) {
    toast(`Cannot read model status: ${error.message}`, "error");
    clearTimeout(pollTimer);
    return null;
  }
}

async function handleAction(button) {
  const id = button.dataset.modelId;
  const action = button.dataset.modelAction;
  const model = snapshot?.models.find((entry) => entry.id === id);
  button.disabled = true;
  watchId = id;

  try {
    if (action === "download") {
      snapshot = await api.download(id, true);
      render();
      onUpdate(snapshot);
      schedulePoll();
      toast(`Downloading model ${model?.label ?? id.toUpperCase()} · ${model?.size_label ?? ""}`.trim());
    } else if (action === "load") {
      snapshot = await api.load(id);
      render();
      onUpdate(snapshot);
      schedulePoll();
      toast(`Switching to model ${model?.label ?? id.toUpperCase()}…`);
    }
  } catch (error) {
    watchId = null;
    toast(error.message, "error");
    schedulePoll();
  } finally {
    render();
  }
}

function wire() {
  if (wired) return;
  wired = true;

  $("#model-button")?.addEventListener("click", () => modelPanel.show());
  $("#open-models-small")?.addEventListener("click", () => modelPanel.show());
  $$("[data-open-models]").forEach((button) =>
    button.addEventListener("click", () => modelPanel.show()),
  );
  $$("[data-close-modal]").forEach((element) =>
    element.addEventListener("click", () => modelPanel.hide()),
  );
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") modelPanel.hide();
  });

  grid().addEventListener("click", (event) => {
    const button = event.target.closest("[data-model-action]");
    if (button) handleAction(button);
  });
}

export const modelPanel = {
  async init(handler) {
    onUpdate = typeof handler === "function" ? handler : () => {};
    wire();
    return refresh();
  },

  get snapshot() {
    return snapshot;
  },

  activeModel() {
    if (!snapshot?.active_model) return null;
    return snapshot.models.find((model) => model.id === snapshot.active_model) || null;
  },

  isReady() {
    const active = this.activeModel();
    return Boolean(active && active.status === "ready");
  },

  activeLabel() {
    return this.activeModel()?.label ?? null;
  },

  isBusy() {
    return anyBusy();
  },

  show() {
    modal().classList.remove("hidden");
    if (snapshot) render();
    refresh();
  },

  hide() {
    modal().classList.add("hidden");
  },

  refresh,
};
