// Small DOM and formatting helpers.

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => {
    switch (character) {
      case "&":
        return "&amp;";
      case "<":
        return "&lt;";
      case ">":
        return "&gt;";
      case '"':
        return "&quot;";
      default:
        return "&#39;";
    }
  });
}

export function debounce(fn, wait = 200) {
  let timer;
  const debounced = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
  debounced.cancel = () => clearTimeout(timer);
  return debounced;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(index >= 2 ? 1 : 0)} ${units[index]}`;
}

export function formatDuration(ms) {
  if (!Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function timeAgo(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const seconds = Math.round((Date.now() - date.getTime()) / 1000);
  if (seconds < 45) return "just now";
  if (seconds < 90) return "1 min ago";
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 7200) return "1 hr ago";
  if (seconds < 86400) return `${Math.round(seconds / 3600)} hr ago`;
  if (seconds < 172800) return "yesterday";
  if (seconds < 604800) return `${Math.round(seconds / 86400)} days ago`;
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function paintSlider(input) {
  const min = Number(input.min || 0);
  const max = Number(input.max || 100);
  const value = Number(input.value);
  const percent = max > min ? ((value - min) / (max - min)) * 100 : 0;
  input.style.background = `linear-gradient(90deg, #38bdf8 0%, #38bdf8 ${percent}%, rgba(255,255,255,0.1) ${percent}%, rgba(255,255,255,0.1) 100%)`;
}

const TOAST_ICONS = {
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  success: '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.4 2.4 4.6-5"/>',
  error: '<circle cx="12" cy="12" r="9"/><path d="M12 8v4.5M12 16h.01"/>',
};

export function toast(message, kind = "info", timeout = 4600) {
  const container = document.getElementById("toasts");
  if (!container) return;
  const node = document.createElement("div");
  const border =
    kind === "success"
      ? "border-emerald-400/30"
      : kind === "error"
        ? "border-red-400/30"
        : "border-white/10";
  node.className = `pointer-events-auto flex cursor-pointer items-start gap-2.5 rounded-[14px] border ${border} bg-ink-900/95 px-3.5 py-2.5 text-[12.5px] leading-snug text-slate-200 shadow-[0_20px_50px_-20px_rgba(0,0,0,0.9)] backdrop-blur-md animate-toast-in`;
  node.innerHTML = `
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
      class="${kind === "error" ? "text-red-300" : kind === "success" ? "text-emerald-300" : "text-sky-300"} mt-0.5 shrink-0">
      ${TOAST_ICONS[kind] || TOAST_ICONS.info}
    </svg>
    <span class="min-w-0 break-words"></span>
  `;
  node.querySelector("span").textContent = message;
  container.appendChild(node);

  const dismiss = () => {
    node.classList.remove("animate-toast-in");
    node.classList.add("animate-toast-out");
    node.addEventListener("animationend", () => node.remove(), { once: true });
  };
  const timer = setTimeout(dismiss, timeout);
  node.addEventListener("click", () => {
    clearTimeout(timer);
    dismiss();
  });
}
