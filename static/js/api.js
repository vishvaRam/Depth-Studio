// Thin API client for the Depth Studio backend.

async function request(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (body.detail?.message) message = body.detail.message;
      else if (body.detail) message = JSON.stringify(body.detail);
    } catch {
      /* keep the status line */
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return null;
  return response.json();
}

function upload(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.responseType = "json";

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
    };
    xhr.upload.onload = () => onProgress && onProgress(1);

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response);
        return;
      }
      const detail = xhr.response?.detail;
      const message =
        (typeof detail === "string" && detail) ||
        detail?.message ||
        `Upload failed (${xhr.status})`;
      const error = new Error(message);
      error.status = xhr.status;
      reject(error);
    };
    xhr.onerror = () => reject(new Error("Network error while uploading the image."));

    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export const api = {
  models: () => request("/api/models"),
  download: (id, autoLoad = true) =>
    request(`/api/models/${id}/download?auto_load=${autoLoad ? "true" : "false"}`, {
      method: "POST",
    }),
  load: (id) => request(`/api/models/${id}/load`, { method: "POST" }),
  jobs: () => request("/api/jobs"),
  job: (id) => request(`/api/jobs/${id}`),
  deleteJob: (id) => request(`/api/jobs/${id}`, { method: "DELETE" }),
  clearJobs: () => request("/api/jobs", { method: "DELETE" }),
  system: () => request("/api/system"),
  upload,
};

const q = (value) => Number(value).toFixed(3);

export function maskPreviewUrl(jobId, focus, feather) {
  return `/api/jobs/${jobId}/mask/preview?focus=${q(focus)}&feather=${q(feather)}`;
}

export function resultUrl(
  jobId,
  { blur, focus, feather, fmt = "jpeg", max = 0, preview = false },
) {
  const params = new URLSearchParams({
    blur: q(blur),
    focus: q(focus),
    feather: q(feather),
    fmt,
  });
  if (max) params.set("max", String(max));
  if (preview) params.set("download", "false");
  return `/api/jobs/${jobId}/result?${params.toString()}`;
}
