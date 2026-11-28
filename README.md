<div align="center">

# Depth Studio

**Local, GPU-accelerated portrait-mode bokeh studio powered by Apple Depth Pro 2**

[![Deploy on RunPod](https://img.shields.io/badge/Deploy_on-RunPod-673AB7?style=for-the-badge&logo=runpod&logoColor=white)](https://console.runpod.io/hub/template/p6w9wv8drp?ref=iabrlp7z)
[![Docker Hub](https://img.shields.io/badge/Docker-vishva123%2Fdepth--studio-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com/r/vishva123/depth-studio)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

[One-Click RunPod Deploy](https://console.runpod.io/hub/template/p6w9wv8drp?ref=iabrlp7z) • [Quick Start](#-quick-start) • [Checkpoints](#-available-models) • [HTTP API](#-http-api)

</div>

---

**Depth Studio** is a local, browser-based portrait-mode studio. Upload a photo, and **Apple Depth Pro 2** estimates metric depth on your machine; the web UI then renders depth-aware bokeh that keeps the near subject sharp while the background falls softly out of focus.

Everything that matters for editing — inference, masks, previews, and downloads — runs through the FastAPI server on your own machine or cloud Pod. Model weights are downloaded from Hugging Face on first use.

## ✨ Features

- **Local Metric Depth Estimation:** Supports Apple Depth Pro 2 **S**, **B**, **L**, and **H+** checkpoints.
- **Interactive Split Comparison:** Real-time before/after comparison with a draggable split slider.
- **Multi-View Live Previews:** Toggle instantly between **Result**, **Depth Heatmap**, and **Subject Mask**.
- **Real-Time Bokeh Controls:** Fine-tune **Background blur**, **Subject coverage**, and **Edge softness** without re-running neural inference.
- **Job History:** Browse uploaded jobs with thumbnails and per-job deletion.
- **Full-Resolution Exports:** Save full-resolution **JPEG** images from the UI or **PNG** renders through the REST API.
- **Device-Aware Execution:** Automatically uses CUDA when available, with a seamless CPU fallback.
- **Complete Privacy:** Zero third-party image uploads; photos never leave your server.

---

## ☁️ One-Click Cloud Deployment (RunPod)

Launch **Depth Studio** immediately on an NVIDIA GPU Pod using the official RunPod Hub template:

> **Template ID:** `p6w9wv8drp`  
> **Launch URL:** [https://console.runpod.io/hub/template/p6w9wv8drp?ref=iabrlp7z](https://console.runpod.io/hub/template/p6w9wv8drp?ref=iabrlp7z)

1. Click **Deploy on RunPod** above and choose an NVIDIA GPU Pod (8 GB+ VRAM recommended for `L` and `H+` checkpoints).
2. Wait for the container (`vishva123/depth-studio`) to start the server on port **`9632`**.
3. Open **Connect** in your RunPod dashboard to launch the web UI on port **`9632`** (or append `/docs` for Swagger API docs).

---

## 🚀 Quick Start

### Prerequisites
- [uv](https://docs.astral.sh/uv/) installed
- **Python 3.12** (`uv` can provision it automatically from `.python-version`)
- Internet access on first run to install dependencies and download model weights
- CUDA-capable GPU recommended for larger checkpoints (`L`, `H+`), though CPU inference is supported

### Run Locally

```bash
uv sync
cp .env.example .env   # optional: customize host, port, model, or paths
uv run run.py

```

Open **[http://localhost:9632](http://localhost:9632)** in your browser (interactive API documentation is available at **[http://localhost:9632/docs](http://localhost:9632/docs)**).

> **First Launch:** Open the model picker from the header chip or modal, download a checkpoint (`S` is selected by default), wait for the header chip to turn green (**Active**), and drop in an image. The shared focal-length estimator downloads automatically alongside your first checkpoint.

### Run with Docker

```bash
docker run --gpus all -p 9632:9632 vishva123/depth-studio:latest

```

---

## 🎨 Using the Studio

1. **Choose a Checkpoint:** Pick a model from the header chip or modal. Larger checkpoints resolve finer hair and edge details at the cost of VRAM and latency.
2. **Upload an Image:** Click the dropzone or drag and drop a photo (default limit: **60 MB**).
3. **Compare Before & After:** Drag the vertical divider across the canvas to compare the original photo with the bokeh output.
4. **Switch Views:** Toggle between **Result**, **Depth**, and **Mask** above the preview canvas.
5. **Adjust Bokeh Controls:**
* **Background blur** — Controls the intensity of the out-of-focus rendering.
* **Subject coverage** — Controls how much of the near depth range remains sharp. Increase this if part of your foreground subject gets blurred.
* **Edge softness** — Widens the transition falloff between sharp and blurred regions.


6. **Reset or Download:** Click **Reset** to restore default slider values, or **Download** to export the full-resolution render.

*Previews are downscaled for fast slider responsiveness; downloading renders directly against the full-resolution original using the cached depth map.*

---

## 🧠 Available Models

| ID | Checkpoint | Parameters | Approx. Size | Notes |
| --- | --- | --- | --- | --- |
| `s` | `DepthPro2-S` | 24M | ~97 MB | Default; fastest inference |
| `b` | `DepthPro2-B` | 97M | ~386 MB | Balanced speed and edge quality |
| `l` | `DepthPro2-L` | 334M | ~1.3 GB | Crisper subject boundaries |
| `h` | `DepthPro2-H` | 872M | ~3.5 GB | Highest quality; requires larger GPU VRAM |

Weights are saved under `Models/` by default. Switching models unloads the previous checkpoint before loading the new one, and at startup the best already-downloaded model is warmed up in the background.

---

## ⚙️ Configuration

Configuration is read from environment variables and a repository-root `.env` file with the following precedence:

**Exported shell variable → `.env` value → Built-in default**

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Network interface the server binds to |
| `PORT` | `9632` | HTTP port |
| `DEFAULT_MODEL` | `s` | Preselected checkpoint (`s`, `b`, `l`, or `h`) |
| `DEPTH_MODELS_DIR` | `Models` | Directory for downloaded model weights |
| `DEPTH_STORAGE_DIR` | `storage` | Directory for uploaded job artefacts |
| `MAX_UPLOAD_BYTES` | `62914560` | Maximum upload file size in bytes (60 MB) |
| `MAX_INFERENCE_SIDE` | `2048` | Maximum long-side resolution sent to the network |

Example override without modifying `.env`:

```bash
PORT=9000 uv run run.py

```

---

## 🔬 How It Works

* **Decoding & Focal Length:** Uploaded images are decoded via `depth_pro_2.load_rgb`, extracting or estimating focal length from metadata.
* **Metric Depth Inference:** Images are downscaled to at most `MAX_INFERENCE_SIDE` on their long edge, producing a metric depth map saved alongside a Turbo-colored preview.
* **Sharpness Ramp:** Depth is converted to disparity, robustly normalized, and mapped to a smooth sharpness ramp governed by **Subject coverage** and **Edge softness**.
* **Halo-Free Bokeh:** Rendering blends five blur levels over a filled background plate to prevent bright subject edges from bleeding outward as a glowing halo.
* **On-Demand Slider Rendering:** Masks and bokeh results render directly from the stored depth map, keeping slider adjustments instantaneous.

> **Notes:** HEIC/HEIF support for iPhone photos activates automatically when `pillow-heif` is installed. The UI loads Tailwind CSS via CDN, while all image processing stays strictly local.

---

## 📂 Project Layout

```text
app/
├── main.py                 # FastAPI app, routers, static file mounting
├── config.py               # Environment and .env configuration
├── schemas.py              # Pydantic API response models
├── routers/
│   ├── jobs.py             # Upload, history, masks, previews, results
│   ├── models.py           # Model catalog, download, activation
│   └── system.py           # Device and status endpoint
└── services/
    ├── depth_engine.py     # Model loading, inference, device handling
    ├── model_manager.py    # Weight downloads, progress, active model
    ├── jobs.py             # Disk-backed job store and render cache
    └── imaging.py          # Depth, mask, and bokeh image processing
static/
├── index.html              # Single-page UI
└── js/                     # Frontend modules
Data/                       # Sample photographs
Models/                     # Downloaded weights (generated, gitignored)
storage/                    # Job artefacts (generated, gitignored)
test/main.py                # Standalone Depth Pro 2 depth-map demo
run.py                      # Uvicorn entry point

```

---

## 🔌 HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/models` | Model catalog with download and load states |
| `POST` | `/api/models/{id}/download` | Download a checkpoint (`auto_load=true` by default) |
| `POST` | `/api/models/{id}/load` | Activate a downloaded checkpoint |
| `GET` | `/api/system` | Active device, loaded model, and job count |
| `GET` | `/api/jobs` | List all jobs, newest first |
| `POST` | `/api/jobs` | Upload an image and create a job |
| `GET` | `/api/jobs/{job_id}` | Retrieve job metadata |
| `DELETE` | `/api/jobs/{job_id}` | Delete a single job |
| `DELETE` | `/api/jobs` | Clear all job history |
| `GET` | `/api/jobs/{job_id}/original` | Fetch stored original image |
| `GET` | `/api/jobs/{job_id}/thumbnail` | Fetch job thumbnail |
| `GET` | `/api/jobs/{job_id}/depth` | Fetch Turbo depth heatmap |
| `GET` | `/api/jobs/{job_id}/mask` | Fetch subject mask |
| `GET` | `/api/jobs/{job_id}/mask/preview` | Fetch greyscale mask preview |
| `GET` | `/api/jobs/{job_id}/result` | Render bokeh image |

**Result Query Parameters:** `blur` (`0–100`), `focus` (`0–1`), `feather` (`0–1`), `fmt` (`jpeg` or `png`), `max` (`256–4096`), and `download` (`true`/`false`).

```text
GET /api/jobs/<job_id>/result?blur=65&focus=0.8&feather=0.1&fmt=png

```

---

## 🧪 Standalone Depth Demo

`test/main.py` runs standalone depth-map inference outside the web UI. It downloads `DepthPro2-B` along with the focal estimator, processes `Data/img_2.jpg`, and saves a Turbo-colored depth map to `Output/img_2_depth.png`:

```bash
uv run python test/main.py

```

---

## 🛠️ Troubleshooting

* **Dropzone asks to download a model:** Select a checkpoint in the model modal and wait until its status shows **Active**.
* **Upload fails with "still loading" or "not downloaded":** Checkpoint downloads and initialization run asynchronously; wait until the header chip turns green.
* **Slow inference:** Ensure CUDA is available, or switch to a smaller checkpoint (`s` or `b`) / lower `MAX_INFERENCE_SIDE`.
* **Subject edges look blurred or harsh:** Increase **Subject coverage** if part of the foreground subject blurs, or increase **Edge softness** for a smoother transition.
* **Environment setting appears ignored:** Check for a local `.env` file in the repository root, as it overrides defaults in `app/config.py`.
