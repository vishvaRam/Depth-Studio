# Depth Studio

Depth Studio is a local, browser-based portrait-mode studio. Upload a photo, and Apple Depth Pro 2 estimates metric depth on your machine; the web UI then renders depth-aware bokeh that keeps the near subject sharp while the background falls softly out of focus.

Everything that matters for editing — inference, masks, previews, and downloads — runs through the FastAPI server on your own computer. Model weights are downloaded from Hugging Face on first use.

## Features

- **Local depth estimation** with Apple Depth Pro 2 (S, B, L, and H+ checkpoints).
- **Before/after comparison** with a draggable split control.
- **Live previews** for the bokeh result, depth heatmap, and subject mask.
- **Three image controls**: background blur, subject coverage, and edge softness.
- **History** of uploaded jobs, with thumbnails and per-job deletion.
- **Full-resolution downloads** as JPEG, plus PNG through the API.
- **Device-aware loading**: CUDA is used when available, with a CPU fallback.
- **No image upload to a third-party service**; photos stay on the machine running the server.

## Quick start

Requirements:

- [uv](https://docs.astral.sh/uv/) installed
- Python 3.12 (uv can provision it from `.python-version`)
- Internet access on first run, to install packages and download model weights
- A CUDA GPU is recommended for larger models, but CPU inference works

From the repository root:

```bash
uv sync
cp .env.example .env   # optional: customise host, port, model, or paths
uv run run.py
```

Then open:

```text
http://localhost:9632
```

On the first launch, the UI opens the model picker. Download a checkpoint (the small `S` model is the default), wait for it to load, and then drop in an image. The shared focal-length estimator is downloaded automatically when a model is loaded.

Interactive API documentation is available at `http://localhost:9632/docs`.

## Using the studio

1. Pick a model from the chip in the header or the modal. Bigger checkpoints resolve finer edges but need more memory and time.
2. Upload an image by clicking the dropzone or dragging a file onto it. The default limit is 60 MB.
3. Drag the vertical divider to compare the original with the rendered result.
4. Switch between **Result**, **Depth**, and **Mask** above the image.
5. Adjust the sliders:
   - **Background blur** — strength of the out-of-focus rendering.
   - **Subject coverage** — how much of the near depth range stays sharp. Increase it if part of your subject gets blurred.
   - **Edge softness** — widens the transition between sharp and blurred areas.
6. Use **Reset** to return to the defaults, or **Download** to save the current result.

The sliders re-render on the server from the stored depth map. Previews are downscaled for responsiveness; the download uses the full-resolution original.

## Configuration

Configuration is read from the environment and a repo-root `.env` file. Copy `.env.example` to `.env` and edit it as needed.

Precedence is: **exported shell variable → `.env` value → built-in default**. Relative path values resolve from the repository root.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Interface the server binds to |
| `PORT` | `9632` | HTTP port |
| `DEFAULT_MODEL` | `s` | Preselected checkpoint: `s`, `b`, `l`, or `h` |
| `DEPTH_MODELS_DIR` | `Models` | Directory for downloaded weights |
| `DEPTH_STORAGE_DIR` | `storage` | Directory for job artefacts |
| `MAX_UPLOAD_BYTES` | `62914560` | Maximum upload size, in bytes |
| `MAX_INFERENCE_SIDE` | `2048` | Long side of the image sent to the network |

For example, to use a different port without editing `.env`:

```bash
PORT=9000 uv run run.py
```

If a setting appears stuck, check for a local `.env` before changing defaults in `app/config.py` — `.env` wins.

## Available models

| ID | Checkpoint | Parameters | Approx. size | Notes |
| --- | --- | --- | --- | --- |
| `s` | DepthPro2-S | 24M | 97 MB | Default; fastest |
| `b` | DepthPro2-B | 97M | 386 MB | Balanced |
| `l` | DepthPro2-L | 334M | 1.3 GB | Crisper edges |
| `h` | DepthPro2-H | 872M | 3.5 GB | Highest quality; needs a large GPU |

Weights are stored under `Models/` by default. Switching models unloads the previous checkpoint before loading the new one. At startup, the best already-downloaded model is warmed up in the background.

## How it works

- Uploaded files are decoded with `depth_pro_2.load_rgb`, which also estimates focal length when the image metadata provides it.
- The image is downscaled to at most `MAX_INFERENCE_SIDE` on its long side before inference.
- Depth Pro 2 produces a metric depth map, saved per job alongside a Turbo-coloured preview.
- Depth is converted to disparity, robustly normalised, and turned into a smooth sharpness ramp controlled by **subject coverage** and **edge softness**.
- The bokeh render blends five blur levels. A filled background plate prevents bright subject pixels from smearing outward as a glowing rim.
- Masks and results are rendered on demand from the stored depth map, so slider changes do not re-run the neural network.

For iPhone photos, HEIC/HEIF decoding is enabled when `pillow-heif` is installed in the environment; it is an optional extra and not required for JPG, PNG, or WebP.

The frontend loads Tailwind CSS from a CDN, so an internet connection is needed for styled pages unless the script is already cached. Image processing itself does not leave the local server.

## Project layout

```text
app/
  main.py                 FastAPI app, routers, static files
  config.py               Environment and .env configuration
  schemas.py              API response models
  routers/
    jobs.py               Upload, history, masks, previews, results
    models.py             Model listing, download, activation
    system.py             Device and status endpoint
  services/
    depth_engine.py       Model loading, inference, device handling
    model_manager.py      Weight downloads, progress, active model
    jobs.py               Disk-backed job store and render cache
    imaging.py            Depth, mask, and bokeh image processing
static/
  index.html              Single-page UI
  js/                     Frontend modules
Data/                     Sample photographs
Models/                   Downloaded weights (generated, gitignored)
storage/                  Job artefacts (generated, gitignored)
test/main.py              Standalone Depth Pro 2 depth-map demo
run.py                    Uvicorn entry point
```

## HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/models` | Model catalog with download/load state |
| `POST` | `/api/models/{id}/download` | Download a checkpoint; `auto_load=true` by default |
| `POST` | `/api/models/{id}/load` | Activate a downloaded checkpoint |
| `GET` | `/api/system` | Device, active model, and history count |
| `GET` | `/api/jobs` | List jobs, newest first |
| `POST` | `/api/jobs` | Upload an image and create a job |
| `GET` | `/api/jobs/{job_id}` | Get one job summary |
| `DELETE` | `/api/jobs/{job_id}` | Delete one job |
| `DELETE` | `/api/jobs` | Clear all jobs |
| `GET` | `/api/jobs/{job_id}/original` | Stored original |
| `GET` | `/api/jobs/{job_id}/thumbnail` | History thumbnail |
| `GET` | `/api/jobs/{job_id}/depth` | Depth heatmap |
| `GET` | `/api/jobs/{job_id}/mask` | Subject mask |
| `GET` | `/api/jobs/{job_id}/mask/preview` | Greyscale mask preview |
| `GET` | `/api/jobs/{job_id}/result` | Bokeh render |

Useful result query parameters: `blur` (`0–100`), `focus` (`0–1`), `feather` (`0–1`), `fmt` (`jpeg` or `png`), `max` (preview long side, `256–4096`), and `download` (`true`/`false`). For example:

```text
/api/jobs/<job_id>/result?blur=65&focus=0.8&feather=0.1&fmt=png
```

## Standalone depth demo

`test/main.py` is a separate script, not part of the web UI. It downloads DepthPro2-B plus the focal estimator, runs inference on `Data/img_2.jpg`, and writes a Turbo-coloured depth image to `Output/img_2_depth.png`:

```bash
uv run python test/main.py
```

Be aware that this downloads the larger B checkpoint.

## Troubleshooting

- **The dropzone says a model must be downloaded** — choose a checkpoint in the model modal and wait until its status is **Active**.
- **Upload fails with “still loading” or “not downloaded”** — model downloads and loading happen in the background; wait for the header chip to turn green.
- **Inference is slow** — the app falls back to CPU when CUDA is unavailable. Use a smaller checkpoint or a smaller `MAX_INFERENCE_SIDE`.
- **Edges look wrong** — raise **Subject coverage** if the subject is blurred, or raise **Edge softness** for a softer transition.
- **A setting seems ignored** — check the repo-root `.env`; it overrides values in `app/config.py`.
