# Depth Studio

A local FastAPI + Tailwind studio for **subject-aware background blur**, powered by
[Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2). Upload a photo,
Depth Pro 2 estimates metric depth, and the UI turns that depth into a soft subject mask so the
background melts away while your subject stays razor sharp.

![stack](https://img.shields.io/badge/FastAPI-0.165-009688) ![stack](https://img.shields.io/badge/Tailwind-CDN-38bdf8) ![stack](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)

## Features

- **Depth-driven bokeh** — the preview is a real composite rendered by the server (downscaled
  for speed, cached), so the on-screen result is the same code path as the downloaded file. The
  blur ramps with distance instead of switching on at a threshold, so backgrounds melt
  progressively the way the depth map does.
- **Before/after comparison slider** — drag anywhere on the image to reveal the original. Both
  panes share one geometry, so they stay pixel-aligned.
- **Fine tuning** — blur strength, subject coverage and edge softness re-render the preview
  server-side (debounced), so every slider changes what you see and what you download.
- **Preview modes** — Result, Depth heatmap and Subject mask.
- **History sidebar** — thumbnails of every processed image, click to reopen, delete or clear.
- **Model manager** — S / B / L / H+ checkpoints with live download progress, one-click
  activation, automatic download→load flow and startup warm-up of the best downloaded model.
- **Local only** — images, depth maps and masks never leave the machine; they live in
  `storage/jobs/<id>/`.

## Quick start

```bash
uv sync                       # installs FastAPI, uvicorn, torch, depth-pro-2, …
uv run python run.py          # http://0.0.0.0:9632
```

The server runs on **port 9632** (override with `PORT=…`). Open <http://localhost:9632>.

Configuration is read from the environment, with an optional `.env` at the repo root:

```bash
cp .env.example .env          # then edit as needed
```

`app/config.py` calls `load_dotenv(BASE_DIR / ".env")` before reading anything, so the file
supplies `HOST`, `PORT`, `DEFAULT_MODEL`, `DEPTH_MODELS_DIR`, `DEPTH_STORAGE_DIR`,
`MAX_UPLOAD_BYTES` and `MAX_INFERENCE_SIDE`. Variables already exported in the shell win over the
file, so `PORT=9000 uv run python run.py` still works.

If no checkpoint is present yet, the model picker opens automatically. **S** (`DepthPro2-S`,
~97 MB) is the default; **B** (~386 MB) trades speed for a little more detail. Weights are
downloaded from Hugging Face into `./Models` and the shared focal-length estimator
(`apple/DepthPro2-focal`) is fetched on first load. The default is only a preference: if that
checkpoint is not on disk the best downloaded one is used instead.

To use an existing install of the environment instead of `uv sync`:

```bash
.venv/bin/python run.py
```

## Project layout

```
app/
  main.py                  FastAPI factory, lifespan, static mount
  config.py                .env loading, paths, port, model and blur defaults
  schemas.py               Pydantic response models
  routers/
    models.py              /api/models, download + activate
    jobs.py                /api/jobs upload, history, mask, result, files
    system.py              /api/system device + history stats
  services/
    depth_engine.py        model loading / inference (one model at a time)
    model_manager.py       catalog, HF downloads with byte progress, activation
    jobs.py                disk-backed job store and mask/result rendering
    imaging.py             depth normalisation, alpha mask, blurred composite
    container.py           shared services + DI helper
static/
  index.html               Tailwind (Play CDN) markup + theme config
  js/{app,api,models,ui}.js
test/test_pipeline.py      smoke test for depth → mask → composite (no server)
storage/jobs/<id>/         original.jpg, thumb.jpg, depth.npy, depth.png, mask*.png, meta.json
Models/                    downloaded checkpoints (DepthPro2-S/B/L/H, DepthPro2-focal)
```

## API sketch

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/models` | catalog with download/load state + device info |
| `POST` | `/api/models/{id}/download` | start HF download (`?auto_load=true`) |
| `POST` | `/api/models/{id}/load` | activate a downloaded checkpoint |
| `GET` | `/api/jobs` | history, newest first |
| `POST` | `/api/jobs` | multipart upload → depth + job metadata |
| `GET` | `/api/jobs/{id}/mask?focus=&feather=` | RGBA sharpness mask (255 = in focus) |
| `GET` | `/api/jobs/{id}/mask/preview` | greyscale sharpness preview |
| `GET` | `/api/jobs/{id}/result?blur=&focus=&feather=&max=` | blurred composite; `max` downscales it (live preview), `download=false` skips the attachment header |
| `DELETE` | `/api/jobs/{id}` | delete one job |

Interactive docs: <http://localhost:9632/docs>.

## Tuning the look

All styling lives in Tailwind utility classes inside `static/index.html` and the small
`static/js/*.js` templates (the Tailwind Play CDN scans DOM insertions too). Only the values that
depend on the photo are written inline by JS: the image URLs, the `--split` variable that drives
the compare clip, the compare box size and the slider fill gradient.

- `app/config.py` sets the default blur (55), subject coverage (0.80) and edge softness (0), plus
  `MAX_BLUR_FRACTION = 0.02` — blur 100 corresponds to 2 % of the image width. The blur is applied
  server-side, so the preview and the download scale together. `static/js/app.js` mirrors the
  defaults so the sliders start there on every job.
- The sharpness ramp (`imaging._sharpness`) runs in *depth* space from the nearest depth (fully
  sharp) down to the focus plane (`1 - coverage`, fully blurred), so blur strength follows the
  depth map: a receding surface such as a road goes gradually soft instead of staying sharp up to
  a threshold line. Edge softness stretches the ramp towards the camera (`plane × (1 - 0.4 ×
  feather)`), which makes the falloff even more gradual. Because the ramp lives in depth space,
  silhouettes (where depth jumps) stay crisp.
- The background is blurred from a *plate* with the still-sharp core replaced by a diffusion of
  the surrounding background (`imaging._background_plate`). Blurring the photo directly would
  smear bright subject pixels outward and leave a glowing rim around the subject.
- The blur is a blend of five levels (sharp, 15 %, 40 %, 70 % and full radius) picked per pixel
  by depth, so a mid-distance surface gets a genuinely softer version of itself rather than a
  sharp/blurred double exposure. Only the levels from 40 % up blur the plate; the 15 % level
  blurs the photo itself. Its kernel is a few pixels wide, so it needs no bleed protection, and
  the plate is built at ~480 px — blending that 5-10× upscale over the still-sharp near field
  reads as smeared, blocky patches on cobbles, clothing and road markings.
- The viewer requests `/result?max=1440` for a fast preview; `JobStore` caches the last few
  renders, and the Download button asks for the full-resolution composite.
- `MAX_INFERENCE_SIDE` (2048 px) caps the resolution sent to the network; the mask is upscaled
  for display, which keeps large 4K/6K photos responsive without touching the original file.
- Subject coverage is depth-relative: raise it when near objects (hands, props) should stay
  sharp, lower it to melt more of the scene.

## Verification

```bash
uv run python test/test_pipeline.py
```

This loads the preferred downloaded checkpoint, runs the full depth → mask → composite pipeline
on `Data/img_2.jpg` and asserts the artefacts. It does not start the HTTP server.

> Depth Pro 2 weights are released under Apple's model licence — see the model card in
> `Models/DepthPro2-*/README.md`.
