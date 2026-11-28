"""Application-wide configuration values, read from the environment and ``.env``."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Values already exported in the shell win over the file, so `PORT=9000 python run.py`
# still overrides whatever `.env` says.
load_dotenv(BASE_DIR / ".env")


def _path_from_env(name: str, fallback: Path) -> Path:
    """Read a path from the environment; relative values resolve against the repo root."""
    raw = os.environ.get(name)
    if not raw:
        return fallback
    path = Path(raw).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


MODELS_DIR = _path_from_env("DEPTH_MODELS_DIR", BASE_DIR / "Models")
STORAGE_DIR = _path_from_env("DEPTH_STORAGE_DIR", BASE_DIR / "storage")
JOBS_DIR = STORAGE_DIR / "jobs"
STATIC_DIR = BASE_DIR / "static"

FOCAL_REPO = "apple/DepthPro2-focal"

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "9632"))
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "s")

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 60 * 1024 * 1024))
MAX_INFERENCE_SIDE = int(os.environ.get("MAX_INFERENCE_SIDE", "2048"))

THUMB_WIDTH = 420
ORIGINAL_JPEG_QUALITY = 92

DEFAULT_FOCUS = 0.80
DEFAULT_FEATHER = 0.0
DEFAULT_BLUR = 55
# Blur strength 100 blurs by this fraction of the image width.
MAX_BLUR_FRACTION = 0.02
