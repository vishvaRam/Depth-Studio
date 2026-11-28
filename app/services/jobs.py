"""Disk-backed job store: original image, depth map, subject masks and results."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from ..config import (
    DEFAULT_BLUR,
    DEFAULT_FEATHER,
    DEFAULT_FOCUS,
    MAX_INFERENCE_SIDE,
    ORIGINAL_JPEG_QUALITY,
    THUMB_WIDTH,
)
from ..schemas import JobSummary, JobUrls
from . import imaging
from .model_manager import ModelManager

try:  # Optional HEIC/HEIF decoding for iPhone photos.
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # noqa: BLE001 - purely optional
    pass

JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
META_FILE = "meta.json"
# Live previews are re-rendered on every slider move, so keep a few of them hot.
RENDER_CACHE_SIZE = 32
PREVIEW_CACHE_SIZE = 6


class JobNotFound(KeyError):
    """Raised when a job id does not exist on disk."""


class InvalidImage(ValueError):
    """Raised when an upload cannot be decoded as a photo."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _urls(job_id: str) -> JobUrls:
    base = f"/api/jobs/{job_id}"
    return JobUrls(
        original=f"{base}/original",
        thumbnail=f"{base}/thumbnail",
        depth=f"{base}/depth",
        mask=f"{base}/mask",
        mask_preview=f"{base}/mask/preview",
        result=f"{base}/result",
    )


def to_summary(meta: dict) -> JobSummary:
    return JobSummary(
        id=meta["id"],
        name=meta["name"],
        created_at=meta["created_at"],
        width=meta["width"],
        height=meta["height"],
        model_id=meta["model_id"],
        model_label=meta["model_label"],
        inference_ms=meta["inference_ms"],
        focal_px=meta.get("focal_px"),
        focus=meta.get("focus", DEFAULT_FOCUS),
        feather=meta.get("feather", DEFAULT_FEATHER),
        blur=meta.get("blur", DEFAULT_BLUR),
        urls=_urls(meta["id"]),
    )


class JobStore:
    """Persists jobs under ``storage/jobs/<id>/`` and renders masks on demand."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._depth_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._preview_cache: OrderedDict[tuple, Image.Image] = OrderedDict()
        self._render_cache: OrderedDict[tuple, tuple[bytes, str, str]] = OrderedDict()

    # ------------------------------------------------------------------ paths

    def _dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.match(job_id):
            raise JobNotFound(job_id)
        return self.root / job_id

    def original_path(self, job_id: str) -> Path:
        path = self._dir(job_id) / "original.jpg"
        if not path.is_file():
            raise JobNotFound(job_id)
        return path

    def thumbnail_path(self, job_id: str) -> Path:
        path = self._dir(job_id) / "thumb.jpg"
        if not path.is_file():
            raise JobNotFound(job_id)
        return path

    def depth_preview_path(self, job_id: str) -> Path:
        path = self._dir(job_id) / "depth.png"
        if not path.is_file():
            raise JobNotFound(job_id)
        return path

    # ------------------------------------------------------------------ create

    def create(self, filename: str, data: bytes, manager: ModelManager) -> dict:
        from depth_pro_2 import load_rgb

        if not data:
            raise InvalidImage("The uploaded file is empty.")

        suffix = Path(filename or "upload").suffix.lower() or ".img"
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(data)
                temp_path = Path(handle.name)
            try:
                rgb, f_px = load_rgb(str(temp_path))
            except Exception as exc:  # noqa: BLE001 - bad upload, not a server fault
                raise InvalidImage("Could not decode this file as an image.") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise InvalidImage("The image has an unsupported colour format.")
        height, width = rgb.shape[:2]
        if width < 32 or height < 32:
            raise InvalidImage("The image is too small to estimate depth.")

        image = Image.fromarray(rgb, "RGB")
        infer_image, scale = imaging.fit_long_side(image, MAX_INFERENCE_SIDE)
        # np.asarray() over a PIL image is read-only, which makes torch.from_numpy warn.
        infer_rgb = np.array(infer_image, dtype=np.uint8)
        infer_focal = f_px * scale if f_px else None

        started = time.perf_counter()
        depth, focal_px, model_id = manager.infer(infer_rgb, f_px=infer_focal)
        inference_ms = int((time.perf_counter() - started) * 1000)

        job_id = uuid4().hex[:12]
        job_dir = self._dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)

        (job_dir / "original.jpg").write_bytes(
            imaging.encode_jpeg(image, ORIGINAL_JPEG_QUALITY)
        )
        (job_dir / "thumb.jpg").write_bytes(
            imaging.encode_jpeg(imaging.make_thumbnail(image, THUMB_WIDTH), 82)
        )
        np.save(job_dir / "depth.npy", depth.astype(np.float32))
        (job_dir / "depth.png").write_bytes(imaging.depth_heatmap_png(depth))

        default_alpha = imaging.compute_alpha(depth, DEFAULT_FOCUS, DEFAULT_FEATHER)
        (job_dir / "mask.png").write_bytes(imaging.alpha_to_mask_png(default_alpha))
        (job_dir / "mask_preview.png").write_bytes(
            imaging.alpha_to_preview_png(default_alpha)
        )

        meta = {
            "id": job_id,
            "name": Path(filename or "image").name[:120],
            "created_at": _now_iso(),
            "width": width,
            "height": height,
            "mask_width": int(depth.shape[1]),
            "mask_height": int(depth.shape[0]),
            "model_id": model_id,
            "model_label": manager.label(model_id),
            "inference_ms": inference_ms,
            "focal_px": focal_px,
            "focus": DEFAULT_FOCUS,
            "feather": DEFAULT_FEATHER,
            "blur": DEFAULT_BLUR,
        }
        # Written last so a half-built job never appears in the history.
        (job_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with self._lock:
            self._depth_cache[job_id] = depth
            self._depth_cache.move_to_end(job_id)
            while len(self._depth_cache) > 6:
                self._depth_cache.popitem(last=False)
        return meta

    # ------------------------------------------------------------------ read

    def get(self, job_id: str) -> dict:
        meta_path = self._dir(job_id) / META_FILE
        if not meta_path.is_file():
            raise JobNotFound(job_id)
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise JobNotFound(job_id) from exc

    def list(self) -> list[dict]:
        metas = []
        for meta_path in self.root.glob(f"*/{META_FILE}"):
            try:
                metas.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        metas.sort(key=lambda meta: meta.get("created_at", ""), reverse=True)
        return metas

    def count(self) -> int:
        return sum(1 for _ in self.root.glob(f"*/{META_FILE}"))

    def depth(self, job_id: str) -> np.ndarray:
        with self._lock:
            cached = self._depth_cache.get(job_id)
            if cached is not None:
                self._depth_cache.move_to_end(job_id)
                return cached
        depth_path = self._dir(job_id) / "depth.npy"
        if not depth_path.is_file():
            raise JobNotFound(job_id)
        depth = np.load(depth_path)
        with self._lock:
            self._depth_cache[job_id] = depth
            while len(self._depth_cache) > 6:
                self._depth_cache.popitem(last=False)
        return depth

    # ------------------------------------------------------------------ render

    def mask_png(self, job_id: str, focus: float, feather: float) -> bytes:
        alpha = imaging.compute_alpha(self.depth(job_id), focus, feather)
        return imaging.alpha_to_mask_png(alpha)

    def mask_preview_png(self, job_id: str, focus: float, feather: float) -> bytes:
        alpha = imaging.compute_alpha(self.depth(job_id), focus, feather)
        return imaging.alpha_to_preview_png(alpha)

    def result(
        self,
        job_id: str,
        blur: float,
        focus: float,
        feather: float,
        fmt: str = "jpeg",
        max_side: int | None = None,
    ) -> tuple[bytes, str, str]:
        """Render the bokeh composite.

        ``max_side`` downscales the photo before compositing, which keeps the live
        preview cheap: the blur radius is a fraction of the image width, so a smaller
        render looks identical to the full-resolution one.
        """
        key = (job_id, blur, focus, feather, fmt, max_side)
        if max_side is not None:
            with self._lock:
                cached = self._render_cache.get(key)
                if cached is not None:
                    self._render_cache.move_to_end(key)
                    return cached

        meta = self.get(job_id)
        if max_side is not None:
            image = self._preview_source(job_id, max_side)
        else:
            with Image.open(self.original_path(job_id)) as source:
                image = source.convert("RGB")
        output = imaging.composite_bokeh(image, self.depth(job_id), blur, focus, feather)

        stem = Path(meta["name"]).stem or "image"
        stem = re.sub(r"[^A-Za-z0-9._ -]", "_", stem)[:80].strip() or "image"
        if fmt.lower() == "png":
            rendered = (imaging.encode_png(output), "image/png", f"{stem}_bokeh.png")
        else:
            rendered = (
                imaging.encode_jpeg(output, ORIGINAL_JPEG_QUALITY),
                "image/jpeg",
                f"{stem}_bokeh.jpg",
            )

        if max_side is not None:
            with self._lock:
                self._render_cache[key] = rendered
                self._render_cache.move_to_end(key)
                while len(self._render_cache) > RENDER_CACHE_SIZE:
                    self._render_cache.popitem(last=False)
        return rendered

    def _preview_source(self, job_id: str, max_side: int) -> Image.Image:
        """Decoded, downscaled copy of the photo (decoding 20 MP per slider move is slow)."""
        key = (job_id, max_side)
        with self._lock:
            cached = self._preview_cache.get(key)
            if cached is not None:
                self._preview_cache.move_to_end(key)
                return cached
        with Image.open(self.original_path(job_id)) as source:
            image = source.convert("RGB")
        image, _ = imaging.fit_long_side(image, max_side)
        with self._lock:
            self._preview_cache[key] = image
            self._preview_cache.move_to_end(key)
            while len(self._preview_cache) > PREVIEW_CACHE_SIZE:
                self._preview_cache.popitem(last=False)
        return image

    # ------------------------------------------------------------------ delete

    def delete(self, job_id: str) -> None:
        job_dir = self._dir(job_id)
        if not (job_dir / META_FILE).is_file():
            raise JobNotFound(job_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        with self._lock:
            self._depth_cache.pop(job_id, None)
            self._drop_caches(job_id)

    def clear(self) -> None:
        for child in self.root.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
        with self._lock:
            self._depth_cache.clear()
            self._preview_cache.clear()
            self._render_cache.clear()

    def _drop_caches(self, job_id: str) -> None:
        for key in [key for key in self._render_cache if key[0] == job_id]:
            del self._render_cache[key]
        for key in [key for key in self._preview_cache if key[0] == job_id]:
            del self._preview_cache[key]
