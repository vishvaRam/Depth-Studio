"""Model catalog, downloads with progress and activation of a single model."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ..config import DEFAULT_MODEL, FOCAL_REPO, MODELS_DIR
from ..schemas import DeviceInfo, ModelInfo, ModelsSnapshot
from .depth_engine import DepthEngine


class ModelUnavailable(RuntimeError):
    """Raised when inference needs a model that is neither downloaded nor loadable."""


class ModelBusy(RuntimeError):
    """Raised when an action conflicts with an in-flight download or load."""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo: str
    parameters: str
    size_label: str
    size_bytes: int
    description: str

    @property
    def local_dir(self) -> Path:
        return MODELS_DIR / self.repo.split("/")[-1]


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="s",
        label="S",
        repo="apple/DepthPro2-S",
        parameters="24M",
        size_label="97 MB",
        size_bytes=97_276_281,
        description="Default. Fastest option, ideal for quick previews.",
    ),
    ModelSpec(
        id="b",
        label="B",
        repo="apple/DepthPro2-B",
        parameters="97M",
        size_label="386 MB",
        size_bytes=386_088_370,
        description="Balanced quality and speed.",
    ),
    ModelSpec(
        id="l",
        label="L",
        repo="apple/DepthPro2-L",
        parameters="334M",
        size_label="1.3 GB",
        size_bytes=1_335_885_092,
        description="Crisper subject edges for high resolution photos.",
    ),
    ModelSpec(
        id="h",
        label="H+",
        repo="apple/DepthPro2-H",
        parameters="872M",
        size_label="3.5 GB",
        size_bytes=3_488_504_857,
        description="Highest quality. Needs a large GPU for big images.",
    ),
)

SPECS_BY_ID = {spec.id: spec for spec in MODEL_SPECS}


@dataclass
class ModelState:
    spec: ModelSpec
    status: str = "not_downloaded"
    progress: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    message: str | None = None
    error: str | None = None
    active: bool = False


def _dir_size(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def _human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit != "GB" else f"{size:.2f} GB"
        size /= 1024
    return f"{size:.0f} B"


def _friendly_error(exc: Exception) -> str:
    text = str(exc).strip().splitlines()
    return text[0][:300] if text else exc.__class__.__name__


class ModelManager:
    """Owns model files under ``Models/`` and the active :class:`DepthEngine`."""

    def __init__(self, engine: DepthEngine | None = None):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.engine = engine or DepthEngine()
        self._states: dict[str, ModelState] = {
            spec.id: ModelState(spec=spec, total_bytes=spec.size_bytes) for spec in MODEL_SPECS
        }
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._remote_sizes: dict[str, int] = {}
        self._threads: dict[str, threading.Thread] = {}
        for spec in MODEL_SPECS:
            state = self._states[spec.id]
            if self._is_downloaded(spec):
                state.status = "downloaded"
                state.progress = 1.0
                state.downloaded_bytes = _dir_size(spec.local_dir)
                state.total_bytes = max(spec.size_bytes, state.downloaded_bytes)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _is_downloaded(spec: ModelSpec) -> bool:
        weights = spec.local_dir / "model.safetensors"
        try:
            return weights.is_file() and weights.stat().st_size > 1_000_000
        except OSError:
            return False

    def spec(self, model_id: str) -> ModelSpec:
        try:
            return SPECS_BY_ID[model_id]
        except KeyError:
            raise KeyError(f"Unknown model '{model_id}'.") from None

    def label(self, model_id: str | None) -> str:
        return SPECS_BY_ID[model_id].label if model_id in SPECS_BY_ID else "—"

    @property
    def focal_weights_path(self) -> Path:
        return MODELS_DIR / FOCAL_REPO.split("/")[-1] / "model.safetensors"

    def preferred_model_id(self) -> str | None:
        order = [DEFAULT_MODEL] + [spec.id for spec in MODEL_SPECS if spec.id != DEFAULT_MODEL]
        for model_id in order:
            spec = SPECS_BY_ID.get(model_id)
            if spec is not None and self._is_downloaded(spec):
                return model_id
        return None

    # ------------------------------------------------------------------ snapshot

    def snapshot(self) -> ModelsSnapshot:
        with self._lock:
            models = []
            for spec in MODEL_SPECS:
                state = self._states[spec.id]
                downloaded = self._is_downloaded(spec)
                models.append(
                    ModelInfo(
                        id=spec.id,
                        label=spec.label,
                        repo=spec.repo,
                        parameters=spec.parameters,
                        size_label=spec.size_label,
                        size_bytes=spec.size_bytes,
                        description=spec.description,
                        status=state.status,
                        downloaded=downloaded,
                        active=state.active,
                        progress=round(state.progress, 4),
                        downloaded_bytes=state.downloaded_bytes,
                        total_bytes=state.total_bytes or spec.size_bytes,
                        message=state.message,
                        error=state.error,
                    )
                )
            return ModelsSnapshot(
                models=models,
                active_model=self.engine.active_model_id,
                default_model=DEFAULT_MODEL if DEFAULT_MODEL in SPECS_BY_ID else None,
                device=DeviceInfo(**self.engine.device_info()),
            )

    # ------------------------------------------------------------------ actions

    def download(self, model_id: str, auto_load: bool = True) -> ModelsSnapshot:
        spec = self.spec(model_id)
        with self._lock:
            state = self._states[model_id]
            if state.status in ("downloading", "loading"):
                return self.snapshot()
            if self._is_downloaded(spec):
                state.status = "downloaded"
                state.progress = 1.0
                state.error = None
                state.downloaded_bytes = _dir_size(spec.local_dir)
                state.total_bytes = max(spec.size_bytes, state.downloaded_bytes)
                return self.snapshot()
            state.status = "downloading"
            state.progress = 0.0
            state.error = None
            state.message = "Contacting Hugging Face"
            thread = threading.Thread(
                target=self._download_worker,
                args=(spec, auto_load),
                name=f"download-{model_id}",
                daemon=True,
            )
            self._threads[model_id] = thread
        thread.start()
        return self.snapshot()

    def load(self, model_id: str) -> ModelsSnapshot:
        spec = self.spec(model_id)
        with self._lock:
            if self.engine.is_ready and self.engine.active_model_id == model_id:
                return self.snapshot()
            state = self._states[model_id]
            if state.status in ("loading",):
                return self.snapshot()
            if state.status == "downloading":
                raise ModelBusy(f"Model {spec.label} is still downloading.")
            if not self._is_downloaded(spec):
                self.download(model_id, auto_load=True)
                return self.snapshot()
            # Flip the status now so the UI starts polling immediately.
            state.status = "loading"
            state.progress = 0.02
            state.message = "Starting"
            state.error = None
            thread = threading.Thread(
                target=self._load_worker,
                args=(spec,),
                name=f"load-{model_id}",
                daemon=True,
            )
            self._threads[model_id] = thread
        thread.start()
        return self.snapshot()

    def start_warmup(self) -> None:
        """Load the best already-downloaded model in the background at startup."""
        model_id = self.preferred_model_id()
        if model_id is None:
            return
        with self._lock:
            state = self._states[model_id]
            state.status = "loading"
            state.progress = 0.02
            state.message = "Warming up"
        thread = threading.Thread(
            target=self._load_worker,
            args=(SPECS_BY_ID[model_id],),
            name="warmup",
            daemon=True,
        )
        thread.start()

    # ------------------------------------------------------------------ inference

    def ensure_ready(self, model_id: str | None = None) -> str:
        """Return the ready model id, loading a downloaded one synchronously if needed."""
        if self.engine.is_ready and self.engine.active_model_id is not None:
            if model_id is None or self.engine.active_model_id == model_id:
                return self.engine.active_model_id

        requested = model_id or self.engine.active_model_id or self.preferred_model_id()
        if requested is None:
            raise ModelUnavailable(
                "No depth model is available. Download a model first."
            )
        spec = self.spec(requested)
        if not self._is_downloaded(spec):
            raise ModelUnavailable(
                f"Model {spec.label} is not downloaded yet. Download it first."
            )
        self._load_sync(spec)
        return spec.id

    def infer(self, rgb, f_px: float | None = None):
        model_id = self.ensure_ready()
        depth, focal = self.engine.infer(rgb, f_px=f_px)
        return depth, focal, model_id

    # ------------------------------------------------------------------ workers

    def _download_worker(self, spec: ModelSpec, auto_load: bool) -> None:
        state = self._states[spec.id]
        try:
            total = self._remote_size(spec)
            with self._lock:
                state.total_bytes = total
                state.message = f"Downloading {_human_bytes(total)} of weights"
            spec.local_dir.mkdir(parents=True, exist_ok=True)

            stop = threading.Event()
            poller = threading.Thread(
                target=self._poll_download_size,
                args=(spec, stop),
                name=f"poll-{spec.id}",
                daemon=True,
            )
            poller.start()
            try:
                snapshot_download(repo_id=spec.repo, local_dir=str(spec.local_dir))
            finally:
                stop.set()
                poller.join(timeout=2)

            size = _dir_size(spec.local_dir)
            with self._lock:
                state.downloaded_bytes = max(size, state.total_bytes)
                state.progress = 1.0
                state.status = "downloaded"
                state.message = None
                state.error = None
            if auto_load:
                try:
                    self._load_sync(spec)
                except Exception:
                    pass  # _load_sync records the failure on the model state
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            with self._lock:
                state.status = "error"
                state.error = _friendly_error(exc)
                state.message = None
                state.progress = 0.0

    def _poll_download_size(self, spec: ModelSpec, stop: threading.Event) -> None:
        state = self._states[spec.id]
        while not stop.wait(0.5):
            size = _dir_size(spec.local_dir)
            with self._lock:
                if state.status != "downloading":
                    return
                state.downloaded_bytes = size
                total = state.total_bytes or spec.size_bytes
                state.progress = min(0.99, size / total) if total else 0.0

    def _remote_size(self, spec: ModelSpec) -> int:
        if spec.repo in self._remote_sizes:
            return self._remote_sizes[spec.repo]
        try:
            info = HfApi().model_info(spec.repo, files_metadata=True)
            total = sum(sibling.size or 0 for sibling in info.siblings)
            if total > 0:
                self._remote_sizes[spec.repo] = total
                return total
        except Exception:  # noqa: BLE001 - fall back to the catalog size
            pass
        return spec.size_bytes

    def _load_worker(self, spec: ModelSpec) -> None:
        try:
            self._load_sync(spec)
        except Exception:
            pass  # recorded on the state

    def _load_sync(self, spec: ModelSpec) -> None:
        with self._load_lock:
            if self.engine.is_ready and self.engine.active_model_id == spec.id:
                with self._lock:
                    self._states[spec.id].status = "ready"
                    self._states[spec.id].progress = 1.0
                    self._states[spec.id].active = True
                    for other in self._states.values():
                        if other.spec.id != spec.id:
                            other.active = False
                return

            with self._lock:
                state = self._states[spec.id]
                state.status = "loading"
                state.progress = 0.02
                state.message = "Checking focal-length estimator"
                state.error = None

            def report(fraction: float, message: str) -> None:
                with self._lock:
                    if state.status != "loading":
                        return
                    state.progress = max(state.progress, min(0.99, 0.05 + fraction * 0.94))
                    state.message = message

            try:
                fov_path = self._ensure_focal_weights(report)
                self.engine.load(spec.id, spec.local_dir, fov_path, progress=report)
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                with self._lock:
                    state.status = "error"
                    state.error = _friendly_error(exc)
                    state.message = None
                    state.progress = 0.0
                    for other in self._states.values():
                        other.active = False
                        if other.status == "ready":
                            other.status = "downloaded"
                raise

            with self._lock:
                state.status = "ready"
                state.progress = 1.0
                state.message = None
                state.error = None
                for other in self._states.values():
                    other.active = other.spec.id == spec.id
                    if other.spec.id != spec.id and other.status == "ready":
                        other.status = "downloaded"

    def _ensure_focal_weights(self, report: Callable[[float, str], None]) -> Path:
        path = self.focal_weights_path
        if path.is_file() and path.stat().st_size > 1_000_000:
            return path
        report(0.0, "Downloading focal-length estimator")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        return Path(
            hf_hub_download(
                repo_id=FOCAL_REPO,
                filename="model.safetensors",
                local_dir=str(MODELS_DIR / FOCAL_REPO.split("/")[-1]),
            )
        )

    # ------------------------------------------------------------------ shutdown

    def shutdown(self) -> None:
        self.engine.release()
