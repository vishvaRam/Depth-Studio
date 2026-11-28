"""Threaded wrapper around the Depth Pro 2 model."""

from __future__ import annotations

import gc
import threading
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator
from safetensors.torch import load_file


class ModelNotLoaded(RuntimeError):
    """Raised when inference is requested before any weights are in memory."""


class DepthEngine:
    """Loads one Depth Pro 2 checkpoint at a time and runs single-image inference."""

    def __init__(self, device: torch.device | str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        self._precision = (
            torch.bfloat16 if self._device.type in ("cuda", "mps") else torch.float32
        )
        self._model: DepthPro2 | None = None
        self._transform: Callable[[np.ndarray], torch.Tensor] | None = None
        self._model_id: str | None = None
        self._lock = threading.RLock()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def precision_label(self) -> str:
        return "bfloat16" if self._precision is torch.bfloat16 else "float32"

    @property
    def active_model_id(self) -> str | None:
        return self._model_id

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def device_info(self) -> dict:
        if self._device.type == "cuda":
            name = torch.cuda.get_device_name(self._device)
            total = torch.cuda.get_device_properties(self._device).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(self._device) / 1024**3
        else:
            name = "CPU"
            total = None
            allocated = None
        return {
            "type": self._device.type,
            "name": name,
            "precision": self.precision_label,
            "torch_version": torch.__version__,
            "total_memory_gb": round(total, 1) if total else None,
            "allocated_memory_gb": round(allocated, 2) if allocated else None,
        }

    def load(
        self,
        model_id: str,
        model_dir: Path,
        fov_path: Path,
        progress: Callable[[float, str], None] | None = None,
    ) -> None:
        """Load ``model_dir`` plus the shared focal-length estimator, replacing any model."""

        def report(fraction: float, message: str) -> None:
            if progress is not None:
                progress(fraction, message)

        with self._lock:
            self._release_locked()

            report(0.1, "Allocating model weights")
            model = DepthPro2.from_pretrained(str(model_dir), precision=self._precision)

            report(0.45, "Loading focal-length estimator")
            model.fov = FOVEstimator(self._precision)
            model.fov.load_state_dict(load_file(str(fov_path)))

            report(0.8, "Moving weights to device")
            model = model.to(self._device).eval()

            self._model = model
            self._model_id = model_id
            self._transform = partial(to_normalized_tensor, device=self._device)
            report(1.0, "Model ready")

    def infer(
        self, rgb: np.ndarray, f_px: float | None = None
    ) -> tuple[np.ndarray, float | None]:
        """Run inference on an ``(H, W, 3)`` uint8 image, returning metric depth."""
        with self._lock:
            if self._model is None or self._transform is None:
                raise ModelNotLoaded("No depth model is loaded yet.")
            with torch.inference_mode():
                prediction = self._model.infer(self._transform(rgb), f_px=f_px)
                depth = prediction["depth"]
                focal = prediction["focallength_px"]
            if depth is None:
                raise RuntimeError("The model did not produce a metric depth map.")
            focal_value = float(focal) if focal is not None else None
            return depth.float().cpu().numpy(), focal_value

    def release(self) -> None:
        with self._lock:
            self._release_locked()

    def _release_locked(self) -> None:
        if self._model is not None:
            self._model = None
            self._transform = None
            self._model_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
