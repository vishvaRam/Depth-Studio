"""Pydantic response models shared by the API routers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

ModelStatus = Literal[
    "not_downloaded",
    "downloading",
    "downloaded",
    "loading",
    "ready",
    "error",
]


class DeviceInfo(BaseModel):
    type: str
    name: str
    precision: str
    torch_version: str
    total_memory_gb: float | None = None
    allocated_memory_gb: float | None = None


class ModelInfo(BaseModel):
    id: str
    label: str
    repo: str
    parameters: str
    size_label: str
    size_bytes: int
    description: str
    status: ModelStatus
    downloaded: bool
    active: bool
    progress: float
    downloaded_bytes: int
    total_bytes: int
    message: str | None = None
    error: str | None = None


class ModelsSnapshot(BaseModel):
    models: list[ModelInfo]
    active_model: str | None
    default_model: str | None
    device: DeviceInfo


class JobUrls(BaseModel):
    original: str
    thumbnail: str
    depth: str
    mask: str
    mask_preview: str
    result: str


class JobSummary(BaseModel):
    id: str
    name: str
    created_at: str
    width: int
    height: int
    model_id: str
    model_label: str
    inference_ms: int
    focal_px: float | None = None
    focus: float
    feather: float
    blur: float
    urls: JobUrls


class SystemInfo(BaseModel):
    status: str
    active_model: str | None
    device: DeviceInfo
    history_count: int
