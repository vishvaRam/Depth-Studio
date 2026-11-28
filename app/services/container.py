"""Shared application services and FastAPI dependency helpers."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from .jobs import JobStore
from .model_manager import ModelManager


@dataclass
class Services:
    manager: ModelManager
    store: JobStore


def get_services(request: Request) -> Services:
    return request.app.state.services
