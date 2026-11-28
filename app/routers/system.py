"""System status endpoint used by the header in the UI."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..schemas import DeviceInfo, SystemInfo
from ..services.container import Services, get_services

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("", response_model=SystemInfo)
def system_info(services: Services = Depends(get_services)) -> SystemInfo:
    snapshot = services.manager.snapshot()
    return SystemInfo(
        status="ok",
        active_model=snapshot.active_model,
        device=DeviceInfo(**services.manager.engine.device_info()),
        history_count=services.store.count(),
    )
