"""Model catalog endpoints: list, download with progress, activate."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from ..schemas import ModelsSnapshot
from ..services.container import Services, get_services
from ..services.model_manager import ModelBusy, ModelUnavailable

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=ModelsSnapshot)
def list_models(services: Services = Depends(get_services)) -> ModelsSnapshot:
    """Every catalog entry with download and load state."""
    return services.manager.snapshot()


@router.post("/{model_id}/download", response_model=ModelsSnapshot)
def download_model(
    model_id: str,
    auto_load: bool = Query(True, description="Load the model once the download finishes."),
    services: Services = Depends(get_services),
) -> ModelsSnapshot:
    try:
        return services.manager.download(model_id, auto_load=auto_load)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc


@router.post("/{model_id}/load", response_model=ModelsSnapshot)
def load_model(
    model_id: str,
    services: Services = Depends(get_services),
) -> ModelsSnapshot:
    try:
        return services.manager.load(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except ModelBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ModelUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
