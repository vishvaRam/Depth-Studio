"""Job endpoints: upload, history, masks, results and file serving."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ..config import DEFAULT_BLUR, DEFAULT_FEATHER, DEFAULT_FOCUS, MAX_UPLOAD_BYTES
from ..schemas import JobSummary
from ..services.container import Services, get_services
from ..services.jobs import InvalidImage, JobNotFound, to_summary
from ..services.model_manager import ModelBusy, ModelUnavailable

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

_NO_STORE = {"Cache-Control": "no-store"}


def _describe(exc: Exception) -> str:
    return str(exc) or exc.__class__.__name__


def _meta(services: Services, job_id: str) -> dict:
    try:
        return services.store.get(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc


@router.get("", response_model=list[JobSummary])
def list_jobs(services: Services = Depends(get_services)) -> list[JobSummary]:
    """History, newest first."""
    return [to_summary(meta) for meta in services.store.list()]


@router.post("", response_model=JobSummary, status_code=201)
async def create_job(
    file: UploadFile = File(...),
    services: Services = Depends(get_services),
) -> JobSummary:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        limit = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Image is larger than {limit} MB.")

    try:
        meta = await run_in_threadpool(
            services.store.create,
            file.filename or "upload.jpg",
            data,
            services.manager,
        )
    except InvalidImage as exc:
        raise HTTPException(status_code=400, detail=_describe(exc)) from exc
    except ModelUnavailable as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "model_unavailable", "message": _describe(exc)},
        ) from exc
    except ModelBusy as exc:
        raise HTTPException(status_code=409, detail=_describe(exc)) from exc
    return to_summary(meta)


@router.get("/{job_id}", response_model=JobSummary)
def get_job(job_id: str, services: Services = Depends(get_services)) -> JobSummary:
    return to_summary(_meta(services, job_id))


@router.delete("/{job_id}", status_code=204)
def delete_job(job_id: str, services: Services = Depends(get_services)) -> Response:
    try:
        services.store.delete(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    return Response(status_code=204)


@router.delete("", status_code=204)
def clear_jobs(services: Services = Depends(get_services)) -> Response:
    services.store.clear()
    return Response(status_code=204)


@router.get("/{job_id}/original", include_in_schema=False)
def original(job_id: str, services: Services = Depends(get_services)) -> FileResponse:
    try:
        path = services.store.original_path(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    return FileResponse(path, media_type="image/jpeg")


@router.get("/{job_id}/thumbnail", include_in_schema=False)
def thumbnail(job_id: str, services: Services = Depends(get_services)) -> FileResponse:
    try:
        path = services.store.thumbnail_path(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    return FileResponse(path, media_type="image/jpeg")


@router.get("/{job_id}/depth", include_in_schema=False)
def depth_preview(job_id: str, services: Services = Depends(get_services)) -> FileResponse:
    try:
        path = services.store.depth_preview_path(job_id)
    except JobNotFound as exc:
        raise HTTPException(status_code=404, detail="Job not found.") from exc
    return FileResponse(path, media_type="image/png")


@router.get("/{job_id}/mask", include_in_schema=False)
def mask(
    job_id: str,
    focus: float = Query(DEFAULT_FOCUS, ge=0.0, le=1.0),
    feather: float = Query(DEFAULT_FEATHER, ge=0.0, le=1.0),
    services: Services = Depends(get_services),
) -> Response:
    _meta(services, job_id)
    return Response(
        content=services.store.mask_png(job_id, focus, feather),
        media_type="image/png",
        headers=_NO_STORE,
    )


@router.get("/{job_id}/mask/preview", include_in_schema=False)
def mask_preview(
    job_id: str,
    focus: float = Query(DEFAULT_FOCUS, ge=0.0, le=1.0),
    feather: float = Query(DEFAULT_FEATHER, ge=0.0, le=1.0),
    services: Services = Depends(get_services),
) -> Response:
    _meta(services, job_id)
    return Response(
        content=services.store.mask_preview_png(job_id, focus, feather),
        media_type="image/png",
        headers=_NO_STORE,
    )


@router.get("/{job_id}/result", include_in_schema=False)
def result(
    job_id: str,
    blur: float = Query(DEFAULT_BLUR, ge=0.0, le=100.0),
    focus: float = Query(DEFAULT_FOCUS, ge=0.0, le=1.0),
    feather: float = Query(DEFAULT_FEATHER, ge=0.0, le=1.0),
    fmt: str = Query("jpeg", pattern="^(jpeg|png)$"),
    max_side: int | None = Query(
        None,
        alias="max",
        ge=256,
        le=4096,
        description="Downscale the render to this long side (live preview).",
    ),
    download: bool = Query(True),
    services: Services = Depends(get_services),
) -> Response:
    _meta(services, job_id)
    content, media_type, filename = services.store.result(
        job_id, blur, focus, feather, fmt, max_side=max_side
    )
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'} if download else _NO_STORE
    return Response(content=content, media_type=media_type, headers=headers)
