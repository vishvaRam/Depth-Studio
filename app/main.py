"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import JOBS_DIR, STATIC_DIR
from .routers import jobs, models, system
from .services.container import Services
from .services.depth_engine import DepthEngine
from .services.jobs import JobStore
from .services.model_manager import ModelManager


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = ModelManager(DepthEngine())
        store = JobStore(JOBS_DIR)
        app.state.services = Services(manager=manager, store=store)
        manager.start_warmup()
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(
        title="Depth Studio",
        description="Background blur powered by Apple Depth Pro 2.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.include_router(models.router)
    app.include_router(jobs.router)
    app.include_router(system.router)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    return app


app = create_app()
