FROM ghcr.io/astral-sh/uv:latest AS uv-tool

FROM vishva123/nvidia-cuda-13.2-cudnn-runtime-ubuntu24.04-python-3.12

COPY --from=uv-tool /uv /usr/local/bin/uv

ENV UV_PYTHON=python3.12 \
    UV_PYTHON_PREFERENCE=only-system \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=9632 \
    DEFAULT_MODEL=s \
    DEPTH_MODELS_DIR=/app/Models \
    DEPTH_STORAGE_DIR=/app/storage \
    MAX_UPLOAD_BYTES=62914560 \
    MAX_INFERENCE_SIDE=2048

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN uv sync --frozen --no-dev

EXPOSE 9632

CMD ["uv", "run", "--frozen", "run.py"]