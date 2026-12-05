# API image for load testing: one uvicorn worker per container, scale with replicas.
# torch comes from the cu128 index pinned in uv.lock, so the image runs on CUDA when the
# container is given a GPU. Without one the embedder runs on CPU (code falls back), but the
# image still carries the CUDA wheels.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH" HF_HOME=/hf
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
EXPOSE 8000
CMD ["uvicorn", "callrecall.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--loop", "callrecall.loop:loop_factory", "--workers", "1"]
