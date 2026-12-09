# syntax=docker/dockerfile:1
# Two images from one file, both running as a non-root user:
#   docker build --target api -t debit-recovery-api .   # FastAPI, no Streamlit
#   docker build --target ui  -t debit-recovery-ui  .   # Streamlit, talks to the API
# Usually started together with `docker compose up` (see compose.yaml).

ARG PYTHON_IMAGE=python:3.12-slim-trixie

# ---------------------------------------------------------------- build stages
FROM ${PYTHON_IMAGE} AS build-base
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
# Bytecode compiled at build time (faster start); copy instead of hardlinks (the
# cache is a separate mount); the image's Python, never a downloaded one; no dev tools.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_DEV=1
WORKDIR /app

FROM build-base AS build-api
# Dependencies first: this layer is reused until uv.lock changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-group ui
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-group ui

FROM build-base AS build-ui
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked

# ---------------------------------------------------------------- runtime stages
FROM ${PYTHON_IMAGE} AS runtime-base
RUN groupadd --system app && useradd --system --gid app --create-home app
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

FROM runtime-base AS api
COPY --from=build-api /app/.venv /app/.venv
COPY src ./src
COPY scripts/prepare_data.py ./scripts/
COPY data/policies ./data/policies
# Generated data lives in /app/var (a volume in compose), apart from the policies
# shipped in the image. The synthetic data ends on 2026-11-30: pin "today" to it.
ENV DATABASE_PATH=/app/var/debit_recovery.db \
    CHECKPOINT_DB_PATH=/app/var/checkpoints.db \
    CHROMA_DIR=/app/var/chroma \
    AS_OF_DATE=2026-11-30
RUN mkdir /app/var && chown app:app /app/var
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# First start: create the database and policy index; later starts: nothing to do.
CMD ["sh", "-c", "python scripts/prepare_data.py && exec uvicorn debit_recovery.api:create_app --factory --host 0.0.0.0 --port 8000"]

FROM runtime-base AS ui
COPY --from=build-ui /app/.venv /app/.venv
COPY src ./src
USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"]
CMD ["streamlit", "run", "src/debit_recovery/ui/app.py", \
     "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
