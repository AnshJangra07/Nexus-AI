# syntax=docker/dockerfile:1
FROM node:22-slim AS web
WORKDIR /web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY apps/web ./
RUN npm run build

FROM python:3.11-slim AS runtime
# Set WITH_ML=true to include sentence-transformers (PyTorch, several GB) for real semantic search.
ARG WITH_ML=false
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN if [ "$WITH_ML" = "true" ]; then uv sync --frozen --no-dev --extra ml; else uv sync --frozen --no-dev; fi
COPY alembic.ini ./
COPY migrations ./migrations
COPY data ./data
COPY --from=web /web/dist ./apps/web/dist
RUN useradd --system --uid 10001 --create-home nexus && mkdir -p /app/storage && chown -R nexus /app/storage
USER nexus
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD curl -fsS http://localhost:8000/health/live || exit 1
CMD ["nexus", "serve", "--host", "0.0.0.0", "--port", "8000"]
