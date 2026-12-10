FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/hf-cache

WORKDIR /app

# Install locked runtime dependencies first for better layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --group retrieval

COPY src ./src
COPY sample_docs ./sample_docs
RUN uv sync --frozen --no-dev --group retrieval

RUN useradd --system --uid 10001 --no-create-home app \
    && mkdir -p /app/data/hf-cache \
    && chown -R app:app /app/data /app/sample_docs
USER app

# Baked-in assessment corpus for ingest (rebuild image after changing sample_docs/).
ENV INGEST_CORPUS=/app/sample_docs

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "knowledge_assistant.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
