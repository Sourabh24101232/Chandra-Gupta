# Stage 1: Install Python dependencies into an isolated prefix
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY requirements.txt ./
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt

# Stage 2: Minimal non-root runtime image
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /app/data/vector_stores /app/data/notes /app/backend \
    && chown -R appuser:appuser /app

COPY --from=builder /install /usr/local

# Preserve host layout so BACKEND_ROOT=/app/backend and REPO_ROOT=/app
WORKDIR /app/backend
COPY --chown=appuser:appuser . /app/backend

USER appuser
EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
