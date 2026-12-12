FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DATA_ROOT=/app/data \
    SQLITE_PATH=/app/data/editproof.db \
    SEGMENT_WEIGHTS_PATH=/app/weights/u2netp.onnx \
    SEGMENT_MODEL=u2netp \
    SEGMENT_WEIGHTS_SHA256=309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8 \
    HOST=0.0.0.0 \
    PORT=8000 \
    PUBLIC_HOST=127.0.0.1

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /uvx /usr/local/bin/

WORKDIR /app

# Install locked runtime dependencies first (layer caching)
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY web/ ./web/

RUN uv sync --frozen --no-dev

# Download u2netp.onnx at build time and verify its pinned SHA-256 (refuses build on mismatch)
RUN mkdir -p /app/weights /app/data && \
    uv run --frozen --no-dev python -c \
    "from pathlib import Path; from editproof.models.segment import ensure_u2netp_weights; p = ensure_u2netp_weights(Path('/app/weights/u2netp.onnx'), allow_download=True); print('Verified u2netp weights:', p)"

EXPOSE 8000

CMD ["sh", "-c", "exec uv run --frozen --no-dev python -m editproof.server --transport http --host 0.0.0.0 --port ${PORT:-8000}"]
