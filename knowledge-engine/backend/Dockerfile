# ==============================================================================
# Enterprise Knowledge Engine & Multi-Agent Harness — Backend Dockerfile
# Multi-stage lightweight Python 3.10 build with pre-configured CPU PyTorch & HuggingFace
# ==============================================================================
FROM python:3.10-slim AS builder

WORKDIR /app

# Install build tools for native C/C++ extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition
COPY requirements.txt .

# Install dependencies in wheels directory
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==============================================================================
# Final Lightweight Runtime Image
# ==============================================================================
FROM python:3.10-slim AS runner

WORKDIR /app

# Install runtime curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy installed python site-packages from builder
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Set production environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HOME=/app/cache/huggingface \
    PORT=8000

# Create persistence and cache directories
RUN mkdir -p /app/chroma_db /app/cache/huggingface /app/eval/results

# Copy backend application source code
COPY . /app

# Expose FastAPI port
EXPOSE 8000

# Health check matching the Phase 2 fast liveness probe
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Launch production ASGI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
