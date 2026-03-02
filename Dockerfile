# Multi-stage build — keeps the final image lean.
# Stage 1: install dependencies (builder)
# Stage 2: copy only what's needed (runtime)

# ---------------------------------------------------------------------------
# Stage 1: Builder
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies (needed to compile some packages, removed in final stage)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---------------------------------------------------------------------------
# Stage 2: Runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder (no build tools in final image)
COPY --from=builder /install /usr/local

# Copy application code
COPY config.py .
COPY ingest.py .
COPY retrieval.py .
COPY agent.py .
COPY guardrails.py .
COPY api.py .
COPY main.py .
COPY evaluate.py .

# Create directories that the app writes to
# In production: these are mounted from persistent volumes
RUN mkdir -p /app/chroma_db /app/data

# Non-root user — security best practice for container deployments
RUN useradd --no-create-home --shell /bin/false appuser && \
    chown -R appuser:appuser /app
USER appuser

# Document what the container expects
# Actual values injected at runtime — NEVER baked into the image
ENV AZURE_OPENAI_ENDPOINT=""
ENV AZURE_OPENAI_API_KEY=""
ENV AZURE_OPENAI_API_VERSION=""
ENV AZURE_OPENAI_DEPLOYMENT=""
ENV AZURE_OPENAI_EMBEDDING_DEPLOYMENT=""
ENV CHROMA_PATH="/app/chroma_db"
ENV DATA_PATH="/app/data"

EXPOSE 8000

# Health check — container orchestration (ACI, AKS) uses this
# 30s start period: allow time for component loading on cold start
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["python", "main.py"]
