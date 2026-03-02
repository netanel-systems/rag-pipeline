"""
config.py — Single source of truth for all settings.

Every other module imports from here.
No other file reads .env directly.

Local dev:  variables come from .env (loaded by python-dotenv)
Staging:    variables injected by CI/CD pipeline
Prod:       variables provided by Azure Managed Identity

config.py stays identical in all three environments.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if it exists (local dev only — no-op in staging/prod)
load_dotenv()


def _require(name: str) -> str:
    """Read an env var. Fail immediately if missing — no silent defaults."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{name}' is not set. "
            "Check your .env file (local) or CI/CD config (staging/prod)."
        )
    return value


# --- Azure OpenAI ---
AZURE_OPENAI_ENDPOINT: str = _require("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY: str = _require("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION: str = _require("AZURE_OPENAI_API_VERSION")

# LLM deployment (generation)
AZURE_OPENAI_DEPLOYMENT: str = _require("AZURE_OPENAI_DEPLOYMENT")

# Embedding deployment (text-embedding-3-small)
AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = _require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

# --- Storage paths ---
CHROMA_PATH: Path = Path(_require("CHROMA_PATH"))
DATA_PATH: Path = Path(_require("DATA_PATH"))

# --- Ingestion settings ---
# Batch size: how many chunks sent to Azure OpenAI in one embedding call.
# 1 chunk/call (naive) = 10 hours for 2,000 docs.
# 100 chunks/call (batch) = 30 minutes. Same API cost, 20x faster.
# DEV: set to 2 so batching is visible during local testing (3 PDFs = very few chunks).
# PROD: set back to 100.
EMBEDDING_BATCH_SIZE: int = 2

# Chunking: 512 tokens with 50-token overlap.
# 512 = enough context for a paragraph, small enough for precision.
# 50-token overlap = sentences don't get cut at chunk boundaries.
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 50

# --- Retrieval settings ---
# How many chunks to pull from each retriever before re-ranking.
# BM25 returns top-k keyword matches.
# Vector search returns top-k semantic matches.
# Cross-encoder re-ranks the combined set → returns final top-k.
BM25_TOP_K: int = 10
VECTOR_TOP_K: int = 10
RERANK_TOP_K: int = 5   # Final chunks sent to the LLM

# EnsembleRetriever weights: [BM25, vector]
# 0.5 / 0.5 = equal weight. Tuned after RAGAS evaluation.
ENSEMBLE_WEIGHTS: list[float] = [0.5, 0.5]

# --- ChromaDB collection ---
# All Protection Solutions Division documents in one collection.
# v1: single-division system — no per-query metadata filtering needed.
# v2 roadmap: multiple collections, one per division.
CHROMA_COLLECTION_NAME: str = "dupont_protection_solutions"
