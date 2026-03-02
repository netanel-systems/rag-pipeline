"""
api.py — FastAPI REST interface.

Endpoints:
  POST /query   — Ask a question, get an answer with sources
  GET  /health  — Liveness check (returns immediately)
  POST /ingest  — Trigger incremental ingestion (admin endpoint)

Startup: all heavy components (ChromaDB, BM25 index, cross-encoder) are loaded
once when the server starts. Each request reuses them — no per-request cold start.

Why lifespan instead of @app.on_event("startup")?
  FastAPI deprecated @app.on_event in 0.93. Lifespan context managers are the
  correct pattern as of FastAPI 0.93+. The @asynccontextmanager pattern yields
  once (startup), then runs cleanup after yield (shutdown).
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

import agent as agent_module
import guardrails
import ingest
import retrieval

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared state — loaded once at startup, reused for every request
# ---------------------------------------------------------------------------

_components: dict = {}


def _get_components() -> dict:
    """Return the shared retrieval components. Raises if not initialised."""
    if not _components:
        raise RuntimeError(
            "Server components not initialised. "
            "This should not happen if the server started correctly."
        )
    return _components


# ---------------------------------------------------------------------------
# Lifespan — startup and shutdown
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all heavy components at startup, release at shutdown.

    Startup order matters:
      1. Embeddings — needed by vectorstore
      2. Vectorstore — needed by BM25 retriever
      3. BM25 retriever — loads all chunks from ChromaDB into memory
      4. Reranker — downloads model on first use, cached thereafter
      5. LLM — Azure OpenAI chat client for HyDE generation
      6. Agent — compiled LangGraph graph

    All of these are loaded once and shared across all requests.
    """
    logger.info("Starting up — loading retrieval components...")
    start = time.time()

    embeddings = retrieval.build_embeddings()
    vectorstore = retrieval.build_vectorstore(embeddings)
    bm25_retriever = retrieval.build_bm25_retriever(vectorstore)
    reranker = retrieval.build_reranker()
    llm = retrieval.build_llm()
    compiled_agent = agent_module.build_agent(
        bm25_retriever, vectorstore, reranker, llm, embeddings
    )

    _components.update({
        "embeddings": embeddings,
        "vectorstore": vectorstore,
        "bm25_retriever": bm25_retriever,
        "reranker": reranker,
        "llm": llm,
        "agent": compiled_agent,
    })

    elapsed = time.time() - start
    logger.info(f"All components loaded in {elapsed:.1f}s — server ready")

    yield  # Server is running

    # Shutdown — nothing to clean up (ChromaDB and cross-encoder release on process exit)
    logger.info("Shutting down")
    _components.clear()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


app = FastAPI(
    title="DuPont Protection Solutions RAG",
    description=(
        "Production RAG pipeline for querying DuPont technical document corpus. "
        "Hybrid BM25 + vector search, cross-encoder re-ranking, LangGraph ReAct agent."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="The research question to answer from the document corpus.",
        examples=["What are the mechanical properties of Kevlar at elevated temperatures?"],
    )
    session_id: Optional[str] = Field(
        None,
        description="Optional session ID for conversation tracking (future multi-turn support).",
    )


class QueryResponse(BaseModel):
    answer: str = Field(..., description="The agent's answer with source citations.")
    sources: list[str] = Field(..., description="Document filenames used to construct the answer.")
    chunks_retrieved: int = Field(..., description="Number of chunks passed to the agent.")
    agent_iterations: int = Field(..., description="Number of reasoning iterations the agent took.")
    latency_ms: int = Field(..., description="Total request latency in milliseconds.")
    session_id: Optional[str] = Field(None, description="Echo of the session ID if provided.")


class HealthResponse(BaseModel):
    status: str
    components_loaded: bool
    message: str


class IngestResponse(BaseModel):
    status: str
    new: int
    changed: int
    deleted: int
    unchanged: int
    chunks_stored: int
    elapsed_s: float


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question against the document corpus",
)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Full RAG pipeline:
      1. Validate input (guardrails)
      2. Run LangGraph agent (HyDE → hybrid retrieval → cross-encoder → LLM answer)
      3. Validate output (guardrails)
      4. Return answer with citations

    Rate limiting, authentication, and request logging are handled at the
    infrastructure layer (Azure API Management or NGINX) — not here.
    """
    start = time.time()
    components = _get_components()

    # Input guardrail
    try:
        clean_question = guardrails.guard(request.question)
    except guardrails.InputValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )

    # Run agent
    try:
        result = agent_module.ask(clean_question, components["agent"])
    except Exception as e:
        logger.error(f"Agent error for question '{clean_question[:80]}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing your question. Please try again.",
        )

    answer = result["answer"]

    # Output guardrail
    try:
        clean_answer = guardrails.guard_output(answer)
    except guardrails.OutputValidationError as e:
        logger.error(f"Output validation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The agent could not produce a valid answer. Please rephrase your question.",
        )

    # Extract sources from the answer (the agent includes citations inline)
    # In production: parse structured output from the agent instead
    sources = _extract_sources(result["messages"])
    chunks_retrieved = len(sources) if sources else 0

    latency_ms = int((time.time() - start) * 1000)
    logger.info(
        f"Query completed | latency={latency_ms}ms | "
        f"iterations={result['iterations']} | sources={len(sources)}"
    )

    return QueryResponse(
        answer=clean_answer,
        sources=sources,
        chunks_retrieved=chunks_retrieved,
        agent_iterations=result["iterations"],
        latency_ms=latency_ms,
        session_id=request.session_id,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check",
)
async def health() -> HealthResponse:
    """
    Returns immediately with component status.
    Used by load balancers and container orchestration for health checks.
    Does NOT perform a test retrieval — that would add latency to every health check.
    """
    loaded = bool(_components)
    return HealthResponse(
        status="ok" if loaded else "degraded",
        components_loaded=loaded,
        message="All retrieval components loaded and ready." if loaded else "Components not yet loaded.",
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Trigger incremental document ingestion (admin)",
)
async def trigger_ingest() -> IngestResponse:
    """
    Run the incremental ingestion pipeline.

    Only processes new, changed, or deleted documents.
    In production: restrict this endpoint to admin roles via Azure AD auth.

    Note: ingestion is synchronous and can take several minutes for large batches.
    For production: run as a background task or Azure Function triggered by cron.
    """
    logger.info("Ingestion triggered via API")
    try:
        result = ingest.run_ingestion()
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )

    return IngestResponse(
        status="ok",
        new=result.get("new", 0),
        changed=result.get("changed", 0),
        deleted=result.get("deleted", 0),
        unchanged=result.get("unchanged", 0),
        chunks_stored=result.get("chunks_stored", 0),
        elapsed_s=result.get("elapsed_s", 0.0),
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _extract_sources(messages: list) -> list[str]:
    """
    Extract unique source filenames from the agent's messages.

    The agent formats sources as "[Source N: filename.pdf, page X]".
    This parser extracts the filenames and deduplicates them.

    In production: use structured output from the agent (Pydantic model)
    instead of parsing message text.
    """
    import re
    sources = []
    seen = set()
    pattern = re.compile(r"\[Source \d+:\s*([^,\]]+)")

    for message in messages:
        if hasattr(message, "content") and message.content:
            for match in pattern.finditer(str(message.content)):
                source = match.group(1).strip()
                if source not in seen:
                    seen.add(source)
                    sources.append(source)

    return sources
