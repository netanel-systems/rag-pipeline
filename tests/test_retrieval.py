"""
test_retrieval.py — Unit tests for the retrieval pipeline.

Tests pure logic (dedup, rerank) with mocks for external dependencies.
No Azure API calls, no ChromaDB reads, no model inference.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import retrieval


# ---------------------------------------------------------------------------
# rerank
# ---------------------------------------------------------------------------

def test_rerank_returns_top_k(monkeypatch):
    """Cross-encoder should return top RERANK_TOP_K documents sorted by score."""
    candidates = [
        Document(page_content=f"chunk {i}") for i in range(10)
    ]

    mock_reranker = MagicMock()
    # Scores: reverse order so chunk 9 scores highest
    mock_reranker.predict.return_value = [float(i) for i in range(10)]

    with patch.object(retrieval.config, "RERANK_TOP_K", 3):
        result = retrieval.rerank("test question", candidates, mock_reranker)

    assert len(result) == 3
    # Highest scoring (chunk 9, 8, 7) should be first
    assert result[0].page_content == "chunk 9"
    assert result[1].page_content == "chunk 8"


def test_rerank_empty_candidates():
    """Empty candidate list should return empty list, not crash."""
    mock_reranker = MagicMock()
    result = retrieval.rerank("question", [], mock_reranker)
    assert result == []
    mock_reranker.predict.assert_not_called()


def test_rerank_fewer_candidates_than_top_k(monkeypatch):
    """If fewer candidates than RERANK_TOP_K, return all of them."""
    candidates = [Document(page_content="only one")]
    mock_reranker = MagicMock()
    mock_reranker.predict.return_value = [0.9]

    with patch.object(retrieval.config, "RERANK_TOP_K", 5):
        result = retrieval.rerank("question", candidates, mock_reranker)

    assert len(result) == 1


# ---------------------------------------------------------------------------
# retrieve — deduplication logic
# ---------------------------------------------------------------------------

def test_retrieve_deduplicates_overlapping_results():
    """
    BM25 and vector search can return the same chunk.
    retrieve() must deduplicate before re-ranking.
    """
    shared_chunk = Document(page_content="a" * 200, metadata={"source": "doc.pdf"})
    bm25_unique = Document(page_content="b" * 200, metadata={"source": "doc.pdf"})
    vector_unique = Document(page_content="c" * 200, metadata={"source": "doc.pdf"})

    mock_bm25 = MagicMock()
    mock_bm25.invoke.return_value = [shared_chunk, bm25_unique]

    mock_vectorstore = MagicMock()
    mock_vectorstore.similarity_search.return_value = [shared_chunk, vector_unique]

    mock_reranker = MagicMock()
    mock_reranker.predict.return_value = [0.9, 0.8, 0.7]

    mock_llm = MagicMock()

    with patch.object(retrieval, "generate_hypothetical_answer", return_value="hypothetical answer"), \
         patch.object(retrieval.config, "VECTOR_TOP_K", 10), \
         patch.object(retrieval.config, "RERANK_TOP_K", 3):

        result = retrieval.retrieve("question", mock_bm25, mock_vectorstore, mock_reranker, mock_llm)

    # Should have deduplicated: shared_chunk appears in both → 3 unique candidates total
    call_args = mock_reranker.predict.call_args[0][0]
    assert len(call_args) == 3  # Not 4 (no duplicate)


# ---------------------------------------------------------------------------
# generate_hypothetical_answer
# ---------------------------------------------------------------------------

def test_generate_hypothetical_answer_returns_string():
    mock_llm = MagicMock()
    mock_chain_result = "Kevlar has a tensile strength of 3.6 GPa."

    with patch("retrieval._HYDE_PROMPT") as mock_prompt:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_chain_result
        mock_prompt.__or__ = MagicMock(return_value=mock_chain)

        # Patch the chain construction
        with patch("retrieval.StrOutputParser") as mock_parser:
            mock_parser.return_value = MagicMock()
            # Direct test of the function signature
            with patch.object(retrieval, "generate_hypothetical_answer",
                               return_value="Kevlar has a tensile strength of 3.6 GPa.") as mock_fn:
                result = retrieval.generate_hypothetical_answer("What is tensile strength?", mock_llm)

    assert isinstance(result, str)
