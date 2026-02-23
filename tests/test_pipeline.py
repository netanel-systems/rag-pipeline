"""Tests for src/pipeline.py — end-to-end orchestration with PipelineResult."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from openai import RateLimitError

from src.pipeline import Pipeline, PipelineResult


def _make_doc(text: str) -> Document:
    """Return a minimal LangChain Document for testing."""
    return Document(page_content=text, metadata={"source": "stub"})


class TestPipeline:
    """Integration-style tests for the Pipeline orchestrator."""

    def test_load_failure_returns_error_result(self, tmp_path: Path) -> None:
        """Returns an error result when the loader raises FileNotFoundError."""
        pipeline = Pipeline(persist_directory=str(tmp_path))
        result = pipeline.run(tmp_path / "nonexistent.txt")
        assert not result.success
        assert any("Load failed" in e for e in result.errors)

    def test_successful_run_returns_chunks_stored(self, tmp_path: Path) -> None:
        """Returns success=True and correct chunk count on the happy path."""
        docs = [_make_doc("Hello world."), _make_doc("Second sentence.")]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]

        with (
            patch("src.pipeline.DocumentLoader") as MockLoader,
            patch("src.pipeline.TextSplitter") as MockSplitter,
            patch("src.pipeline.Embedder") as MockEmbedder,
            patch("src.pipeline.VectorStore") as MockStore,
        ):
            MockLoader.return_value.load.return_value = docs
            MockSplitter.return_value.split.return_value = docs
            MockEmbedder.return_value.embed.return_value = embeddings
            MockStore.return_value.add.return_value = None

            pipeline = Pipeline(persist_directory=str(tmp_path))
            result = pipeline.run(tmp_path / "fake.txt")

        assert result.success
        assert result.chunks_stored == 2

    def test_embed_failure_returns_error_result(self, tmp_path: Path) -> None:
        """Returns an error result when the embedder raises RateLimitError."""
        docs = [_make_doc("some text")]

        with (
            patch("src.pipeline.DocumentLoader") as MockLoader,
            patch("src.pipeline.TextSplitter") as MockSplitter,
            patch("src.pipeline.Embedder") as MockEmbedder,
            patch("src.pipeline.VectorStore"),
        ):
            MockLoader.return_value.load.return_value = docs
            MockSplitter.return_value.split.return_value = docs
            MockEmbedder.return_value.embed.side_effect = RateLimitError(
                "rate limit", response=MagicMock(status_code=429), body={}
            )

            pipeline = Pipeline(persist_directory=str(tmp_path))
            result = pipeline.run(tmp_path / "fake.txt")

        assert not result.success
        assert any("Embed failed" in e for e in result.errors)

    def test_empty_document_list_returns_success_with_zero_chunks(self, tmp_path: Path) -> None:
        """Returns success=True and chunks_stored=0 when loader/splitter yield no documents."""
        with (
            patch("src.pipeline.DocumentLoader") as MockLoader,
            patch("src.pipeline.TextSplitter") as MockSplitter,
            patch("src.pipeline.Embedder") as MockEmbedder,
            patch("src.pipeline.VectorStore"),
        ):
            MockLoader.return_value.load.return_value = []
            MockSplitter.return_value.split.return_value = []
            MockEmbedder.return_value.embed.return_value = []

            pipeline = Pipeline(persist_directory=str(tmp_path))
            result = pipeline.run(tmp_path / "empty.txt")

        assert result.success
        assert result.chunks_stored == 0
