"""Tests for src/splitter.py — chunking and chunk_index metadata injection."""

from langchain_core.documents import Document

from config import SplitterConfig
from src.splitter import TextSplitter


class TestTextSplitter:
    def _make_doc(self, content: str) -> Document:
        return Document(page_content=content, metadata={"source": "test"})

    def test_splits_long_text_into_multiple_chunks(self) -> None:
        cfg = SplitterConfig(chunk_size=50, chunk_overlap=5)
        splitter = TextSplitter(config=cfg)
        doc = self._make_doc("word " * 100)  # 500 chars
        chunks = splitter.split([doc])
        assert len(chunks) > 1

    def test_chunk_index_is_sequential(self) -> None:
        cfg = SplitterConfig(chunk_size=50, chunk_overlap=5)
        splitter = TextSplitter(config=cfg)
        doc = self._make_doc("word " * 100)
        chunks = splitter.split([doc])
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_original_metadata_preserved(self) -> None:
        splitter = TextSplitter()
        doc = self._make_doc("short text")
        chunks = splitter.split([doc])
        assert all(c.metadata.get("source") == "test" for c in chunks)

    def test_empty_documents_returns_empty(self) -> None:
        splitter = TextSplitter()
        result = splitter.split([])
        assert result == []
