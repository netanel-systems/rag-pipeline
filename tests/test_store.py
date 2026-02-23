"""Tests for src/store.py — Chroma persistence and length-mismatch guard."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.store import VectorStore


def _make_doc(text: str, idx: int = 0) -> Document:
    return Document(page_content=text, metadata={"chunk_index": idx})


class TestVectorStore:
    def test_raises_on_length_mismatch(self, tmp_path: Path) -> None:
        store = VectorStore(collection_name="test", persist_directory=str(tmp_path))
        docs = [_make_doc("a"), _make_doc("b")]
        embeddings = [[0.1, 0.2]]  # one fewer than docs
        with pytest.raises(ValueError, match="Length mismatch"):
            store.add(docs, embeddings)

    def test_add_single_document(self, tmp_path: Path) -> None:
        store = VectorStore(collection_name="test", persist_directory=str(tmp_path))
        doc = _make_doc("hello world", idx=0)
        store.add([doc], [[0.1, 0.2, 0.3]])
        assert store.count == 1

    def test_add_multiple_documents(self, tmp_path: Path) -> None:
        store = VectorStore(collection_name="test", persist_directory=str(tmp_path))
        docs = [_make_doc(f"chunk {i}", idx=i) for i in range(3)]
        embeddings = [[float(i), float(i + 1)] for i in range(3)]
        store.add(docs, embeddings)
        assert store.count == 3

    def test_empty_add_is_noop(self, tmp_path: Path) -> None:
        store = VectorStore(collection_name="test", persist_directory=str(tmp_path))
        store.add([], [])
        assert store.count == 0
