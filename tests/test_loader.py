"""Tests for src/loader.py — document loading with extension routing."""

from pathlib import Path

import pytest
from pytest import MonkeyPatch

from config import LoaderConfig
from src.loader import DocumentLoader


class TestDocumentLoader:
    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load(tmp_path / "nonexistent.txt")

    def test_raises_on_unsupported_extension(self, tmp_path: Path) -> None:
        doc = tmp_path / "file.docx"
        doc.write_text("content")
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file extension"):
            loader.load(doc)

    def test_loads_txt_file(self, tmp_path: Path) -> None:
        doc = tmp_path / "sample.txt"
        doc.write_text("Hello world from TXT.")
        loader = DocumentLoader()
        documents = loader.load(doc)
        assert len(documents) >= 1
        assert "Hello world" in documents[0].page_content

    def test_loads_md_file(self, tmp_path: Path) -> None:
        doc = tmp_path / "sample.md"
        doc.write_text("# Title\n\nSome markdown content.")
        loader = DocumentLoader()
        documents = loader.load(doc)
        assert len(documents) >= 1
        assert "markdown content" in documents[0].page_content

    def test_custom_extensions_respected(self, tmp_path: Path) -> None:
        doc = tmp_path / "file.txt"
        doc.write_text("allowed")
        cfg = LoaderConfig(supported_extensions=(".md",))
        loader = DocumentLoader(config=cfg)
        with pytest.raises(ValueError, match="Unsupported file extension"):
            loader.load(doc)

    def test_loads_pdf_file(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        """PDF loading delegates to PyPDFLoader — stub it to avoid binary fixture."""
        from langchain_core.documents import Document

        stub_doc = Document(page_content="PDF content", metadata={"page": 0})

        class StubPyPDFLoader:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def load(self) -> list[Document]:
                return [stub_doc]

        monkeypatch.setattr("src.loader.PyPDFLoader", StubPyPDFLoader)

        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4 stub")
        loader = DocumentLoader()
        documents = loader.load(pdf)
        assert documents[0].page_content == "PDF content"
