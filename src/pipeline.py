"""Pipeline orchestrator — wires loader → splitter → embedder → store."""

from dataclasses import dataclass, field
from pathlib import Path

from openai import APIError, RateLimitError

from config import EmbedderConfig, LoaderConfig, SplitterConfig
from src.embedder import Embedder
from src.loader import DocumentLoader
from src.splitter import TextSplitter
from src.store import VectorStore


@dataclass
class PipelineResult:
    """Result returned after a pipeline run.

    Attributes:
        chunks_stored: number of chunks successfully written to the store.
        errors: list of error messages encountered during the run.
    """

    chunks_stored: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """True when no errors were recorded."""
        return len(self.errors) == 0


class Pipeline:
    """End-to-end RAG ingestion pipeline.

    Args:
        collection_name: Chroma collection to write into.
        persist_directory: directory where Chroma persists data.
        loader_config: optional loader configuration.
        splitter_config: optional splitter configuration.
        embedder_config: optional embedder configuration.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./chroma_db",
        loader_config: LoaderConfig | None = None,
        splitter_config: SplitterConfig | None = None,
        embedder_config: EmbedderConfig | None = None,
    ) -> None:
        """Wire loader, splitter, embedder, and store into a single pipeline.

        Args:
            collection_name: Chroma collection to write into.
            persist_directory: directory where Chroma persists data.
            loader_config: optional loader configuration.
            splitter_config: optional splitter configuration.
            embedder_config: optional embedder configuration.
        """
        self._loader = DocumentLoader(loader_config)
        self._splitter = TextSplitter(splitter_config)
        self._embedder = Embedder(embedder_config)
        self._store = VectorStore(collection_name=collection_name, persist_directory=persist_directory)

    def run(self, input_path: str | Path) -> PipelineResult:
        """Ingest a single document through the full pipeline.

        Args:
            input_path: path to the document to ingest.

        Returns:
            PipelineResult with chunks_stored count and any error messages.
        """
        result = PipelineResult()

        try:
            documents = self._loader.load(input_path)
        except (FileNotFoundError, ValueError) as exc:
            result.errors.append(f"Load failed: {exc}")
            return result

        chunks = self._splitter.split(documents)

        texts = [chunk.page_content for chunk in chunks]
        try:
            embeddings = self._embedder.embed(texts)
        except (RateLimitError, APIError) as exc:
            result.errors.append(f"Embed failed: {exc}")
            return result

        try:
            self._store.add(chunks, embeddings)
        except ValueError as exc:
            result.errors.append(f"Store failed: {exc}")
            return result

        result.chunks_stored = len(chunks)
        return result
