"""Pipeline configuration — three frozen dataclasses, validated on construction."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LoaderConfig:
    """Configuration for the document loader."""

    supported_extensions: tuple[str, ...] = (".pdf", ".txt", ".md")


@dataclass(frozen=True)
class SplitterConfig:
    """Configuration for the text splitter."""

    chunk_size: int = 1000
    chunk_overlap: int = 200

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )


@dataclass(frozen=True)
class EmbedderConfig:
    """Configuration for the OpenAI embedder."""

    model: str = "text-embedding-3-small"
    max_retries: int = 3
    retry_base_delay: float = 1.0
