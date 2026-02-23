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
        """Validate chunk_size and chunk_overlap constraints."""
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {self.chunk_overlap}")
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

    def __post_init__(self) -> None:
        """Validate that max_retries is at least 1."""
        if self.max_retries < 1:
            raise ValueError(f"max_retries must be at least 1, got {self.max_retries}")
