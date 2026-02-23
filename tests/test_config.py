"""Tests for config.py — frozen dataclasses + __post_init__ validation."""

import pytest

from config import EmbedderConfig, LoaderConfig, SplitterConfig


class TestLoaderConfig:
    def test_defaults(self) -> None:
        cfg = LoaderConfig()
        assert cfg.supported_extensions == (".pdf", ".txt", ".md")

    def test_immutable(self) -> None:
        cfg = LoaderConfig()
        with pytest.raises(Exception):
            cfg.supported_extensions = (".pdf",)  # type: ignore[misc]


class TestSplitterConfig:
    def test_defaults(self) -> None:
        cfg = SplitterConfig()
        assert cfg.chunk_size == 1000
        assert cfg.chunk_overlap == 200

    def test_overlap_must_be_less_than_chunk_size(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            SplitterConfig(chunk_size=100, chunk_overlap=100)

    def test_valid_custom_values(self) -> None:
        cfg = SplitterConfig(chunk_size=500, chunk_overlap=50)
        assert cfg.chunk_size == 500
        assert cfg.chunk_overlap == 50


class TestEmbedderConfig:
    def test_defaults(self) -> None:
        cfg = EmbedderConfig()
        assert cfg.model == "text-embedding-3-small"
        assert cfg.max_retries == 3
        assert cfg.retry_base_delay == 1.0
