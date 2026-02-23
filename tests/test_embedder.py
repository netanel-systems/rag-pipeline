"""Tests for src/embedder.py — OpenAI embedding with exponential backoff."""

from unittest.mock import MagicMock

import pytest
from openai import APIError, RateLimitError

from config import EmbedderConfig
from src.embedder import Embedder


def _make_response(vectors: list[list[float]]) -> MagicMock:
    """Build a mock OpenAI embeddings response."""
    response = MagicMock()
    response.data = [MagicMock(embedding=v) for v in vectors]
    return response


class TestEmbedder:
    def test_returns_embeddings_on_success(self) -> None:
        client = MagicMock()
        expected = [[0.1, 0.2], [0.3, 0.4]]
        client.embeddings.create.return_value = _make_response(expected)

        embedder = Embedder(client=client)
        result = embedder.embed(["text a", "text b"])
        assert result == expected

    def test_retries_on_rate_limit_then_succeeds(self) -> None:
        client = MagicMock()
        expected = [[0.5, 0.6]]
        mock_request = MagicMock()
        client.embeddings.create.side_effect = [
            RateLimitError("rate limit", response=MagicMock(status_code=429), body={}),
            _make_response(expected),
        ]

        cfg = EmbedderConfig(max_retries=3, retry_base_delay=0.0)
        embedder = Embedder(config=cfg, client=client)
        result = embedder.embed(["text"])
        assert result == expected
        assert client.embeddings.create.call_count == 2

    def test_raises_after_max_retries_exhausted(self) -> None:
        client = MagicMock()
        client.embeddings.create.side_effect = RateLimitError(
            "persistent", response=MagicMock(status_code=429), body={}
        )

        cfg = EmbedderConfig(max_retries=2, retry_base_delay=0.0)
        embedder = Embedder(config=cfg, client=client)
        with pytest.raises(RateLimitError):
            embedder.embed(["text"])
        assert client.embeddings.create.call_count == 2

    def test_uses_configured_model(self) -> None:
        client = MagicMock()
        client.embeddings.create.return_value = _make_response([[0.0]])

        cfg = EmbedderConfig(model="text-embedding-ada-002")
        embedder = Embedder(config=cfg, client=client)
        embedder.embed(["hello"])
        call_kwargs = client.embeddings.create.call_args
        assert call_kwargs.kwargs["model"] == "text-embedding-ada-002"
