"""OpenAI embedder — embeds text with exponential backoff on retries."""

import time

from openai import OpenAI, RateLimitError, APIError

from config import EmbedderConfig


class Embedder:
    """Wraps the OpenAI embeddings API with retry logic.

    Retries on ``RateLimitError`` and ``APIError`` using exponential backoff.
    Raises the last exception if all retries are exhausted.
    """

    def __init__(self, config: EmbedderConfig | None = None, client: OpenAI | None = None) -> None:
        """Initialise the embedder with config and an optional pre-built OpenAI client."""
        self._config = config or EmbedderConfig()
        self._client = client or OpenAI()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings into vectors.

        Args:
            texts: list of text strings to embed.

        Returns:
            List of embedding vectors (one per input text).

        Raises:
            RateLimitError | APIError: if all retries are exhausted.
        """
        last_exc: Exception | None = None
        for attempt in range(self._config.max_retries):
            try:
                response = self._client.embeddings.create(
                    model=self._config.model,
                    input=texts,
                )
                return [item.embedding for item in response.data]
            except (RateLimitError, APIError) as exc:
                last_exc = exc
                delay = self._config.retry_base_delay * (2 ** attempt)
                time.sleep(delay)

        raise last_exc  # type: ignore[misc]
