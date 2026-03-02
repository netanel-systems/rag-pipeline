"""
conftest.py — Shared test fixtures and environment setup.

Sets required environment variables so config.py doesn't raise
EnvironmentError during test collection.

All values are fake — no real API calls are made in unit tests.
"""

import os
import pytest


@pytest.fixture(autouse=True)
def set_test_env(monkeypatch):
    """Inject fake env vars for all tests. Prevents config.py from raising."""
    env_vars = {
        "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com/",
        "AZURE_OPENAI_API_KEY": "test-key-00000000000000000000000000000000",
        "AZURE_OPENAI_API_VERSION": "2024-02-01",
        "AZURE_OPENAI_DEPLOYMENT": "gpt-4o-mini",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-small",
        "CHROMA_PATH": "/tmp/test_chroma_db",
        "DATA_PATH": "/tmp/test_data",
    }
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
