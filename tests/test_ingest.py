"""
test_ingest.py — Unit tests for the ingestion pipeline.

Tests the pure logic functions — no Azure API calls, no file I/O.
All external dependencies are mocked.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import ingest


# ---------------------------------------------------------------------------
# compute_md5
# ---------------------------------------------------------------------------

def test_compute_md5_returns_hex_string(tmp_path):
    f = tmp_path / "test.pdf"
    f.write_bytes(b"hello world")
    result = ingest.compute_md5(f)
    assert isinstance(result, str)
    assert len(result) == 32  # MD5 hex = 32 chars


def test_compute_md5_same_content_same_hash(tmp_path):
    f1 = tmp_path / "a.pdf"
    f2 = tmp_path / "b.pdf"
    f1.write_bytes(b"same content")
    f2.write_bytes(b"same content")
    assert ingest.compute_md5(f1) == ingest.compute_md5(f2)


def test_compute_md5_different_content_different_hash(tmp_path):
    f1 = tmp_path / "a.pdf"
    f2 = tmp_path / "b.pdf"
    f1.write_bytes(b"content A")
    f2.write_bytes(b"content B")
    assert ingest.compute_md5(f1) != ingest.compute_md5(f2)


# ---------------------------------------------------------------------------
# load_stored_hashes / save_hashes
# ---------------------------------------------------------------------------

def test_load_stored_hashes_returns_empty_on_first_run(tmp_path):
    with patch("ingest.HASHES_FILE", tmp_path / "hashes.json"):
        result = ingest.load_stored_hashes()
    assert result == {}


def test_save_and_load_hashes_roundtrip(tmp_path):
    hashes_file = tmp_path / "hashes.json"
    data = {"doc/a.pdf": {"hash": "abc123", "ingested_at": "2024-01-01"}}

    with patch("ingest.HASHES_FILE", hashes_file), \
         patch("ingest.config") as mock_config:
        mock_config.CHROMA_PATH = tmp_path
        ingest.save_hashes(data)
        loaded = ingest.load_stored_hashes()

    assert loaded == data


# ---------------------------------------------------------------------------
# classify_changes
# ---------------------------------------------------------------------------

def test_classify_new_document():
    current = {"a.pdf": "hash1"}
    stored = {}
    new, changed, deleted, unchanged = ingest.classify_changes(current, stored)
    assert "a.pdf" in new
    assert changed == []
    assert deleted == []
    assert unchanged == []


def test_classify_unchanged_document():
    current = {"a.pdf": "hash1"}
    stored = {"a.pdf": {"hash": "hash1"}}
    new, changed, deleted, unchanged = ingest.classify_changes(current, stored)
    assert new == []
    assert changed == []
    assert deleted == []
    assert "a.pdf" in unchanged


def test_classify_changed_document():
    current = {"a.pdf": "hash_new"}
    stored = {"a.pdf": {"hash": "hash_old"}}
    new, changed, deleted, unchanged = ingest.classify_changes(current, stored)
    assert new == []
    assert "a.pdf" in changed
    assert deleted == []
    assert unchanged == []


def test_classify_deleted_document():
    current = {}
    stored = {"a.pdf": {"hash": "hash1"}}
    new, changed, deleted, unchanged = ingest.classify_changes(current, stored)
    assert new == []
    assert changed == []
    assert "a.pdf" in deleted
    assert unchanged == []


def test_classify_mixed():
    current = {
        "new.pdf": "hash_new",
        "changed.pdf": "hash_changed_new",
        "same.pdf": "hash_same",
    }
    stored = {
        "changed.pdf": {"hash": "hash_changed_old"},
        "same.pdf": {"hash": "hash_same"},
        "deleted.pdf": {"hash": "hash_deleted"},
    }
    new, changed, deleted, unchanged = ingest.classify_changes(current, stored)
    assert "new.pdf" in new
    assert "changed.pdf" in changed
    assert "deleted.pdf" in deleted
    assert "same.pdf" in unchanged


# ---------------------------------------------------------------------------
# _count_tokens
# ---------------------------------------------------------------------------

def test_count_tokens_returns_int():
    result = ingest._count_tokens("hello world")
    assert isinstance(result, int)
    assert result > 0


def test_count_tokens_empty_string():
    result = ingest._count_tokens("")
    assert result == 0


def test_count_tokens_special_tokens_no_crash():
    # disallowed_special=() prevents crash on PDFs with <|endoftext|>
    result = ingest._count_tokens("some text <|endoftext|> more text")
    assert isinstance(result, int)
    assert result > 0
