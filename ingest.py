"""
ingest.py — Document ingestion pipeline.

Reads PDFs from data/, chunks them, embeds in batches of 100, stores in ChromaDB.
On subsequent runs: only re-processes new or changed documents (MD5 comparison).

Three-pass logic:
  Pass 1: Scan data/ → compute current file hashes
  Pass 2: Compare against stored hashes → classify into buckets
  Pass 3: Delete changed+deleted, embed new+changed

Why this matters:
  Naive approach: embed every document every run → 10 hours for 2,000 docs.
  This approach: only embed what changed → 2 minutes for a 15-doc weekly update.
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Hashes persist between runs — this is what makes incremental ingestion possible.
# Stored in chroma_db/ so it lives alongside the vector data it describes.
HASHES_FILE = config.CHROMA_PATH / "hashes.json"

# Tokenizer for accurate chunk sizing.
# cl100k_base = the encoding used by GPT-4, GPT-4o, and text-embedding-3-small.
# Using character count (len) would give ~20% larger chunks than intended.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

# Supported file types → loader class.
# The system is built for PDF (primary corpus) but accepts all common document formats.
# In practice: ingest whatever format researchers produce.
# .doc (old binary Word) uses Docx2txtLoader — works for most .doc files,
# but complex formatting may be lost. Recommend converting to .docx for best results.
SUPPORTED_EXTENSIONS: dict[str, type] = {
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc":  Docx2txtLoader,   # best-effort; complex .doc files → convert to .docx
    ".txt":  TextLoader,
}


def _get_loader(filepath: Path):
    """Return the correct LangChain loader for this file extension."""
    ext = filepath.suffix.lower()
    loader_class = SUPPORTED_EXTENSIONS.get(ext)
    if loader_class is None:
        raise ValueError(
            f"Unsupported file type: '{ext}' ({filepath.name})\n"
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS.keys())}"
        )
    return loader_class(str(filepath))


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken. Used as the length function for chunking."""
    return len(_TOKENIZER.encode(text, disallowed_special=()))


# ---------------------------------------------------------------------------
# Hash utilities
# ---------------------------------------------------------------------------


def compute_md5(filepath: Path) -> str:
    """
    Compute MD5 hash of file content.

    Reads in 64KB blocks — handles large PDFs without loading them fully into memory.
    We hash content, not filename. Filenames change; content is the truth.
    """
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65_536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_stored_hashes() -> dict:
    """Load previously stored file hashes from disk. Returns {} on first run."""
    if not HASHES_FILE.exists():
        return {}
    with open(HASHES_FILE, "r") as f:
        return json.load(f)


def save_hashes(hashes: dict) -> None:
    """Persist updated file hashes to disk after successful ingestion."""
    config.CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    with open(HASHES_FILE, "w") as f:
        json.dump(hashes, f, indent=2)


# ---------------------------------------------------------------------------
# Document scanning and classification
# ---------------------------------------------------------------------------


def scan_documents(data_path: Path) -> dict[str, str]:
    """
    Walk data_path recursively, find all PDFs, compute MD5 for each.

    Returns: {relative_path_str: md5_hash}

    Using relative paths (not absolute) keeps hashes consistent:
    - Local: /home/user/project/data/specs/product.pdf → specs/product.pdf
    - Production: /mnt/fileshare/data/specs/product.pdf → specs/product.pdf
    Same hash file works in both environments.
    """
    all_files: list[Path] = []
    for ext in SUPPORTED_EXTENSIONS:
        all_files.extend(data_path.rglob(f"*{ext}"))
    all_files = sorted(all_files)

    logger.info(f"Found {len(all_files)} document(s) in {data_path} {list(SUPPORTED_EXTENSIONS.keys())}")

    current: dict[str, str] = {}
    for filepath in all_files:
        relative = str(filepath.relative_to(data_path))
        current[relative] = compute_md5(filepath)
    return current


def classify_changes(
    current: dict[str, str],
    stored: dict,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Classify documents into four buckets by comparing current vs stored hashes.

    Returns: (new, changed, deleted, unchanged)

    - new:       in current, not in stored → never been ingested
    - changed:   in both, but hashes differ → file was updated
    - deleted:   in stored, not in current → file was removed
    - unchanged: in both, hashes match → skip entirely
    """
    new: list[str] = []
    changed: list[str] = []
    deleted: list[str] = []
    unchanged: list[str] = []

    for path, current_hash in current.items():
        if path not in stored:
            new.append(path)
        elif stored[path]["hash"] != current_hash:
            changed.append(path)
        else:
            unchanged.append(path)

    for path in stored:
        if path not in current:
            deleted.append(path)

    return new, changed, deleted, unchanged


# ---------------------------------------------------------------------------
# Document loading and chunking
# ---------------------------------------------------------------------------


def load_and_chunk(filepath: Path) -> list:
    """
    Load a PDF and split into chunks.

    Chunk size: 512 tokens (measured by tiktoken, not character count).
    Overlap: 50 tokens — prevents concepts from being cut at chunk boundaries.

    Metadata stored per chunk:
      source      — relative path (used for deletion and citation in answers)
      page        — original PDF page number (populated by PyPDFLoader)
      chunk_index — position of this chunk within the document
      ingested_at — ISO timestamp for audit trail

    Returns list of LangChain Document objects ready for embedding.
    """
    loader = _get_loader(filepath)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=_count_tokens,  # token-accurate sizing
    )
    chunks = splitter.split_documents(pages)

    # Normalise source to relative path — consistent across environments
    relative = str(filepath.relative_to(config.DATA_PATH))
    ingested_at = datetime.now(timezone.utc).isoformat()

    for i, chunk in enumerate(chunks):
        chunk.metadata["source"] = relative
        chunk.metadata["chunk_index"] = i
        chunk.metadata["ingested_at"] = ingested_at
        # page is already set by PyPDFLoader — we keep it

    return chunks


# ---------------------------------------------------------------------------
# ChromaDB operations
# ---------------------------------------------------------------------------


def delete_from_chromadb(collection, paths: list[str]) -> None:
    """
    Remove all chunks for the given document paths from ChromaDB.

    Uses metadata filter: delete where source == path.
    This removes every chunk that came from that document — regardless of how many.

    collection is the underlying chromadb.Collection (not the LangChain wrapper).
    """
    for path in paths:
        try:
            collection.delete(where={"source": path})
            logger.info(f"  Deleted: {path}")
        except Exception as e:
            logger.warning(f"  Could not delete {path}: {e}")


def embed_and_store(vectorstore: Chroma, chunks: list) -> int:
    """
    Embed chunks in batches and add to ChromaDB.

    BATCH OPTIMIZATION — this is the core of the 10h → 30min improvement:

    Naive:   1 chunk per API call  → 41,000 API calls for 41,000 chunks
    Batched: 100 chunks per call   → 410 API calls for 41,000 chunks

    The AzureOpenAIEmbeddings is configured with chunk_size=100 (in build_embeddings).
    That handles the Azure API batching.
    This loop sends work to add_documents() in batches to control memory usage.

    Returns: number of chunks stored.
    """
    batch_size = config.EMBEDDING_BATCH_SIZE
    total = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)
        total += len(batch)

    return total


# ---------------------------------------------------------------------------
# Infrastructure builders
# ---------------------------------------------------------------------------


def build_embeddings() -> AzureOpenAIEmbeddings:
    """
    Build the Azure OpenAI embeddings client.

    chunk_size=EMBEDDING_BATCH_SIZE controls how many texts are sent
    to the Azure OpenAI API in a single request.
    This is the API-level batching — distinct from the loop batching in embed_and_store.
    Both layers work together for maximum throughput.
    """
    return AzureOpenAIEmbeddings(
        azure_deployment=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        chunk_size=config.EMBEDDING_BATCH_SIZE,
    )


def build_vectorstore(embeddings: AzureOpenAIEmbeddings) -> Chroma:
    """
    Build (or open existing) ChromaDB vectorstore.

    persist_directory: ChromaDB writes to disk automatically.
    collection_name: all documents for this corpus in one collection.
    """
    return Chroma(
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_PATH),
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_ingestion() -> dict:
    """
    Main ingestion pipeline.

    Returns a summary dict with counts and elapsed time.
    """
    start = time.time()
    logger.info("Starting ingestion...")

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data directory not found: {config.DATA_PATH}\n"
            "Create it and add PDF files before running ingestion."
        )

    # Pass 1: Scan and hash all current PDFs
    current_hashes = scan_documents(config.DATA_PATH)
    if not current_hashes:
        logger.warning("No PDF files found in data directory. Nothing to ingest.")
        return {"new": 0, "changed": 0, "deleted": 0, "unchanged": 0, "elapsed_s": 0}

    # Pass 2: Compare against stored hashes
    stored_hashes = load_stored_hashes()
    new, changed, deleted, unchanged = classify_changes(current_hashes, stored_hashes)

    logger.info(
        f"New: {len(new)} | Changed: {len(changed)} | "
        f"Deleted: {len(deleted)} | Unchanged: {len(unchanged)}"
    )

    if not new and not changed and not deleted:
        logger.info("No changes detected. Ingestion skipped.")
        elapsed = time.time() - start
        return {
            "new": 0, "changed": 0, "deleted": 0,
            "unchanged": len(unchanged), "elapsed_s": round(elapsed, 1),
        }

    # Pass 3: Apply changes to ChromaDB
    embeddings = build_embeddings()
    vectorstore = build_vectorstore(embeddings)
    collection = vectorstore._collection  # underlying chromadb.Collection for deletes

    # Delete outdated chunks first — before embedding replacements
    to_delete = changed + deleted
    if to_delete:
        logger.info(f"Removing {len(to_delete)} outdated document(s) from index...")
        delete_from_chromadb(collection, to_delete)

    # Embed new and changed documents
    to_embed = new + changed
    total_chunks = 0
    failed: list[str] = []

    if to_embed:
        logger.info(f"Ingesting {len(to_embed)} document(s)...")

        for i, relative_path in enumerate(to_embed, 1):
            filepath = config.DATA_PATH / relative_path
            logger.info(f"  [{i}/{len(to_embed)}] {relative_path}")

            try:
                chunks = load_and_chunk(filepath)
                stored_count = embed_and_store(vectorstore, chunks)
                total_chunks += stored_count
                logger.info(f"    → {stored_count} chunks stored")
            except Exception as e:
                logger.error(f"    Failed: {e}")
                failed.append(relative_path)
                # Do NOT update hash for failed files — they retry on next run

        logger.info(f"Total chunks stored: {total_chunks}")

    # Persist updated hashes (skip failed files so they retry)
    now = datetime.now(timezone.utc).isoformat()
    updated_hashes = {}
    for path, hash_val in current_hashes.items():
        if path not in failed:
            updated_hashes[path] = {"hash": hash_val, "ingested_at": now}

    save_hashes(updated_hashes)

    elapsed = time.time() - start
    logger.info(f"Ingestion complete in {elapsed:.1f}s")

    return {
        "new": len(new),
        "changed": len(changed),
        "deleted": len(deleted),
        "unchanged": len(unchanged),
        "failed": len(failed),
        "chunks_stored": total_chunks,
        "elapsed_s": round(elapsed, 1),
    }


if __name__ == "__main__":
    result = run_ingestion()
    print("\nSummary:", result)
