# RAG Pipeline — Architecture

**Version:** 1.0 | **Status:** Gate 1 — Under Review

---

## What We Are Building

A document ingestion pipeline that reads files, chunks them, embeds them,
and stores vectors in Chroma for later retrieval.

---

## Pipeline Flow

```
INPUT FILES (PDF / TXT / MD)
      │
      ▼
┌─────────────┐
│   LOADER    │  reads files, extracts text + metadata (filename, source, page)
└─────────────┘
      │
      ▼
┌─────────────┐
│   SPLITTER  │  breaks text into overlapping chunks
└─────────────┘
      │
      ▼
┌─────────────┐
│   EMBEDDER  │  converts chunks → float vectors via embedding model
└─────────────┘
      │
      ▼
┌─────────────┐
│    STORE    │  writes vectors + metadata to Chroma, persisted to disk
└─────────────┘
      │
      ▼
  chroma_db/   (local persistent storage)
```

---

## Components

| File | Responsibility |
|------|---------------|
| `src/loader.py` | Load documents from a directory, extract raw text + metadata |
| `src/splitter.py` | Split documents into chunks (configurable size + overlap) |
| `src/embedder.py` | Embedding model wrapper |
| `src/store.py` | Chroma vector store operations (write, query) |
| `src/pipeline.py` | Orchestrate loader → splitter → embedder → store |
| `config.py` | All settings: chunk size, overlap, model name, paths |
| `main.py` | CLI entry point |

---

## Technology Stack

| Layer | Tool |
|-------|------|
| Document loading | LangChain document loaders |
| Text splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | Chroma (local, persisted to disk) |
| Language | Python |
| Package manager | uv |

---

## Out of Scope (v1)

- Retrieval / query interface
- LLM answer generation
- Authentication
- Multi-user support

---

## Design Principles

- One file per concern (C009)
- All settings in `config.py` — nothing hardcoded
- Every component bounded: max retries, max chunk size defined
- Validate inputs/outputs at each stage
