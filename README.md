# Production RAG Pipeline on Azure OpenAI

A production-grade **Retrieval-Augmented Generation (RAG)** system for querying large enterprise document corpora.

Built with Azure OpenAI, ChromaDB (self-hosted), LangChain + LangGraph, hybrid search, and cross-encoder re-ranking.
Evaluated with RAGAS. Deployed via Docker + Azure.

> **Who this is for:** Engineers who want to build a RAG system that actually works in production — not a tutorial demo, but a real system with incremental ingestion, hybrid retrieval, guardrails, and measurable precision.

---

## What This Builds

A system where researchers, analysts, or engineers can ask natural-language questions against a corpus of internal technical documents (PDFs) and get precise, cited answers.

```
User question
     │
     ▼
┌─────────────────────────────────────────────────┐
│                   FastAPI layer                 │
└─────────────────────┬───────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│              LangGraph Agent (ReAct)            │
│         • Query expansion (HyDE)                │
│         • Tool: hybrid_retrieve                 │
│         • Tool: answer_with_sources             │
└──────┬───────────────────────────────────┬──────┘
       │                                   │
       ▼                                   ▼
┌─────────────┐                   ┌────────────────┐
│  BM25 Search│                   │ Vector Search  │
│ (keyword)   │                   │ (semantic)     │
└──────┬──────┘                   └───────┬────────┘
       └──────────────┬───────────────────┘
                      │ top-20 combined chunks
                      ▼
           ┌──────────────────────┐
           │  Cross-encoder       │
           │  Re-ranker           │
           │  → top-5 chunks      │
           └──────────┬───────────┘
                      │
                      ▼
           ┌──────────────────────┐
           │  Azure OpenAI        │
           │  GPT-4o-mini         │
           │  + cited answer      │
           └──────────────────────┘
```

---

## Performance Results

| Stage | Approach | RAGAS Precision |
|-------|----------|-----------------|
| v1 baseline | Naive vector search, no re-ranking | 62% |
| v2 | Hybrid BM25 + vector | 71% |
| v3 | + Cross-encoder re-ranking | 84% |

**Ingestion speed:**

| Approach | Time for 2,000 documents |
|----------|--------------------------|
| 1 chunk per API call (naive) | ~10 hours |
| 100 chunks per API call (batch) | ~30 minutes |

Same API cost. 20x faster. This is the first thing you fix in any production RAG system.

---

## Architecture Decisions

### Why ChromaDB self-hosted instead of Azure AI Search?

In enterprise environments with strict IP protection policies, you sometimes cannot send document content to any external SaaS service — even Microsoft. ChromaDB runs entirely on your own infrastructure (local or Azure VM). Nothing leaves your network boundary.

Azure AI Search is the right choice when you don't have that constraint and need managed scaling.

### Why hybrid search (BM25 + vector)?

Vector search finds semantically similar chunks. BM25 finds exact keyword matches. Neither is enough alone.

Example: A researcher asks "What is the tensile strength of product X at 200°C?" — the word "tensile" is an exact keyword that BM25 catches reliably. The concept "strength under heat" is what vector search catches. Combining both sources, then re-ranking, gets you to 84% precision.

### Why cross-encoder re-ranking?

Bi-encoders (what vector search uses) are fast but approximate. Cross-encoders read the question and each candidate chunk together — much more accurate, but slower. The trick: use bi-encoders to get 20 candidates cheaply, then cross-encode only those 20. Speed of bi-encoding + accuracy of cross-encoding.

### Why HyDE (Hypothetical Document Embeddings)?

When a user asks a question, the embedding of the question often doesn't match the embedding of the answer — they're different linguistic structures. HyDE generates a hypothetical answer first, then embeds that. The hypothetical answer is much closer in vector space to the real answer. Precision improvement: ~5-8% in our evaluation.

### Why incremental ingestion with MD5 hashing?

You don't re-embed 2,000 documents every week. You hash every document when you ingest it. Next week, you compare current hashes to stored hashes: new file → ingest, changed file → delete old + ingest new, deleted file → remove from ChromaDB. Only changed files get API calls.

---

## Tech Stack

| Component | Library | Version | Purpose |
|-----------|---------|---------|---------|
| RAG framework | LangChain | 0.3.25 | Document loading, chunking, chains |
| Agent graph | LangGraph | 0.2.74 | ReAct loop with bounded iterations |
| LLM + embeddings | langchain-openai | 0.3.16 | Azure OpenAI connector |
| Vector database | ChromaDB | 0.6.3 | Self-hosted, no data leaves your network |
| Re-ranking | sentence-transformers | 3.4.1 | Cross-encoder re-ranking |
| Keyword search | rank-bm25 | 0.2.2 | BM25 implementation |
| PDF loading | PyPDF | 5.4.0 | Production-stable, handles large PDFs |
| API layer | FastAPI | 0.115.12 | REST endpoints |
| API server | uvicorn | 0.34.0 | ASGI server |
| Azure OpenAI SDK | openai | 1.75.0 | Direct Azure API calls |
| Evaluation | RAGAS | 0.2.15 | RAG precision/recall measurement |
| Token counting | tiktoken | 0.9.0 | Accurate chunk sizing |

---

## Prerequisites

### 1. Azure OpenAI setup (two deployments required)

You need two model deployments in Azure AI Foundry — one for text generation, one for embeddings.

**Get access:**
1. Go to [portal.azure.com](https://portal.azure.com) → Create resource → Azure OpenAI
2. Or ask an enterprise Azure admin to provision access for your subscription

**Deploy the generation model:**
1. Open [Azure AI Foundry](https://ai.azure.com)
2. Select your resource → Model catalog → `gpt-4o-mini` → Deploy
3. Note the deployment name (e.g. `gpt-4o-mini`)

**Deploy the embedding model:**
1. Same place → Model catalog → `text-embedding-3-small` → Deploy
2. Note the deployment name (e.g. `text-embedding-3-small`)

**Get your credentials:**
1. Portal → Your OpenAI resource → Keys and Endpoint
2. Copy: Endpoint URL + Key 1 + API version

> Alternatively, ask Claude: "How do I deploy a model in Azure AI Foundry and get my API key?" — it will walk you through the exact steps.

### 2. Python 3.11+

```bash
python --version  # should be 3.11 or higher
```

---

## Project Structure

```
dupont-rag/              ← rename this to your project name
├── config.py            # All settings loaded from env vars. Single source of truth.
├── ingest.py            # Document ingestion: load → chunk → embed → store
├── retrieval.py         # Hybrid search + HyDE + cross-encoder re-ranking
├── agent.py             # LangGraph ReAct agent
├── guardrails.py        # Input/output validation
├── api.py               # FastAPI endpoints
├── main.py              # Entry point
├── evaluate.py          # RAGAS evaluation runner
├── requirements.txt     # Pinned dependencies
├── Dockerfile           # Container build
├── .env                 # Local credentials (NEVER commit this)
├── .gitignore           # Ignores .env, chroma_db/, data/
├── data/                # Your PDF documents (NEVER commit this)
└── chroma_db/           # ChromaDB storage (auto-created, NEVER commit this)
```

---

## Setup

### 1. Clone and create environment

```bash
git clone <your-repo-url>
cd dupont-rag

python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Configure credentials

Copy the example and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Azure OpenAI
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_API_VERSION=2024-02-01

# Model deployments (names you chose in Azure AI Foundry)
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small

# Local paths
CHROMA_PATH=./chroma_db
DATA_PATH=./data
```

> In staging/production, these same variables are injected by your CI/CD pipeline or Azure Managed Identity. The `.env` file is only for local development.

### 3. Add your documents

Place PDF files in the `data/` directory. Any structure works — the ingestion script walks subdirectories.

```
data/
├── specifications/
│   ├── product-spec-001.pdf
│   └── product-spec-002.pdf
└── reports/
    └── technical-report-2024.pdf
```

---

## Usage

### Ingest documents

First run: embeds everything (~30 minutes for 2,000 documents with batch embedding).
Subsequent runs: only re-embeds changed or new documents.

```bash
python ingest.py
```

Output:
```
[2024-11-15 09:00:00] Starting ingestion...
[2024-11-15 09:00:01] Found 2,143 PDF files in ./data
[2024-11-15 09:00:02] New: 2,143 | Changed: 0 | Deleted: 0 | Unchanged: 0
[2024-11-15 09:28:47] Ingestion complete. 2,143 docs → 41,820 chunks
```

Weekly re-run after document updates:
```
[2024-11-22 09:00:01] Found 2,151 PDF files in ./data
[2024-11-22 09:00:02] New: 12 | Changed: 3 | Deleted: 2 | Unchanged: 2,136
[2024-11-22 09:02:14] Ingestion complete. 15 docs processed in 134 seconds
```

### Start the API

```bash
uvicorn api:app --reload --port 8000
```

### Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the mechanical properties at elevated temperatures?"}'
```

Response:
```json
{
  "answer": "Based on the technical specifications...",
  "sources": ["specifications/product-spec-001.pdf", "reports/technical-report-2024.pdf"],
  "chunks_retrieved": 5,
  "confidence": "high"
}
```

### Interactive docs

```
http://localhost:8000/docs
```

---

## Evaluation

Run the RAGAS evaluation suite against a test question set:

```bash
python evaluate.py
```

This measures:
- **Faithfulness** — does the answer stick to the retrieved context?
- **Answer relevancy** — does the answer address the question?
- **Context precision** — are the retrieved chunks relevant?
- **Context recall** — did we retrieve everything needed?

Expected output:
```
RAGAS Evaluation Results
========================
Faithfulness:        0.91
Answer Relevancy:    0.87
Context Precision:   0.84
Context Recall:      0.79
```

---

## Testing

```bash
# Unit tests
pytest tests/ -v

# Single module
pytest tests/test_ingest.py -v
pytest tests/test_retrieval.py -v
pytest tests/test_agent.py -v

# With coverage
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Docker

```bash
# Build
docker build -t rag-pipeline .

# Run (pass env vars at runtime — never bake them into the image)
docker run -p 8000:8000 \
  -e AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/ \
  -e AZURE_OPENAI_API_KEY=your_key \
  -e AZURE_OPENAI_API_VERSION=2024-02-01 \
  -e AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini \
  -e AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small \
  -e CHROMA_PATH=/app/chroma_db \
  -e DATA_PATH=/app/data \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/data:/app/data \
  rag-pipeline
```

---

## Production Deployment (Azure)

### What changes from local to production

| Aspect | Local | Production |
|--------|-------|------------|
| Credentials | `.env` file | Azure Managed Identity (no keys stored anywhere) |
| ChromaDB | Local filesystem | Azure VM persistent disk or Azure Container Instance |
| Document source | Local `data/` folder | Network file share (read-only mount) |
| Authentication | None | Azure AD app registration + OAuth 2.0 |
| Ingestion trigger | Manual `python ingest.py` | Weekly cron job or Azure Function |

### Switch to Managed Identity

In production, remove the `AZURE_OPENAI_API_KEY` env var entirely.
`langchain-openai` automatically uses Managed Identity when no key is present:

```python
# config.py detects the environment:
# Key present → local/staging (API key auth)
# Key absent  → production (Managed Identity auth)
```

The code stays identical. The authentication mechanism switches automatically.

---

## Lessons Learned

These are real corrections made during development. Each one improved the system.

### 1. Batch embedding was the first fix — always do this first

Before optimization: the ingestion loop called the Azure OpenAI API once per chunk.
For 41,000 chunks: 41,000 API calls, rate limit throttling, 10-hour full re-index.

Fix: collect chunks into batches of 100, send in one API call.
Result: 41,000 → 410 API calls. 10 hours → 30 minutes. Zero additional cost.

**If you take one thing from this project: batch your embedding calls.**

### 2. Naive vector search precision was not good enough

First measurement with RAGAS: 62% context precision.
That means 38% of chunks sent to the LLM were irrelevant.
The LLM was generating answers with hallucinated details to fill the gap.

Fix path:
1. Add BM25 alongside vector search → 71%
2. Add cross-encoder re-ranking → 84%

The cross-encoder is the biggest single precision gain. It is slower (adds ~200ms per query) but the precision improvement justifies it completely.

### 3. Chunking strategy matters more than model choice

We tried larger chunks (1024 tokens) expecting more context = better answers.
RAGAS precision dropped to 67%. Larger chunks dilute the relevance signal.

512 tokens with 50-token overlap is the sweet spot for technical document corpora:
- Large enough to contain a complete technical concept
- Small enough that the chunk is genuinely about one thing

### 4. HyDE improves precision on vague questions

Precise questions like "tensile strength at 200°C" work fine with direct vector search.
Vague questions like "what are the material properties" underperform because the query embedding is too general.

HyDE generates a hypothetical answer, embeds that instead, and retrieves against it.
The hypothetical answer is much closer in embedding space to the real answer chunks.
Precision improvement on vague questions: ~8%.

### 5. Incremental ingestion is not optional at scale

Re-embedding the full corpus on every weekly update takes 30 minutes and costs money.
With MD5 hash comparison, a weekly update that changes 15 out of 2,000 documents takes 2 minutes and costs ~0.5% of a full re-embed.

Hash the document content (not the filename). Filenames change. Content is the truth.

### 6. One line prevents a production crash: `disallowed_special=()`

tiktoken, OpenAI's tokenizer, raises an error by default if it finds special tokens
like `<|endoftext|>` inside document text. Some PDFs contain these strings as literal
text — rare, but happens with exported reports or certain document generators.

```python
# This crashes on any PDF containing special token strings:
_TOKENIZER.encode(text)

# This handles it correctly — empty tuple = no tokens are forbidden:
_TOKENIZER.encode(text, disallowed_special=())
```

Without this line, one malformed PDF out of 2,000 stops the entire ingestion run silently.
With it, every document encodes cleanly regardless of content.

**Interview point:** Defensive coding in data pipelines. You never control what users put in `data/`.
Write code that handles the unexpected input, not just the expected input.

---

## Roadmap

- [ ] Multi-division support (separate ChromaDB collections per division)
- [ ] Azure AD OAuth 2.0 user authentication
- [ ] LangSmith tracing for production observability
- [ ] Streaming API responses
- [ ] Document version history (track which version of a document was in the corpus when an answer was given)
- [ ] Azure AI Search migration path (for teams without strict IP constraints)

---

## License

MIT — use, modify, deploy freely.

---

*Built with LangChain, LangGraph, Azure OpenAI, ChromaDB, and sentence-transformers.*
*Evaluated with RAGAS. Deployed on Azure.*
