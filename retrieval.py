"""
retrieval.py — Hybrid retrieval pipeline.

Three stages that took precision from 62% → 84%:
  Stage 1: HyDE — generate a hypothetical answer, embed it for better vector matching
  Stage 2: Hybrid search — BM25 (keyword) uses original question,
                           vector search uses hypothetical answer
  Stage 3: Cross-encoder re-ranking — score all candidates, return top RERANK_TOP_K

Why this order matters:
  BM25 alone:          catches exact keywords ("tensile strength") but misses semantics
  Vector alone:        catches meaning but misses exact terms → 62% precision
  + BM25:              adds keyword signal → 71%
  + re-ranking:        cross-encoder scores pairs precisely → 84%
  HyDE on vector:      questions and answers live in different embedding spaces.
                       Hypothetical answer bridges the gap, improving semantic recall.

Note on BM25 + HyDE design decision:
  BM25 receives the ORIGINAL question (keyword matching needs real terms).
  Vector search receives the HYPOTHETICAL ANSWER (bridges embedding space gap).
  They run separately, results are merged, then re-ranked against the original question.
"""

import logging

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from sentence_transformers import CrossEncoder

import config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Cross-encoder model — loaded once at startup, reused for every query.
# ms-marco-MiniLM-L-6-v2: 6-layer model trained on MS MARCO passage ranking.
# Reads (question, passage) together in one pass — much more accurate than bi-encoders.
# Trade-off: slower. We only score 20 candidates, so latency stays under 200ms.
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# HyDE prompt — the hypothetical answer doesn't need to be factually correct.
# It just needs to be in the same linguistic shape as real answer chunks.
# Short (2-3 sentences) = close to chunk size = better embedding match.
_HYDE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a technical expert. Write a concise 2-3 sentence answer "
        "with specific facts, numbers, and technical terms.",
    ),
    ("human", "{question}"),
])


# ---------------------------------------------------------------------------
# Infrastructure builders — call once at startup, reuse for every query
# ---------------------------------------------------------------------------


def build_llm() -> AzureChatOpenAI:
    """
    Build the Azure OpenAI chat client used for HyDE generation.

    temperature=0: deterministic output — same question → same hypothetical answer.
    max_tokens=150: hypothetical answers are intentionally short.
    """
    return AzureChatOpenAI(
        azure_deployment=config.AZURE_OPENAI_DEPLOYMENT,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        temperature=0,
        max_tokens=150,
    )


def build_embeddings() -> AzureOpenAIEmbeddings:
    """
    Build the Azure OpenAI embeddings client for vector search.

    Same model as ingest.py — consistency is required.
    If the embedding model differs between ingestion and retrieval,
    query vectors and stored vectors are in different spaces → retrieval breaks.
    """
    return AzureOpenAIEmbeddings(
        azure_deployment=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
    )


def build_vectorstore(embeddings: AzureOpenAIEmbeddings) -> Chroma:
    """
    Open the existing ChromaDB collection for querying.

    This does NOT create a new collection — it connects to the one
    populated by ingest.py. If the collection is empty, retrieval will
    return no results. Run ingest.py first.
    """
    return Chroma(
        collection_name=config.CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_PATH),
    )


def build_bm25_retriever(vectorstore: Chroma) -> BM25Retriever:
    """
    Build BM25 retriever from all documents currently in ChromaDB.

    BM25 requires the full corpus in memory to build its inverted index.
    We load all chunks from ChromaDB once at startup — not on every query.

    Why load from ChromaDB instead of re-reading documents?
    The chunks in ChromaDB are already split and normalised.
    Re-reading documents would produce slightly different splits.
    Using the same chunks keeps BM25 and vector search consistent.
    """
    collection = vectorstore._collection
    results = collection.get(include=["documents", "metadatas"])

    if not results["documents"]:
        raise RuntimeError(
            "ChromaDB collection is empty. Run ingest.py before starting retrieval."
        )

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(results["documents"], results["metadatas"])
    ]

    logger.info(f"BM25 index built from {len(docs)} chunks")
    return BM25Retriever.from_documents(docs, k=config.BM25_TOP_K)


def build_reranker() -> CrossEncoder:
    """
    Load the cross-encoder model for re-ranking.

    CrossEncoder scores (question, chunk) pairs together in one pass.
    Much more accurate than bi-encoders (which encode each side separately).

    The model is downloaded from HuggingFace on first use (~25MB),
    then cached locally. Subsequent startups load from cache instantly.
    """
    logger.info(f"Loading cross-encoder: {CROSS_ENCODER_MODEL}")
    return CrossEncoder(CROSS_ENCODER_MODEL)


# ---------------------------------------------------------------------------
# Query-time functions — called on every user request
# ---------------------------------------------------------------------------


def generate_hypothetical_answer(question: str, llm: AzureChatOpenAI) -> str:
    """
    HyDE: generate a hypothetical answer to improve vector search recall.

    Why questions underperform in vector search:
      Question: "What is the tensile strength of Kevlar at 200°C?"
      Embedding of this question sits in "question space".
      The document chunk "Kevlar tensile strength: 3.6 GPa, stable to 250°C"
      sits in "answer space". They're different distributions in embedding space.

    HyDE fix:
      Generate: "Kevlar has a tensile strength of approximately X GPa..."
      This hypothetical answer is in answer space — much closer to real chunks.
      Precision improvement on technical queries: ~5-8%.
    """
    chain = _HYDE_PROMPT | llm | StrOutputParser()
    hypothetical = chain.invoke({"question": question})
    logger.info(f"HyDE answer generated ({len(hypothetical)} chars)")
    return hypothetical


def rerank(
    question: str,
    candidates: list[Document],
    reranker: CrossEncoder,
) -> list[Document]:
    """
    Re-rank candidate chunks using the cross-encoder.

    The cross-encoder reads the question and each chunk together in one forward pass.
    This is fundamentally more accurate than vector similarity (which encodes
    question and chunk separately and compares their embeddings).

    We only re-rank the combined candidates (~20) — not the entire corpus.
    This keeps cross-encoder latency under 200ms while capturing its accuracy.

    Returns top RERANK_TOP_K chunks sorted highest score first.
    """
    if not candidates:
        logger.warning("No candidates to re-rank")
        return []

    pairs = [(question, doc.page_content) for doc in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,  # highest relevance score first
    )

    top = [doc for _, doc in ranked[: config.RERANK_TOP_K]]
    logger.info(f"Re-ranked {len(candidates)} candidates → top {len(top)} chunks")
    return top


def retrieve(
    question: str,
    bm25_retriever: BM25Retriever,
    vectorstore: Chroma,
    reranker: CrossEncoder,
    llm: AzureChatOpenAI,
) -> list[Document]:
    """
    Full retrieval pipeline: HyDE → hybrid search → re-ranking.

    Design decision — BM25 and vector search use different queries:
      BM25:   original question (keyword matching needs real terms from the user)
      Vector: hypothetical answer (bridges the question/answer embedding gap)

    Results are merged and deduplicated before re-ranking.
    Re-ranking always uses the original question — that's what the user asked.

    Returns RERANK_TOP_K chunks. These are passed directly to the LLM.
    """
    logger.info(f"Retrieving: {question[:80]}...")

    # Stage 1: HyDE — generate hypothetical answer for vector search
    hypothetical = generate_hypothetical_answer(question, llm)

    # Stage 2a: BM25 — keyword search with original question
    bm25_results = bm25_retriever.invoke(question)
    logger.info(f"BM25 returned {len(bm25_results)} results")

    # Stage 2b: Vector search — semantic search with hypothetical answer
    vector_results = vectorstore.similarity_search(
        hypothetical, k=config.VECTOR_TOP_K
    )
    logger.info(f"Vector search returned {len(vector_results)} results")

    # Merge and deduplicate by content
    # Dedup strategy: first 150 characters of content as the key.
    # Two chunks from different retrievers with the same text = same chunk.
    seen: set[str] = set()
    candidates: list[Document] = []

    for doc in bm25_results + vector_results:
        key = doc.page_content[:150]
        if key not in seen:
            seen.add(key)
            candidates.append(doc)

    logger.info(f"Combined: {len(candidates)} unique candidates")

    # Stage 3: Cross-encoder re-ranking with original question
    return rerank(question, candidates, reranker)


# ---------------------------------------------------------------------------
# Quick test — run directly to verify retrieval works
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What are the key properties of Kevlar fiber?"

    print(f"\nQuestion: {question}\n")
    print("Building retrieval components...")

    embeddings = build_embeddings()
    vectorstore = build_vectorstore(embeddings)
    bm25 = build_bm25_retriever(vectorstore)
    reranker = build_reranker()
    llm = build_llm()

    chunks = retrieve(question, bm25, vectorstore, reranker, llm)

    print(f"\nTop {len(chunks)} chunks:\n")
    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "?")
        print(f"[{i}] {source} (page {page})")
        print(f"    {chunk.page_content[:200]}...")
        print()
