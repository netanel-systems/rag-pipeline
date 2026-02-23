"""Chroma vector store — persists text chunks and their embeddings."""

import uuid

import chromadb
from langchain_core.documents import Document


class VectorStore:
    """Manages a disk-persisted Chroma collection.

    Args:
        collection_name: name of the Chroma collection.
        persist_directory: directory for Chroma data persistence.
    """

    def __init__(self, collection_name: str = "documents", persist_directory: str = "./chroma_db") -> None:
        """Open (or create) a persistent Chroma collection.

        Args:
            collection_name: name of the Chroma collection (default: "documents").
            persist_directory: directory for Chroma data persistence (default: "./chroma_db").
        """
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add(self, documents: list[Document], embeddings: list[list[float]]) -> None:
        """Add documents and their embeddings to the collection.

        Args:
            documents: list of LangChain Documents (source of text + metadata).
            embeddings: pre-computed embedding vectors, one per document.

        Raises:
            ValueError: if len(documents) != len(embeddings).
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"Length mismatch: {len(documents)} documents but {len(embeddings)} embeddings."
            )

        if not documents:
            return

        ids = [str(uuid.uuid4()) for _ in documents]
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    @property
    def count(self) -> int:
        """Return the number of items currently in the collection."""
        return self._collection.count()
