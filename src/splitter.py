"""Text splitter — splits Documents into chunks and adds chunk_index metadata."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import SplitterConfig


class TextSplitter:
    """Splits a list of LangChain Documents into overlapping chunks.

    Each chunk receives a ``chunk_index`` field in its metadata indicating
    its zero-based position within the document it was derived from.
    """

    def __init__(self, config: SplitterConfig | None = None) -> None:
        """Initialise the splitter with the given config (or defaults)."""
        self._config = config or SplitterConfig()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks.

        Args:
            documents: list of LangChain Documents to split.

        Returns:
            List of chunk Documents with ``chunk_index`` metadata added.
        """
        chunks: list[Document] = []
        for doc in documents:
            doc_chunks = self._splitter.split_documents([doc])
            for idx, chunk in enumerate(doc_chunks):
                chunk.metadata["chunk_index"] = idx
                chunks.append(chunk)
        return chunks
