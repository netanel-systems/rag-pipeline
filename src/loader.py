"""Document loader — reads PDF, TXT, and MD files into LangChain Documents."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from config import LoaderConfig


class DocumentLoader:
    """Loads a single file into a list of LangChain Documents.

    Raises:
        FileNotFoundError: if the path does not exist.
        ValueError: if the file extension is not supported.
    """

    def __init__(self, config: LoaderConfig | None = None) -> None:
        """Initialise the loader with the given config (or defaults)."""
        self._config = config or LoaderConfig()

    def load(self, path: str | Path) -> list[Document]:
        """Load a document from the given file path.

        Args:
            path: path to the document file.

        Returns:
            List of LangChain Document objects.

        Raises:
            FileNotFoundError: path does not exist.
            ValueError: unsupported file extension.
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix not in self._config.supported_extensions:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. "
                f"Supported: {self._config.supported_extensions}"
            )

        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        else:
            # .txt and .md both use TextLoader
            loader = TextLoader(str(file_path), encoding="utf-8")

        return loader.load()
