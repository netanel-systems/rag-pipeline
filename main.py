"""CLI entry point — ingest a document into the RAG vector store."""

import argparse
import sys

from src.pipeline import Pipeline


def main() -> None:
    """Parse CLI arguments and run the RAG ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="Ingest a document into the Chroma RAG vector store."
    )
    parser.add_argument("--input", required=True, help="Path to the document (PDF, TXT, or MD).")
    parser.add_argument(
        "--collection",
        default="documents",
        help="Chroma collection name (default: documents).",
    )
    parser.add_argument(
        "--persist-dir",
        default="./chroma_db",
        help="Directory for Chroma persistence (default: ./chroma_db).",
    )
    args = parser.parse_args()

    pipeline = Pipeline(
        collection_name=args.collection,
        persist_directory=args.persist_dir,
    )
    result = pipeline.run(args.input)

    if result.success:
        print(f"Ingestion complete. Chunks stored: {result.chunks_stored}")
    else:
        print("Ingestion failed:")
        for err in result.errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
