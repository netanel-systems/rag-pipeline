"""
main.py — Entry point.

Two modes:
  python main.py          → starts the FastAPI server (uvicorn)
  python main.py ingest   → runs document ingestion, then exits

Why a single entry point?
  Keeps the interface simple. One file to remember.
  Operators run `python main.py` for the server and `python main.py ingest` for data updates.
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def start_server():
    """Start the FastAPI server with uvicorn."""
    import uvicorn
    logger.info("Starting DuPont RAG API server...")
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # reload=True for local dev, False for production
        log_level="info",
    )


def run_ingest():
    """Run incremental document ingestion and print summary."""
    import ingest
    logger.info("Running document ingestion...")
    result = ingest.run_ingestion()
    print("\nIngestion Summary:")
    print(f"  New:       {result.get('new', 0)}")
    print(f"  Changed:   {result.get('changed', 0)}")
    print(f"  Deleted:   {result.get('deleted', 0)}")
    print(f"  Unchanged: {result.get('unchanged', 0)}")
    print(f"  Chunks:    {result.get('chunks_stored', 0)}")
    print(f"  Time:      {result.get('elapsed_s', 0)}s")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "serve"

    if command == "ingest":
        run_ingest()
    elif command == "serve":
        start_server()
    else:
        print(f"Unknown command: {command}")
        print("Usage:")
        print("  python main.py         — start API server")
        print("  python main.py ingest  — run document ingestion")
        sys.exit(1)
