"""
Command-line script to ingest PDFs into the vector database.

Usage examples:
    # ingest everything in the default data/pdfs directory
    python scripts/ingest_pdfs.py

    # ingest a specific directory
    python scripts/ingest_pdfs.py --dir /path/to/my/pdfs

    # ingest individual files
    python scripts/ingest_pdfs.py --files report1.pdf report2.pdf

    # force re-ingestion even for files already indexed
    python scripts/ingest_pdfs.py --force
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import logging
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

import config
from src.pipeline.ingestion_pipeline import IngestionPipeline


def collect_pdf_paths(directory: str = None, files: List[str] = None) -> List[str]:
    paths = []

    if directory:
        dir_path = Path(directory)
        if not dir_path.is_dir():
            print(f"Directory not found: {directory}")
            sys.exit(1)
        found = sorted(dir_path.glob("*.pdf"))
        paths.extend(str(p) for p in found)

    if files:
        for f in files:
            if not Path(f).is_file():
                print(f"File not found: {f}")
            else:
                paths.append(f)

    # deduplicate while preserving order
    seen = set()
    unique = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    return unique


def main():
    parser = argparse.ArgumentParser(
        description="Ingest PDF files into the RAG vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--dir", type=str, help="Directory containing PDF files")
    parser.add_argument("--files", nargs="+", help="Specific PDF file paths")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest files that are already in the vector DB",
    )
    args = parser.parse_args()

    # default to the configured data directory if nothing is specified
    if not args.dir and not args.files:
        args.dir = str(config.DATA_DIR)
        print(f"No path given — using default directory: {config.DATA_DIR}")

    pdf_paths = collect_pdf_paths(directory=args.dir, files=args.files)

    if not pdf_paths:
        print(
            "No PDF files found.\n"
            f"Place your PDFs in: {config.DATA_DIR}\n"
            "Or specify a path with --dir or --files."
        )
        sys.exit(1)

    print(f"Found {len(pdf_paths)} PDF file(s):\n")
    for p in pdf_paths:
        print(f"  {p}")
    print()

    pipeline = IngestionPipeline()
    stats = pipeline.run(pdf_paths, skip_existing=not args.force)

    print("\n--- Ingestion summary ---")
    print(f"  Processed : {stats['processed']}")
    print(f"  Skipped   : {stats['skipped']}  (already indexed)")
    print(f"  Failed    : {stats['failed']}")
    print(f"  Chunks    : {stats['total_chunks']:,}")

    total_indexed = pipeline.vector_store.get_count()
    print(f"\n  Total chunks in DB: {total_indexed:,}")


if __name__ == "__main__":
    main()
