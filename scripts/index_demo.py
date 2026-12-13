"""Index the shared sample documents for the public demo.

Run this on your own computer: it uses your local Tesseract for scanned PDFs and
has no time limit, then uploads the vectors to the same Qdrant the website uses.
Every visitor can search these documents; nobody can delete them from the site.

Usage (PowerShell, with QDRANT_URL / QDRANT_API_KEY / GEMINI_API_KEY in .env):
    python -m scripts.index_demo demo_docs            # add or replace every file in the folder
    python -m scripts.index_demo demo_docs --replace  # also remove samples no longer in the folder
    python -m scripts.index_demo --list               # show what is indexed
"""

import argparse
import sys
from pathlib import Path

from app.core.config import settings
from app.rag.ingestion import IngestionPipeline
from app.rag.vector_store import DEMO_OWNER, VectorStore
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.loaders import SUPPORTED_EXTENSIONS


def open_store():
    if settings.upstash_vector_url:
        from app.rag.upstash_store import UpstashVectorStore

        print("Using Upstash Vector")
        return UpstashVectorStore(settings.upstash_vector_url, settings.upstash_vector_token)
    if settings.qdrant_url:
        print(f"Using Qdrant Cloud: {settings.qdrant_url}")
        return VectorStore(collection_name=settings.collection_name, url=settings.qdrant_url,
                           api_key=settings.qdrant_api_key)
    print(f"QDRANT_URL not set: using the local index in {settings.qdrant_dir}")
    return VectorStore(settings.qdrant_dir, settings.collection_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", help="Folder with PDF/DOCX/TXT/MD files")
    parser.add_argument("--replace", action="store_true", help="Remove samples that are not in the folder")
    parser.add_argument("--list", action="store_true", help="List indexed samples and exit")
    args = parser.parse_args()

    store = open_store()
    if args.list or not args.folder:
        docs = store.list_documents(owners=[DEMO_OWNER])
        print("\n".join(f"  {d.document_name} ({d.chunks} passages)" for d in docs) or "  (no samples yet)")
        return

    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        sys.exit(f"No supported files ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) in {folder}")

    pipeline = IngestionPipeline(DocumentService(), ChunkingService(), EmbeddingService(), store)
    for path in files:
        print(f"Indexing {path.name}...", flush=True)
        result = pipeline.ingest(path, owner=DEMO_OWNER)
        ocr = f", {result.ocr_pages} via OCR" if result.ocr_pages else ""
        print(f"  {result.pages} pages, {result.chunks} passages{ocr}")

    if args.replace:
        keep = {p.name for p in files}
        for doc in store.list_documents(owners=[DEMO_OWNER]):
            if doc.document_name not in keep:
                store.delete_document(doc.document_name, owner=DEMO_OWNER)
                print(f"Removed {doc.document_name}")

    print("\nDone. These samples are now visible to every visitor of the demo.")


if __name__ == "__main__":
    main()
