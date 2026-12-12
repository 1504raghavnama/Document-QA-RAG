"""Seed the public demo with the bundled sample documents (demo/samples/).

If no shared samples exist yet (fresh Qdrant cluster), the first visitor's page load
indexes these small files once. Real sample documents indexed with
scripts/index_demo.py take their place: seeding never runs while any sample exists.
"""

import logging
import threading
from pathlib import Path

from app.core.config import settings
from app.rag.ingestion import IngestionPipeline
from app.rag.vector_store import DEMO_OWNER, VectorStore
from app.services.loaders import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "demo" / "samples"
_lock = threading.Lock()
_checked = False  # once per server instance


def seed_samples_if_empty(store: VectorStore, pipeline: IngestionPipeline) -> int:
    """Index bundled samples when the demo has none. Returns how many files were indexed.

    Failures (e.g. Gemini quota) are logged and retried on a later request, never shown to visitors.
    """
    global _checked
    if _checked or not settings.multi_user or not settings.auto_seed_samples:
        return 0
    with _lock:
        if _checked:
            return 0
        try:
            if store.count(owners=[DEMO_OWNER]) > 0:
                _checked = True
                return 0
            files = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
            for path in files:
                pipeline.ingest(path, owner=DEMO_OWNER)
            _checked = True
            logger.info("Seeded %d sample documents", len(files))
            return len(files)
        except Exception as exc:
            logger.warning("Sample seeding failed, will retry later: %s", exc)
            return 0


def reset_seed_state() -> None:
    """For tests."""
    global _checked
    _checked = False
