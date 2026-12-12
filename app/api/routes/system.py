"""Front-end settings and scheduled maintenance."""

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException

from app.api.dependencies import get_vector_store
from app.core.config import settings
from app.rag.vector_store import DEMO_OWNER, LOCAL_OWNER, VectorStore

router = APIRouter(tags=["system"])
logger = logging.getLogger(__name__)

# Example questions shown as buttons in the web UI (edit this file to change them)
EXAMPLES_FILE = Path(__file__).resolve().parents[3] / "demo" / "questions.json"


def _example_questions() -> list[str]:
    try:
        data = json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))
        return [q for q in data.get("questions", []) if isinstance(q, str)][:6]
    except (OSError, ValueError):
        return []


@router.get("/config")
def ui_config() -> dict:
    """Settings the web page needs: upload limit, demo mode, example questions."""
    return {
        "multi_user": settings.multi_user,
        "max_upload_mb": settings.max_upload_mb,
        "upload_ttl_hours": settings.upload_ttl_hours if settings.multi_user else None,
        "example_questions": _example_questions(),
    }


@router.get("/internal/maintenance", include_in_schema=False)
def maintenance(
    authorization: str = Header(default=""),
    store: VectorStore = Depends(get_vector_store),
) -> dict:
    """Run daily by Vercel cron: delete expired visitor uploads and keep Qdrant Cloud active.

    Free Qdrant clusters are suspended after a week without use, so this daily request
    also keeps the demo alive between recruiter visits.
    """
    if not settings.cron_secret or authorization != f"Bearer {settings.cron_secret}":
        raise HTTPException(404, "Not Found")  # hide the endpoint from everyone else

    removed = 0
    if settings.multi_user:
        removed = store.delete_expired(settings.upload_ttl_hours * 3600, keep_owners=[DEMO_OWNER, LOCAL_OWNER])
    total = store.ping()
    logger.info("Maintenance: removed %d expired chunks, %d remain", removed, total)
    return {"removed_chunks": removed, "remaining_chunks": total}
