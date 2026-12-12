"""Serves the single-page web UI."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(include_in_schema=False)

INDEX_HTML = Path(__file__).resolve().parents[2] / "web" / "index.html"


@router.get("/")
def web_ui() -> FileResponse:
    return FileResponse(INDEX_HTML, media_type="text/html")
