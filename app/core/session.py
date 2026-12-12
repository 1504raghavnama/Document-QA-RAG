"""Anonymous per-browser sessions for the public demo.

Each browser gets a random id in a cookie. In multi-user mode that id owns the
visitor's uploads, so visitors never see each other's documents.
"""

import re
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import settings
from app.rag.vector_store import DEMO_OWNER, LOCAL_OWNER

COOKIE_NAME = "rag_session"
COOKIE_MAX_AGE = 30 * 24 * 3600  # 30 days
VALID_ID = re.compile(r"^[0-9a-f]{32}$")


class SessionMiddleware(BaseHTTPMiddleware):
    """Reads the session cookie, or creates one, and exposes it as request.state.session_id."""

    async def dispatch(self, request: Request, call_next):
        session_id = request.cookies.get(COOKIE_NAME, "")
        is_new = not VALID_ID.match(session_id)
        if is_new:
            session_id = uuid.uuid4().hex
        request.state.session_id = session_id

        response = await call_next(request)
        if is_new:
            response.set_cookie(
                COOKIE_NAME,
                session_id,
                max_age=COOKIE_MAX_AGE,
                httponly=True,  # not readable by page scripts
                samesite="lax",
                # Vercel terminates HTTPS at its proxy and forwards plain HTTP to the app
                secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https",
            )
        return response


def session_id(request: Request) -> str:
    # Requests that skipped the middleware (shouldn't happen) share one anonymous id
    return getattr(request.state, "session_id", "anonymous")


def get_owner(request: Request) -> str:
    """Owner id for new uploads: the visitor in multi-user mode, else one shared local owner."""
    return f"u-{session_id(request)}" if settings.multi_user else LOCAL_OWNER


def get_visible_owners(request: Request) -> list[str] | None:
    """Owners whose documents this visitor may search: their own + the shared samples.

    None means "everything" (single-user mode).
    """
    return [get_owner(request), DEMO_OWNER] if settings.multi_user else None
