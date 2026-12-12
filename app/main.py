"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.exceptions import AppError
from app.core.session import SessionMiddleware


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
    )
    application.include_router(api_router)
    # Gives each browser an anonymous id (private libraries in the public demo)
    application.add_middleware(SessionMiddleware)

    @application.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        # Turn domain errors into clean JSON instead of a 500 stack trace
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    return application


app = create_app()
