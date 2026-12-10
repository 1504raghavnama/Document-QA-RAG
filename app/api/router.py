"""Aggregates all route modules into one router."""

from fastapi import APIRouter

from app.api.routes import ask, chat, documents, health

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(ask.router)
api_router.include_router(chat.router)
