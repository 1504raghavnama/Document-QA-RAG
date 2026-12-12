from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_llm_service
from app.core.config import settings
from app.models.chat import ChatRequest, ChatResponse
from app.services.llm_service import LLMService

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, llm: LLMService = Depends(get_llm_service)) -> ChatResponse:
    """Send a raw prompt to the LLM (no retrieval). Off in the public demo."""
    if settings.multi_user:
        # Otherwise anyone could use the demo's Gemini key as a free chatbot
        raise HTTPException(404, "Not available in the public demo.")
    return ChatResponse(response=llm.generate(request.prompt))
