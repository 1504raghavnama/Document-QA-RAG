"""Request / response schemas for the chat endpoint."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt sent to the LLM.")


class ChatResponse(BaseModel):
    response: str
