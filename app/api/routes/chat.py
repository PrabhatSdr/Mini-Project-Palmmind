"""API 2: conversational RAG with interview booking."""

from fastapi import APIRouter

from app.api.dependencies import ChatServiceDep
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask about documents or book an interview in natural language",
    responses={503: {"description": "LLM or vector store unavailable"}},
)
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """One conversational turn. Pass the returned ``session_id`` to continue."""
    return await service.chat(request)
