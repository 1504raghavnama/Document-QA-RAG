from fastapi import APIRouter, Depends

from app.api.dependencies import get_qa_pipeline
from app.core.rate_limit import limit_ask
from app.core.session import get_visible_owners
from app.models.rag import AskRequest, AskResponse
from app.rag.qa import QAPipeline

router = APIRouter(tags=["qa"])


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(limit_ask)])
def ask(
    request: AskRequest,
    pipeline: QAPipeline = Depends(get_qa_pipeline),
    owners: list[str] | None = Depends(get_visible_owners),
) -> AskResponse:
    """Answer a question from your documents (and the shared samples), with citations."""
    return pipeline.ask(
        request.question,
        top_k=request.top_k,
        document_name=request.document_name,
        owners=owners,
    )
