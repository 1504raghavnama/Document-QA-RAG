from fastapi import APIRouter, Depends

from app.api.dependencies import get_qa_pipeline
from app.models.rag import AskRequest, AskResponse
from app.rag.qa import QAPipeline

router = APIRouter(tags=["qa"])


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, pipeline: QAPipeline = Depends(get_qa_pipeline)) -> AskResponse:
    """Answer a question from the indexed documents, with citations."""
    return pipeline.ask(request.question, top_k=request.top_k, document_name=request.document_name)
