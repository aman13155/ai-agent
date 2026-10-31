
from fastapi import APIRouter, HTTPException

from app.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievedSource
)

from app.services.retrieval import retrieval_service


router = APIRouter()


@router.post("/query", response_model=RAGQueryResponse)
def query_documents(request: RAGQueryRequest):

    try:
        results = retrieval_service.search(
            query=request.question,
            top_k=request.top_k
        )

        sources = [
            RetrievedSource(**result)
            for result in results
        ]

        return RAGQueryResponse(
            question=request.question,
            answer="Relevant documents retrieved successfully. LLM generation will be connected next.",
            sources=sources
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Document retrieval failed."
        ) from error
