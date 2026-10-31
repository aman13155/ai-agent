
from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question asked by the user"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of relevant document chunks to retrieve"
    )


class RetrievedSource(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    category: str
    content: str
    similarity: float


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[RetrievedSource]
