from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    doc_id: str = Field(..., description="Document identifier from the knowledge base.")
    chunk_id: str = Field(..., description="Chunk identifier from the knowledge base.")
    quote: str = Field(..., description="Exact supporting quote from the retrieved chunk.")


class RAGAnswer(BaseModel):
    answer: str = Field(..., description="Final answer to the user question.")
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    abstained: bool = Field(..., description="True if the assistant refuses to answer due to insufficient evidence.")
    reasoning_trace: list[str] = Field(
        default_factory=list,
        description="High-level reasoning steps, not hidden chain-of-thought."
    )

    @field_validator("citations")
    @classmethod
    def validate_citations(cls, citations: list[Citation]):
        for citation in citations:
            if not citation.quote.strip():
                raise ValueError("Citation quote cannot be empty.")
        return citations

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, answer: str):
        if not answer.strip():
            raise ValueError("Answer cannot be empty.")
        return answer