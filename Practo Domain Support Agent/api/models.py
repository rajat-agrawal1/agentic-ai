"""Task 11 - Pydantic request/response models for the FastAPI endpoints."""
from pydantic import BaseModel, Field


# --- POST /ask ---------------------------------------------------------------
class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    record_id: str | None = None  # optional appointment to look up


class AskResponse(BaseModel):
    trace_id: str
    answer: str
    grounded: bool
    sources: list[str] = Field(default_factory=list)
    record_id: str | None = None
    escalation_score: float | None = None
    escalate: bool = False
    blocked: bool = False  # true when an input guardrail refused the request


# --- POST /add-document ------------------------------------------------------
class AddDocumentRequest(BaseModel):
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class AddDocumentResponse(BaseModel):
    trace_id: str
    doc_id: str
    chunks_added: int
    status: str
