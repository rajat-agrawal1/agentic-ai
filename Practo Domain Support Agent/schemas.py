"""Task 9 - Structured output schema every crew response must conform to.

The crew's final answer is validated against `CrewResponse` in code so a
malformed or unexpected response is rejected rather than passed to the user.
"""
from pydantic import BaseModel, Field


# The single shape every crew response must match (used as response_format).
class CrewResponse(BaseModel):
    answer: str                              # Final answer text shown to the user.
    grounded: bool                           # Whether the RAG answer was grounded.
    sources: list[str] = Field(default_factory=list)  # Parent doc_ids used.
    record_id: str | None = None             # Appointment looked up, if any.
    escalation_score: float | None = None    # Designed score in [0, 1], if any.
    escalate: bool = False                   # Whether escalation is recommended.


def validate_response(payload: dict) -> CrewResponse:
    """Validate a raw response dict against the schema (raises on mismatch)."""
    return CrewResponse.model_validate(payload)
