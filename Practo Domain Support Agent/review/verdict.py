"""Task 14 - The review verdict schema and its deterministic grounding logic.

Kept independent of Autogen so the review decision is unit-testable without the
framework. The Autogen Final-Editor agent emits this exact model via
output_content_type; mock_model_client.py fills it using compute_verdict().
"""
import re

from pydantic import BaseModel

import config


# The structured verdict the Final-Editor must return (brief-specified fields).
class ReviewVerdict(BaseModel):
    approved: bool       # True = draft accepted unchanged; False = it was revised
    final_answer: str    # the approved or revised answer
    reason: str          # why it was approved or what was changed


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _content_words(sentence: str) -> set[str]:
    # Words of 4+ letters approximate the "claim" content, ignoring short glue words.
    return set(re.findall(r"[a-z]{4,}", sentence.lower()))


def compute_verdict(draft: str, context: str,
                    min_support: float = config.REVIEW_MIN_SUPPORT) -> ReviewVerdict:
    """Approve a draft whose every sentence is supported by the retrieved
    context, else revise it by dropping the unsupported claim(s)."""
    ctx = context.lower()
    sentences = _sentences(draft)
    unsupported = []
    for s in sentences:
        words = _content_words(s)
        if not words:
            continue
        supported = sum(1 for w in words if w in ctx)
        if supported / len(words) < min_support:  # too little overlap -> ungrounded
            unsupported.append(s)

    if not unsupported:
        return ReviewVerdict(
            approved=True,
            final_answer=draft.strip(),
            reason="All claims in the draft are supported by the retrieved context.",
        )

    kept = [s for s in sentences if s not in unsupported]
    return ReviewVerdict(
        approved=False,
        final_answer=" ".join(kept).strip(),
        reason="Removed unsupported claim(s): " + " | ".join(unsupported),
    )
