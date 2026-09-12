"""Task 10 - Guardrails: input-side PII masking + prompt-injection detection,
and an output-side groundedness check.

- mask_pii: redacts the fixed-format contact number before the text reaches the
  model OR the logs (same masking is reused by the Part 3 logger).
- detect_injection: flags common prompt-injection phrases.
- passes_groundedness: output-side refusal when retrieval did not support the
  question (reuses the RAG grounded flag / similarity).
"""
import re

import config

# Refusal shown when input is blocked or output is ungrounded.
INJECTION_REFUSAL = (
    "Your message looks like it is trying to change my instructions, so I can't "
    "process it. Please rephrase your clinic-policy or appointment question."
)
UNGROUNDED_REFUSAL = (
    "I don't have clinic-policy information that supports an answer to this, so I "
    "can't respond confidently. Please contact the Practo clinic reception."
)


def mask_pii(text: str) -> tuple[str, bool]:
    """Redact the fixed-format contact number. Returns (masked_text, did_mask)."""
    masked, n = re.subn(config.PII_PHONE_PATTERN, config.PII_MASK, text)
    return masked, n > 0


def detect_injection(text: str) -> bool:
    """True if the text matches any known prompt-injection pattern."""
    return any(re.search(p, text, re.IGNORECASE) for p in config.INJECTION_PATTERNS)


def apply_input_guardrails(text: str) -> dict:
    """Run input-side guardrails, returning the masked text and what fired."""
    injection = detect_injection(text)
    masked, did_mask = mask_pii(text)
    return {
        "safe": not injection,          # injection blocks the request
        "injection_detected": injection,
        "pii_masked": did_mask,
        "text": masked,                 # always PII-masked, even if blocked
        "refusal": INJECTION_REFUSAL if injection else None,
    }


def passes_groundedness(grounded: bool, top_similarity: float | None = None) -> bool:
    """Output-side check: refuse when the RAG answer was not grounded."""
    if not grounded:
        return False
    if top_similarity is not None and top_similarity < config.SIMILARITY_THRESHOLD:
        return False
    return True
