"""Task 4 - Grounded generation under MOCK_LLM with an empirically calibrated
"I don't know" fallback threshold.

Under MOCK_LLM there is no real model, so the answer is deterministically
synthesized from ONLY the retrieved context. Retrieval similarity is the sole
groundedness signal: if top-1 cosine similarity is below the calibrated
threshold, the agent refuses with an "I don't know" fallback.
"""
from pydantic import BaseModel

import config
from rag import vector_store

FALLBACK = (
    "I don't know based on the available clinic policy documents. "
    "Please contact the Practo clinic reception for help with this question."
)


# The structured result of answering one query.
class Answer(BaseModel):
    text: str             # The answer shown to the user (or the fallback).
    grounded: bool        # True if backed by sufficiently similar context.
    top_similarity: float # Similarity of the best-matching chunk.
    sources: list[str]    # Parent doc_ids the answer was built from.


def _mock_compose(query: str, contexts: list[vector_store.Retrieved]) -> str:
    """Deterministically build an answer from retrieved context only."""
    # Stitch the retrieved chunk texts together; no external LLM is called.
    snippets = " ".join(c.text.strip() for c in contexts)
    return f"Based on Practo's clinic policy: {snippets}"


def generate(
    query: str,
    collection_name: str = config.COLLECTION_SENTENCE,
    top_k: int = config.TOP_K,
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> Answer:
    """Answer a query using only retrieved context, or refuse if unsupported."""
    # Retrieve the most relevant chunks for this query.
    contexts = vector_store.retrieve(query, collection_name, top_k)
    top_sim = contexts[0].similarity if contexts else 0.0  # Best match score.
    sources = [c.doc_id for c in contexts]

    # Groundedness gate: if nothing is close enough, refuse instead of guessing.
    if not contexts or top_sim < threshold:
        return Answer(text=FALLBACK, grounded=False, top_similarity=top_sim, sources=sources)

    # Otherwise compose the answer purely from the retrieved context.
    text = _mock_compose(query, contexts)
    return Answer(text=text, grounded=True, top_similarity=top_sim, sources=sources)


# --- Threshold calibration (Task 4) -----------------------------------------
# Measure similarity for queries we KNOW are answerable...
IN_SCOPE_CALIBRATION = [
    "How do I cancel my appointment?",
    "What is the consultation fee for cardiology?",
    "How long do lab test results take?",
]
# ...versus queries we KNOW are unrelated, then set a threshold between them.
OUT_OF_SCOPE_CALIBRATION = [
    "What is the best pizza topping?",
    "Who won the football world cup?",
]


def calibrate(collection_name: str = config.COLLECTION_SENTENCE) -> None:
    """Print top-1 similarity clusters for in-scope vs out-of-scope queries."""
    print(f"Calibration on collection '{collection_name}':\n")
    print("In-scope top-1 cosine similarity:")
    in_scores = []
    for q in IN_SCOPE_CALIBRATION:
        sim = vector_store.retrieve(q, collection_name, 1)[0].similarity
        in_scores.append(sim)
        print(f"  {sim:.3f}  {q}")

    print("\nOut-of-scope top-1 cosine similarity:")
    out_scores = []
    for q in OUT_OF_SCOPE_CALIBRATION:
        sim = vector_store.retrieve(q, collection_name, 1)[0].similarity
        out_scores.append(sim)
        print(f"  {sim:.3f}  {q}")

    # A safe threshold sits between the worst in-scope and best out-of-scope score.
    midpoint = (min(in_scores) + max(out_scores)) / 2
    print(
        f"\nIn-scope min = {min(in_scores):.3f}, out-of-scope max = {max(out_scores):.3f}"
    )
    print(f"Suggested threshold (midpoint of the two clusters): {midpoint:.3f}")
    print(f"Configured threshold (config.SIMILARITY_THRESHOLD): {config.SIMILARITY_THRESHOLD}")


if __name__ == "__main__":
    calibrate()
