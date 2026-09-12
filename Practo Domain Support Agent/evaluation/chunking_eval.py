"""Task 5 - Document-level precision/recall comparison of the two chunking
strategies on the same query set.

For each query we retrieve top-k chunks, map them back to their parent
documents, dedup, and score against a hand-labeled set of relevant documents.
Per-query arithmetic is printed for both collections.
"""
from pydantic import BaseModel

import config
from rag import vector_store


# A test query paired with the doc id(s) that genuinely answer it (ground truth).
class EvalQuery(BaseModel):
    query: str
    relevant_docs: set[str]


# The same >=5 in-scope queries used for the Task 4 demonstration, each labeled
# with the knowledge-base document(s) that truly answer it.
EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery(query="How do I cancel or reschedule my appointment?", relevant_docs={"cancellation_rescheduling"}),
    EvalQuery(query="What is the consultation fee for a cardiology visit?", relevant_docs={"consultation_fees"}),
    EvalQuery(query="How long does a lab test report take?", relevant_docs={"lab_test_turnaround"}),
    EvalQuery(query="Am I eligible for a telemedicine consultation?", relevant_docs={"telemedicine_eligibility"}),
    EvalQuery(query="How do I get a prescription refill?", relevant_docs={"prescription_refill"}),
    EvalQuery(query="Do I get a discount on a follow-up visit?", relevant_docs={"follow_up_discount"}),
]


def _retrieved_docs(query: str, collection: str, top_k: int) -> list[str]:
    """Parent doc_ids for the top-k chunks, deduped, order preserved."""
    # Multiple chunks can share a parent doc, so dedup to score at DOC level.
    seen: list[str] = []
    for r in vector_store.retrieve(query, collection, top_k):
        if r.doc_id not in seen:
            seen.append(r.doc_id)
    return seen


def evaluate_collection(collection: str, top_k: int = config.TOP_K) -> tuple[float, float]:
    """Print per-query precision/recall for one collection and return the means."""
    print(f"\n=== Collection: {collection} (top_k={top_k}) ===")
    p_sum = r_sum = 0.0
    for eq in EVAL_QUERIES:
        retrieved = _retrieved_docs(eq.query, collection, top_k)
        hits = [d for d in retrieved if d in eq.relevant_docs]  # Correct docs retrieved.
        # precision = correct / retrieved ; recall = correct / all-relevant.
        precision = len(hits) / len(retrieved) if retrieved else 0.0
        recall = len(hits) / len(eq.relevant_docs) if eq.relevant_docs else 0.0
        p_sum += precision
        r_sum += recall
        print(f"\nQ: {eq.query}")
        print(f"  relevant docs : {sorted(eq.relevant_docs)}")
        print(f"  retrieved docs: {retrieved}")
        print(f"  hits          : {hits}")
        print(
            f"  precision = {len(hits)}/{len(retrieved)} = {precision:.3f}   "
            f"recall = {len(hits)}/{len(eq.relevant_docs)} = {recall:.3f}"
        )
    n = len(EVAL_QUERIES)
    mean_p, mean_r = p_sum / n, r_sum / n
    print(f"\nMean precision = {mean_p:.3f}   Mean recall = {mean_r:.3f}")
    return mean_p, mean_r


def main() -> None:
    fixed_p, fixed_r = evaluate_collection(config.COLLECTION_FIXED)
    sent_p, sent_r = evaluate_collection(config.COLLECTION_SENTENCE)

    print("\n=== Summary ===")
    print(f"fixed-overlap : precision={fixed_p:.3f}  recall={fixed_r:.3f}")
    print(f"sentence      : precision={sent_p:.3f}  recall={sent_r:.3f}")


if __name__ == "__main__":
    main()
