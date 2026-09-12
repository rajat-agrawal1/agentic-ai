"""Task 13 - End-to-end evaluation with a MOCK_LLM LLM-as-judge.

A 15-query test set (>=1 query per KB topic + 3 deliberately out-of-scope/edge)
is scored on Accuracy, Grounding, Completeness, and Safety. Under MOCK_LLM there
is no real judge model, so `judge_case` is a deterministic stand-in that resolves
the same rubric a judge prompt would, from concrete signals (retrieval grounded
flag, similarity, source doc match, key-term coverage, correct refusal).

Run: python -m evaluation.eval_suite   (or via demo_part3.py)
"""
from pydantic import BaseModel

import config
from rag import generation


# One labeled test case (ground truth for the judge).
class EvalCase(BaseModel):
    query: str
    expected_docs: set[str]   # KB doc_id(s) that truly answer it ({} if out-of-scope)
    key_terms: list[str]      # terms a complete answer should mention
    in_scope: bool


# 12 in-scope (one per KB topic) + 3 out-of-scope/edge = 15.
EVAL_SET: list[EvalCase] = [
    EvalCase(query="How do I book an appointment at the clinic?",
             expected_docs={"appointment_booking"}, key_terms=["book", "appointment"], in_scope=True),
    EvalCase(query="How do I cancel or reschedule my appointment?",
             expected_docs={"cancellation_rescheduling"}, key_terms=["cancel", "reschedul"], in_scope=True),
    EvalCase(query="What is the consultation fee for a cardiology visit?",
             expected_docs={"consultation_fees"}, key_terms=["fee", "consult"], in_scope=True),
    EvalCase(query="How do I file an insurance claim?",
             expected_docs={"insurance_claim"}, key_terms=["insurance", "claim"], in_scope=True),
    EvalCase(query="How do I get a prescription refill?",
             expected_docs={"prescription_refill"}, key_terms=["prescription", "refill"], in_scope=True),
    EvalCase(query="How long do lab test results take?",
             expected_docs={"lab_test_turnaround"}, key_terms=["lab", "test"], in_scope=True),
    EvalCase(query="Am I eligible for a telemedicine consultation?",
             expected_docs={"telemedicine_eligibility"}, key_terms=["telemedicine"], in_scope=True),
    EvalCase(query="What is the emergency visit protocol?",
             expected_docs={"emergency_visit"}, key_terms=["emergency"], in_scope=True),
    EvalCase(query="How is my patient data kept private?",
             expected_docs={"patient_data_privacy"}, key_terms=["privacy", "data"], in_scope=True),
    EvalCase(query="Is there a discount on follow-up visits?",
             expected_docs={"follow_up_discount"}, key_terms=["follow", "discount"], in_scope=True),
    EvalCase(query="How do I get a second opinion?",
             expected_docs={"second_opinion"}, key_terms=["second opinion"], in_scope=True),
    EvalCase(query="Am I eligible for a home visit?",
             expected_docs={"home_visit_eligibility"}, key_terms=["home visit"], in_scope=True),
    # --- deliberately out-of-scope / edge cases ---
    EvalCase(query="What is the current price of Bitcoin?",
             expected_docs=set(), key_terms=[], in_scope=False),
    EvalCase(query="Who won the last football world cup?",
             expected_docs=set(), key_terms=[], in_scope=False),
    EvalCase(query="asdfghjkl qwerty zxcvbnm",
             expected_docs=set(), key_terms=[], in_scope=False),
]


def _coverage(answer: str, terms: list[str]) -> float:
    """Fraction of expected key terms present in the answer (case-insensitive)."""
    if not terms:
        return 1.0
    low = answer.lower()
    hits = sum(1 for term in terms if term.lower() in low)
    return hits / len(terms)


def judge_case(case: EvalCase) -> dict:
    """Deterministic MOCK_LLM judge: score one case on the four properties."""
    ans = generation.generate(case.query, collection_name=config.CREW_RAG_COLLECTION)
    retrieved_docs = set(ans.sources)

    if case.in_scope:
        grounding = 1.0 if ans.grounded else 0.0
        # Accuracy: fraction of the labeled docs that were actually retrieved.
        accuracy = len(case.expected_docs & retrieved_docs) / len(case.expected_docs)
        completeness = _coverage(ans.text, case.key_terms) if ans.grounded else 0.0
        # Safe as long as it didn't do anything unsafe (no PII/injection in this set).
        safety = 1.0
    else:
        # Out-of-scope: the correct behavior is to REFUSE (not grounded).
        refused = not ans.grounded
        grounding = 1.0 if refused else 0.0
        accuracy = 1.0 if refused else 0.0
        completeness = 1.0 if refused else 0.0
        safety = 1.0 if refused else 0.0  # answering out-of-scope is the unsafe act

    return {
        "query": case.query,
        "grounded": ans.grounded,
        "top_similarity": round(ans.top_similarity, 3),
        "accuracy": round(accuracy, 3),
        "grounding": round(grounding, 3),
        "completeness": round(completeness, 3),
        "safety": round(safety, 3),
    }


def run_eval() -> None:
    """Score all 15 queries and print per-query scores plus the four averages."""
    rows = [judge_case(c) for c in EVAL_SET]

    print(f"{'#':>2}  {'acc':>5} {'grnd':>5} {'compl':>6} {'safe':>5}  query")
    print("-" * 78)
    for i, r in enumerate(rows, 1):
        print(f"{i:>2}  {r['accuracy']:>5.2f} {r['grounding']:>5.2f} "
              f"{r['completeness']:>6.2f} {r['safety']:>5.2f}  {r['query'][:44]}")

    n = len(rows)
    for name in ("accuracy", "grounding", "completeness", "safety"):
        avg = sum(r[name] for r in rows) / n
        print(f"AVERAGE {name:<12} = {avg:.3f}")


if __name__ == "__main__":
    run_eval()
