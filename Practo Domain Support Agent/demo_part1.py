"""Part 1 end-to-end demo: build the index, calibrate the fallback threshold,
run grounded generation on >=5 in-scope queries plus 1 out-of-scope query, and
compare both chunking strategies.

Run: python demo_part1.py
"""
import config
from evaluation import chunking_eval
from rag import generation, vector_store

# >=5 questions the knowledge base CAN answer (should be grounded).
IN_SCOPE_DEMO = [
    "How do I cancel or reschedule my appointment?",
    "What is the consultation fee for a cardiology visit?",
    "How long does a lab test report take?",
    "Am I eligible for a telemedicine consultation?",
    "How do I get a prescription refill?",
]
# A question the KB CANNOT answer (must trigger the "I don't know" fallback).
OUT_OF_SCOPE_DEMO = "What is the current price of Bitcoin?"


def main() -> None:
    print("=" * 70)
    print("STEP 1: Build ChromaDB collections (both chunking strategies)")
    print("=" * 70)
    vector_store.build_index()
    print("Index built.\n")

    print("=" * 70)
    print("STEP 2: Calibrate the 'I don't know' threshold")
    print("=" * 70)
    generation.calibrate(config.COLLECTION_SENTENCE)

    print("\n" + "=" * 70)
    print("STEP 3: Grounded generation (in-scope)")
    print("=" * 70)
    for q in IN_SCOPE_DEMO:
        ans = generation.generate(q)
        print(f"\nQ: {q}")
        print(f"  grounded={ans.grounded}  top_sim={ans.top_similarity:.3f}  sources={ans.sources}")
        print(f"  A: {ans.text}")

    print("\n" + "=" * 70)
    print("STEP 4: Grounded generation (out-of-scope -> fallback)")
    print("=" * 70)
    ans = generation.generate(OUT_OF_SCOPE_DEMO)
    print(f"\nQ: {OUT_OF_SCOPE_DEMO}")
    print(f"  grounded={ans.grounded}  top_sim={ans.top_similarity:.3f}")
    print(f"  A: {ans.text}")

    print("\n" + "=" * 70)
    print("STEP 5: Chunking strategy comparison (precision/recall)")
    print("=" * 70)
    chunking_eval.main()


if __name__ == "__main__":
    main()
