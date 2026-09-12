"""Task 7 - RAG lookup tool wrapping the Part 1 grounded-generation core.

Exposes the knowledge-base retrieval + grounded answer (from rag/generation.py)
as a single callable the crew's Retrieval Agent can use. It always queries the
Part 1 recommended collection (kb_sentence) so retrieval behavior is fixed.
"""
import config
from rag import generation


def rag_answer(query: str) -> dict:
    """Retrieve from the recommended collection and return a grounded answer."""
    ans = generation.generate(query, collection_name=config.CREW_RAG_COLLECTION)
    return {
        "answer": ans.text,
        "grounded": ans.grounded,
        "top_similarity": round(ans.top_similarity, 3),
        "sources": ans.sources,
    }
