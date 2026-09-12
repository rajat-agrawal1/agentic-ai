"""Task 16 - In-memory response cache for the grounded-generation step.

Keyed by normalized query text. A repeated identical query returns the cached
answer and skips the underlying generation call. Counters give before/after
evidence that a cache hit avoids the redundant call.
"""
import config

# query-normalized -> cached Answer
_CACHE: dict = {}
# Evidence counters: underlying generation calls actually made, plus hits/misses.
_STATS = {"underlying_calls": 0, "hits": 0, "misses": 0}


def _normalize(query: str) -> str:
    """Collapse whitespace and case so trivially different queries share a key."""
    return " ".join(query.lower().split())


def reset() -> None:
    """Clear the cache and counters (used to show before/after evidence)."""
    _CACHE.clear()
    _STATS.update(underlying_calls=0, hits=0, misses=0)


def stats() -> dict:
    return dict(_STATS)


def cached_generate(query: str, collection_name: str = config.CREW_RAG_COLLECTION):
    """Return a grounded answer, served from cache on a repeated query."""
    key = _normalize(query)
    if key in _CACHE:
        _STATS["hits"] += 1
        return _CACHE[key]

    _STATS["misses"] += 1
    _STATS["underlying_calls"] += 1  # a real generation call is about to happen
    from rag import generation  # lazy: needs the embedding model

    answer = generation.generate(query, collection_name=collection_name)
    _CACHE[key] = answer
    return answer
