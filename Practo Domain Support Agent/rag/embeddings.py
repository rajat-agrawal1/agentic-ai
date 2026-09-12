"""SentenceTransformers embedding wrapper (free, local, cosine-normalized)."""
import functools

import config


@functools.lru_cache(maxsize=1)  # Load the model once and reuse it (it is expensive).
def _model():
    # Lazy import so merely importing this module stays cheap.
    from sentence_transformers import SentenceTransformer

    # config.EMBEDDING_MODEL is a local folder if present, else the Hub name.
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    """Return L2-normalized embeddings so inner product == cosine similarity."""
    model = _model()
    # normalize_embeddings=True -> every vector has length 1, so the dot product
    # equals cosine similarity (what ChromaDB compares on).
    vectors = model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )
    return vectors.tolist()  # Chroma wants plain Python lists, not numpy arrays.
