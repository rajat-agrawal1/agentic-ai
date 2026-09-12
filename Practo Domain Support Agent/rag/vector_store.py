"""Task 3 - Index each chunking strategy into its own ChromaDB collection,
and retrieve top-k chunks with cosine similarity.
"""
from pydantic import BaseModel

import config
from rag import chunking, embeddings
from rag.kb import Document, load_documents


# One retrieval hit: the matched chunk plus how similar it was to the query.
class Retrieved(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    similarity: float  # cosine similarity in [-1, 1]; higher = closer match.


def _client():
    # PersistentClient stores the index on disk so it survives between runs.
    import chromadb

    return chromadb.PersistentClient(path=config.CHROMA_DIR)


def _index_collection(client, name: str, chunks: list[chunking.Chunk]) -> None:
    """Embed `chunks` and upsert them into the named collection."""
    # Tell Chroma to compare vectors using cosine distance.
    collection = client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )
    # Embed every chunk's text in one batch.
    vectors = embeddings.embed([c.text for c in chunks])
    # upsert = insert-or-update, so re-running the indexer is safe/idempotent.
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id} for c in chunks],  # Keep parent doc for Task 5.
    )


def build_index(docs: list[Document] | None = None) -> None:
    """(Re)build both ChromaDB collections from the knowledge base."""
    docs = docs if docs is not None else load_documents()  # Load KB if not supplied.
    client = _client()
    # One collection per chunking strategy so Task 5 can compare them fairly.
    _index_collection(client, config.COLLECTION_FIXED, chunking.fixed_size_chunks(docs))
    _index_collection(client, config.COLLECTION_SENTENCE, chunking.sentence_chunks(docs))


def add_document(doc_id: str, text: str) -> int:
    """Task 11 - Add one new document to the live kb_sentence collection.

    Sentence-chunks the text and upserts it into the collection the crew uses,
    so a new policy becomes retrievable without a full rebuild. Returns the
    number of chunks indexed.
    """
    doc = Document(doc_id=doc_id, text=text)
    chunks = chunking.sentence_chunks([doc])
    _index_collection(_client(), config.COLLECTION_SENTENCE, chunks)
    return len(chunks)


def retrieve(query: str, collection_name: str, top_k: int = config.TOP_K) -> list[Retrieved]:
    """Return the top-k chunks for a query from the given collection."""
    client = _client()
    collection = client.get_collection(collection_name)
    # Embed the query with the SAME model used to index the chunks.
    query_vec = embeddings.embed([query])[0]
    # Ask Chroma for the closest chunks plus their distances/metadata.
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieved: list[Retrieved] = []
    # Chroma wraps each field in a list-per-query; [0] unwraps our single query.
    ids = result["ids"][0]
    docs_out = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    for cid, text, meta, dist in zip(ids, docs_out, metas, dists):
        retrieved.append(
            Retrieved(
                chunk_id=cid,
                doc_id=str(meta.get("doc_id", "")),
                text=text,
                # Chroma returns cosine DISTANCE; convert it to similarity.
                similarity=1.0 - float(dist),
            )
        )
    return retrieved


# Quick manual smoke test: build the index and run one sample query.
if __name__ == "__main__":
    build_index()
    for r in retrieve("How much does a cardiology consultation cost?", config.COLLECTION_SENTENCE):
        print(f"{r.similarity:.3f}  [{r.doc_id}]  {r.text[:70]}")
