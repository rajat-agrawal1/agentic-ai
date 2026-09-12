"""Task 3 - Two chunking strategies: fixed-size-with-overlap and sentence-based.

Each chunk carries its parent doc_id so Task 5 can map chunks back to
documents for precision/recall scoring.
"""
import functools
import re

from pydantic import BaseModel

import config
from rag.kb import Document


# A single chunk of a document plus a back-pointer to its parent document.
class Chunk(BaseModel):
    chunk_id: str  # Unique id, e.g. "lab_test_turnaround::fixed::0".
    doc_id: str    # Parent document id (used for Task 5 precision/recall).
    text: str      # The chunk text that gets embedded.


def _split_sentences(text: str) -> list[str]:
    # Split on sentence-ending punctuation followed by whitespace.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


@functools.lru_cache(maxsize=1)  # Build the splitter (and load its tokenizer) once.
def _fixed_splitter():
    # Imported lazily so the heavy dependency only loads when chunking runs.
    from langchain_text_splitters import SentenceTransformersTokenTextSplitter

    # Splits on the embedding model's OWN tokenizer, so chunk sizes line up with
    # the model's token budget rather than arbitrary character counts.
    return SentenceTransformersTokenTextSplitter(
        model_name=config.EMBEDDING_MODEL_HF,
        tokens_per_chunk=config.FIXED_CHUNK_TOKENS,
        chunk_overlap=config.FIXED_CHUNK_OVERLAP_TOKENS,
    )


def fixed_size_chunks(docs: list[Document]) -> list[Chunk]:
    """Token-based fixed-size windows with overlap, using the embedding model's
    own tokenizer (langchain SentenceTransformersTokenTextSplitter)."""
    splitter = _fixed_splitter()
    chunks: list[Chunk] = []
    for doc in docs:
        # Each document becomes several overlapping fixed-size token windows.
        for idx, piece in enumerate(splitter.split_text(doc.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::fixed::{idx}",
                    doc_id=doc.doc_id,
                    text=piece,
                )
            )
    return chunks


def sentence_chunks(docs: list[Document]) -> list[Chunk]:
    """Second strategy: one chunk per sentence."""
    chunks: list[Chunk] = []
    for doc in docs:
        # Split the document into sentences; each sentence becomes its own chunk.
        for idx, sentence in enumerate(_split_sentences(doc.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::sentence::{idx}",
                    doc_id=doc.doc_id,
                    text=sentence,
                )
            )
    return chunks
