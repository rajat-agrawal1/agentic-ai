"""Load the knowledge-base documents from disk."""
import glob
import os

from pydantic import BaseModel

import config


# A single knowledge-base document loaded from a .md file.
class Document(BaseModel):
    doc_id: str  # Filename stem, e.g. "cancellation_rescheduling".
    text: str    # Full document text.


def load_documents(kb_dir: str = config.KB_DIR) -> list[Document]:
    """Return every .md knowledge-base document, keyed by filename stem."""
    docs: list[Document] = []
    # sorted() keeps document order stable across runs/machines.
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.md"))):
        # Use the filename (without .md) as the document id.
        doc_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
        if text:  # Skip empty files.
            docs.append(Document(doc_id=doc_id, text=text))
    return docs
