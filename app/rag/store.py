import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import Chunk, Document
from .chunking import chunk_text


def add_document(
    db: Session,
    tenant_id: int,
    filename: str,
    text: str,
    embedder,
    chunk_size: int,
    overlap: int,
) -> tuple[Document, int]:
    pieces = chunk_text(text, chunk_size, overlap)
    doc = Document(tenant_id=tenant_id, filename=filename)
    db.add(doc)
    db.flush()
    if pieces:
        vectors = embedder.embed(pieces)
        for i, (piece, vec) in enumerate(zip(pieces, vectors)):
            db.add(
                Chunk(
                    tenant_id=tenant_id,
                    document_id=doc.id,
                    ordinal=i,
                    text=piece,
                    embedding=vec.tolist(),
                )
            )
    db.commit()
    return doc, len(pieces)


def search(
    db: Session, tenant_id: int, query_vec: np.ndarray, top_k: int, min_score: float
) -> list[tuple[Chunk, Document, float]]:
    """Cosine-similarity search restricted to ONE tenant's chunks.

    The tenant filter is applied in the SQL query itself, so another tenant's
    data is never loaded. For large corpora, replace the numpy scan with
    pgvector (`ORDER BY embedding <=> :q LIMIT k`) keeping the same filter.
    """
    rows = db.execute(
        select(Chunk, Document)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.tenant_id == tenant_id)
    ).all()
    if not rows:
        return []
    matrix = np.array([c.embedding for c, _ in rows], dtype=np.float32)
    scores = matrix @ query_vec.astype(np.float32)
    order = np.argsort(-scores)[:top_k]
    return [(rows[i][0], rows[i][1], float(scores[i])) for i in order if scores[i] >= min_score]
