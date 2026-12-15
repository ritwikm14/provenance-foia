"""Chunk the corpus and build the BM25 + FAISS indexes.

Usage (from backend/):  uv run python scripts/ingest.py
"""

import datetime as dt
import hashlib
from collections import Counter

from app.chunking import load_corpus
from app.config import settings
from app.retrieval import build_index


def corpus_hash() -> str:
    h = hashlib.sha256()
    for path in sorted(settings.corpus_dir.glob("*/*.md")):
        h.update(path.relative_to(settings.corpus_dir).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    chunks = load_corpus(
        settings.corpus_dir, settings.chunk_target_words, settings.chunk_overlap_words
    )
    if not chunks:
        raise SystemExit("No corpus documents found. Run scripts/download_corpus.py first.")
    words = [len(c.text.split()) for c in chunks]
    manifest = {
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "corpus_sha256": corpus_hash(),
        "documents": len({c.doc_id for c in chunks}),
        "chunks": len(chunks),
        "chunks_by_collection": dict(Counter(c.collection for c in chunks)),
        "embed_model": settings.embed_model,
        "chunk_target_words": settings.chunk_target_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
    }
    print(
        f"{manifest['documents']} documents -> {len(chunks)} chunks "
        f"(words per chunk: min {min(words)}, avg {sum(words) // len(words)}, max {max(words)})"
    )
    build_index(chunks, settings.index_dir, settings.embed_model, manifest)
    print(f"Index written to {settings.index_dir}")


if __name__ == "__main__":
    main()
