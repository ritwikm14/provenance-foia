"""Hybrid retrieval: BM25 + dense embeddings, fused with RRF, then cross-encoder reranking."""

import json
from pathlib import Path

import bm25s
import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.models import Chunk, RetrievedPassage
from app.text import tokenize

# bge-*-v1.5 models expect this prefix on queries (not on passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60


def build_index(chunks: list[Chunk], index_dir: Path, embed_model: str, manifest: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    texts = [c.embedding_text() for c in chunks]

    bm25 = bm25s.BM25()
    bm25.index(tokenize(texts), show_progress=False)
    bm25.save(str(index_dir / "bm25"))

    encoder = SentenceTransformer(embed_model, device="cpu")
    vectors = encoder.encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    dense = faiss.IndexFlatIP(vectors.shape[1])
    dense.add(vectors)
    faiss.write_index(dense, str(index_dir / "dense.faiss"))

    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class HybridRetriever:
    def __init__(self, index_dir: Path, embed_model: str, rerank_model: str | None):
        with (index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            self.chunks = [Chunk.model_validate_json(line) for line in f]
        self.manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.bm25 = bm25s.BM25.load(str(index_dir / "bm25"))
        self.dense = faiss.read_index(str(index_dir / "dense.faiss"))
        self.encoder = SentenceTransformer(embed_model, device="cpu")
        self.reranker = CrossEncoder(rerank_model, device="cpu") if rerank_model else None

    def _bm25_ranks(self, query: str, n: int) -> list[int]:
        ids, _ = self.bm25.retrieve(
            tokenize(query), k=min(n, len(self.chunks)), show_progress=False
        )
        return [int(i) for i in ids[0]]

    def _dense_ranks(self, query: str, n: int) -> list[int]:
        q = self.encoder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        _, ids = self.dense.search(q.astype(np.float32), min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def search(
        self,
        query: str,
        k: int = 8,
        candidates: int = 50,
        use_bm25: bool = True,
        use_dense: bool = True,
        rerank: bool = True,
        collections: set[str] | None = None,
    ) -> list[RetrievedPassage]:
        """collections, if given, limits the search to chunks from those corpus collections."""
        if not (use_bm25 or use_dense):
            raise ValueError("enable at least one of use_bm25 / use_dense")
        # With a filter, rank everything and keep the allowed chunks: the allowed set can be
        # small (one agency's rules) and would rarely survive a top-50 cut of the whole corpus.
        n = len(self.chunks) if collections else candidates

        def allowed(ranks: list[int]) -> list[int]:
            if not collections:
                return ranks
            return [i for i in ranks if self.chunks[i].collection in collections][:candidates]

        bm25_ranks = allowed(self._bm25_ranks(query, n)) if use_bm25 else []
        dense_ranks = allowed(self._dense_ranks(query, n)) if use_dense else []

        fused: dict[int, float] = {}
        for ranks in (bm25_ranks, dense_ranks):
            for rank, idx in enumerate(ranks):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        pool = sorted(fused, key=fused.get, reverse=True)[:candidates]

        bm25_pos = {idx: r + 1 for r, idx in enumerate(bm25_ranks)}
        dense_pos = {idx: r + 1 for r, idx in enumerate(dense_ranks)}
        results = [
            RetrievedPassage(
                chunk=self.chunks[idx],
                score=fused[idx],
                bm25_rank=bm25_pos.get(idx),
                dense_rank=dense_pos.get(idx),
            )
            for idx in pool
        ]

        if rerank and self.reranker and results:
            # Rerank on title | section + text, like search itself: agency regulations are
            # near-identical and the agency's name is only in the title. Text alone cost
            # 10.5 points of recall@4 (eval/RESULTS.md, "Reranker").
            scores = self.reranker.predict([(query, r.chunk.embedding_text()) for r in results])
            for r, s in zip(results, scores, strict=True):
                r.rerank_score = float(s)
                r.score = float(s)
            results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
