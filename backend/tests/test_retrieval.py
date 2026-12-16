from pathlib import Path

import pytest

from app.config import settings
from app.models import Chunk
from app.retrieval import HybridRetriever, build_index

TEXTS = {
    "fees": "Agencies may waive fees when disclosure is in the public interest, such as for news media.",
    "privacy": "Exemption 6 protects personnel and medical files whose release would invade privacy.",
    "deadline": "An agency shall determine within twenty working days whether to comply with a request.",
    "appeals": "A requester may file an administrative appeal of an adverse determination.",
}


@pytest.fixture(scope="module")
def retriever(tmp_path_factory) -> HybridRetriever:
    index_dir: Path = tmp_path_factory.mktemp("index")
    chunks = [
        Chunk(
            chunk_id=f"{k}#0000",
            doc_id=k,
            title=k,
            collection="agency" if k == "appeals" else "guidance",
            text=t,
        )
        for k, t in TEXTS.items()
    ]
    build_index(chunks, index_dir, settings.embed_model, {"test": True})
    return HybridRetriever(index_dir, settings.embed_model, rerank_model=None)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("fee waiver for journalists", "fees"),
        ("are medical records private", "privacy"),
        ("how many days does the agency have to answer", "deadline"),
    ],
)
def test_hybrid_search_finds_relevant_chunk(retriever, query, expected):
    assert retriever.search(query, k=1, rerank=False)[0].chunk.doc_id == expected


def test_each_mode_returns_ranks_it_used(retriever):
    (bm25_only,) = retriever.search("administrative appeal", k=1, use_dense=False, rerank=False)
    assert bm25_only.chunk.doc_id == "appeals"
    assert bm25_only.bm25_rank == 1 and bm25_only.dense_rank is None


def test_reranker_sees_the_title_not_just_the_text(retriever):
    # Regression: reranking on text alone could not tell near-identical agency regulations
    # apart, because the agency's name is only in the title.
    class SpyReranker:
        seen: list[str] = []

        def predict(self, pairs):
            self.seen.extend(text for _, text in pairs)
            return [float(len(text)) for _, text in pairs]

    spy = SpyReranker()
    retriever.reranker = spy
    try:
        retriever.search("fee waiver", k=1, rerank=True)
    finally:
        retriever.reranker = None
    assert spy.seen and all(
        text.startswith(("fees\n", "privacy\n", "deadline\n", "appeals\n")) for text in spy.seen
    )


def test_collection_filter_keeps_only_that_collection(retriever):
    # Even when another collection's chunk matches the query far better.
    hits = retriever.search("twenty working days to comply", k=4, collections={"agency"})
    assert [h.chunk.doc_id for h in hits] == ["appeals"]
    assert retriever.search("twenty working days to comply", k=1)[0].chunk.doc_id == "deadline"


def test_requires_at_least_one_retriever(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", use_bm25=False, use_dense=False)
