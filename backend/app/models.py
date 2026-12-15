from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    collection: str
    citation: str = ""
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    text: str

    def embedding_text(self) -> str:
        """Text used for search: document and section titles give short chunks context."""
        header = " | ".join(p for p in (self.title, self.section) if p)
        return f"{header}\n{self.text}"


class RetrievedPassage(BaseModel):
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
