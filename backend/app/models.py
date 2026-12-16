from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings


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


class InformationNeed(BaseModel):
    id: str = Field(description='Short id such as "N1".')
    question: str = Field(description="One specific question the response must answer.")


class ProposedClaim(BaseModel):
    """What the LLM proposes; nothing here is trusted until verified."""

    need_id: str
    passage_id: str
    quote: str = Field(description="Contiguous text copied exactly from the passage.")
    claim: str = Field(description="One sentence stating only what the quote says.")


class ClaimProposals(BaseModel):
    claims: list[ProposedClaim] = Field(max_length=12)


class QuoteMatch(BaseModel):
    status: Literal["exact", "near", "not_found", "too_short"]
    score: float
    source_text: str | None = None
    start: int | None = None
    end: int | None = None

    @property
    def found(self) -> bool:
        return self.status in ("exact", "near")


ClaimStatus = Literal["supported", "weak", "rejected"]


class VerifiedClaim(BaseModel):
    id: str
    need_id: str
    claim: str
    status: ClaimStatus
    reason: str
    chunk_id: str | None = None
    source: str | None = None
    quote: str | None = Field(None, description="Text taken from the source, not from the model.")
    quote_match: Literal["exact", "near", "not_found", "too_short"] | None = None
    entailment: float | None = None
    contradiction: float | None = None
    relevance: float | None = None
    agency: bool = Field(False, description="The quote comes from the agency's own rules.")

    def premise(self) -> str:
        """The quote as the NLI model should read it.

        Agency rules say "the Bureau"; without being told who that is, the NLI model rejects
        a faithful claim that names the agency (e = 0.001; with this prefix 0.997).
        """
        if not self.quote or not self.agency:
            return self.quote or ""
        return f"{settings.agency_name} ({settings.agency_short}) rules: {self.quote}"
