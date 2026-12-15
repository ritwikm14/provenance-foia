"""Split corpus markdown into section-aware, page-tracked chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

from app.models import Chunk

HEADING = re.compile(r"^#{1,6}\s+(.*)$")
PAGE = re.compile(r"^\[\[page (\d+)\]\]$")
# Split after sentence-ending punctuation; keeps citations like "5 U.S.C. § 552(b)(6)" mostly intact
# because the next token must start with an uppercase letter, quote or parenthesis.
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(\[])")


@dataclass
class _Unit:
    text: str
    page: int | None

    @property
    def words(self) -> int:
        return len(self.text.split())


def parse_document(path: Path) -> tuple[dict[str, str], str]:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        return {}, raw
    header, body = raw[4:].split("\n---\n", 1)
    meta = {}
    for line in header.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def _sentences(line: str, page: int | None, max_words: int) -> list[_Unit]:
    units = []
    for sent in SENTENCE_BREAK.split(line):
        words = sent.split()
        for i in range(0, len(words), max_words):
            units.append(_Unit(" ".join(words[i : i + max_words]), page))
    return units


def chunk_document(
    doc_id: str, meta: dict[str, str], body: str, target_words: int, overlap_words: int
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[_Unit] = []
    section = ""
    page: int | None = None

    def flush() -> None:
        if not current:
            return
        pages = [u.page for u in current if u.page is not None]
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{len(chunks):04d}",
                doc_id=doc_id,
                title=meta.get("title", doc_id),
                collection=meta.get("collection", ""),
                citation=meta.get("citation", ""),
                section=section,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                text=" ".join(u.text for u in current),
            )
        )

    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if m := PAGE.match(line):
            page = int(m.group(1))
            continue
        if m := HEADING.match(line):
            flush()
            current = []
            section = m.group(1)
            continue
        for unit in _sentences(line, page, target_words):
            if current and sum(u.words for u in current) + unit.words > target_words:
                flush()
                tail: list[_Unit] = []
                for prev in reversed(current):
                    if sum(u.words for u in tail) + prev.words > overlap_words:
                        break
                    tail.insert(0, prev)
                current = tail
            current.append(unit)
    flush()
    return chunks


def load_corpus(corpus_dir: Path, target_words: int, overlap_words: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*/*.md")):
        meta, body = parse_document(path)
        meta.setdefault("collection", path.parent.name)
        chunks.extend(chunk_document(path.stem, meta, body, target_words, overlap_words))
    return chunks
