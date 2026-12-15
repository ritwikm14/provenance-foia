from pathlib import Path

from app.chunking import chunk_document, load_corpus, parse_document

META = {"title": "Test Doc", "collection": "guidance", "citation": "Test cite"}


def words(n: int, start: int = 0) -> str:
    return " ".join(f"w{i}" for i in range(start, start + n)) + "."


def test_parse_document_reads_front_matter(tmp_path: Path):
    p = tmp_path / "doc.md"
    p.write_text("---\nid: doc\ntitle: A: B\n---\n\nBody text.", encoding="utf-8")
    meta, body = parse_document(p)
    assert meta == {"id": "doc", "title": "A: B"}
    assert body == "Body text."


def test_chunks_respect_target_size_and_overlap():
    body = " ".join(f"Sentence {i} {words(20, i * 100)}" for i in range(10))
    chunks = chunk_document("d", META, body, target_words=50, overlap_words=25)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 50 for c in chunks)
    first_last_sentence = chunks[0].text.split("Sentence")[-1]
    assert first_last_sentence in chunks[1].text  # overlap carries the tail forward


def test_headings_start_new_chunks_and_set_section():
    body = f"## § 1 Scope\n\n{words(10)}\n\n## § 2 Fees\n\n{words(10, 50)}"
    chunks = chunk_document("d", META, body, target_words=200, overlap_words=20)
    assert [c.section for c in chunks] == ["§ 1 Scope", "§ 2 Fees"]
    assert "w50" not in chunks[0].text


def test_page_markers_are_tracked_not_embedded():
    body = f"[[page 1]]\nFirst. {words(5)}\n\n[[page 2]]\nSecond. {words(5, 10)}"
    (chunk,) = chunk_document("d", META, body, target_words=200, overlap_words=20)
    assert (chunk.page_start, chunk.page_end) == (1, 2)
    assert "[[page" not in chunk.text


def test_overlong_sentence_is_split():
    chunks = chunk_document("d", META, words(130), target_words=50, overlap_words=0)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert sum(len(c.text.split()) for c in chunks) == 130


def test_load_corpus_uses_folder_as_collection(tmp_path: Path):
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "memo-1.md").write_text("---\ntitle: Memo\n---\nHello there.")
    (chunk,) = load_corpus(tmp_path, 200, 20)
    assert (chunk.doc_id, chunk.collection, chunk.chunk_id) == ("memo-1", "records", "memo-1#0000")
