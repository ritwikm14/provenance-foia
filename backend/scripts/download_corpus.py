"""Download the public-domain FOIA guidance corpus and convert it to markdown.

Usage (from backend/):  uv run python scripts/download_corpus.py [--force]
Raw files go to data/raw/ (not committed); markdown goes to data/corpus/guidance/.
"""

import argparse
import datetime as dt
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from corpus_sources import ALL_SOURCES, Source
from pypdf import PdfReader

from app.config import settings

ECFR = "https://www.ecfr.gov/api/versioner/v1"
LICENSE = "Public domain (U.S. federal government work, 17 U.S.C. § 105)"
SHARE_LABELS = {"Facebook", "X", "Twitter", "LinkedIn", "Email", "Share", "Print"}
HEADERS = {"User-Agent": "foia-grounded-agent-corpus-builder/0.1 (academic research project)"}


def fetch(client: httpx.Client, url: str, dest: Path, force: bool) -> Path:
    if dest.exists() and not force:
        return dest
    resp = client.get(url)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def ecfr_dates(client: httpx.Client) -> dict[int, str]:
    titles = client.get(f"{ECFR}/titles.json").raise_for_status().json()["titles"]
    return {t["number"]: t["up_to_date_as_of"] for t in titles if t.get("up_to_date_as_of")}


def clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def pdf_to_markdown(path: Path) -> str:
    if not path.read_bytes()[:5] == b"%PDF-":
        raise ValueError("downloaded file is not a PDF")
    pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    # Running headers/footers repeat on most pages; drop lines seen on >30% of pages.
    line_counts = Counter(
        line.strip() for page in pages for line in set(page.splitlines()) if line.strip()
    )
    boilerplate = {line for line, n in line_counts.items() if n > max(3, 0.3 * len(pages))}
    out = []
    for i, page in enumerate(pages, start=1):
        kept = "\n".join(line for line in page.splitlines() if line.strip() not in boilerplate)
        body = clean(kept)
        body = re.sub(rf"^{i}\s+", "", body)  # printed page number at the top of the page
        if body:
            out.append(f"[[page {i}]]\n{body}")
    return "\n\n".join(out)


def _text(el: ET.Element) -> str:
    return clean("".join(el.itertext()))


def ecfr_to_markdown(path: Path, subpart: str | None) -> str:
    root = ET.parse(path).getroot()
    scope = root
    if subpart:
        matches = [d for d in root.iter("DIV6") if d.get("N") == subpart]
        if not matches:
            raise ValueError(f"subpart {subpart} not found")
        scope = matches[0]
    out = []
    head = root.find("HEAD")
    if head is not None:
        out.append(f"# {_text(head)}")
    if scope is not root and scope.find("HEAD") is not None:
        out.append(f"# {_text(scope.find('HEAD'))}")
    for section in scope.iter("DIV8"):
        sec_head = section.find("HEAD")
        out.append(f"## {_text(sec_head) if sec_head is not None else 'Section'}")
        for el in section:
            if el.tag in {"P", "FP"}:
                text = _text(el)
                if text:
                    out.append(text)
    return "\n\n".join(out)


def html_to_markdown(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    # <s>/<strike>/<del> mark text removed by amendments: keeping it would let the agent cite
    # repealed wording.
    for tag in soup(
        ["script", "style", "nav", "header", "footer", "aside", "form", "s", "strike", "del"]
    ):
        tag.decompose()
    main = soup.find("main") or soup.body
    out = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = clean(el.get_text(" "))
        if not text or text in SHARE_LABELS:
            continue
        level = {"h1": "#", "h2": "##", "h3": "##", "h4": "##"}.get(el.name)
        out.append(f"{level} {text}" if level else text)
    return "\n\n".join(out)


def front_matter(src: Source, url: str, retrieved: str) -> str:
    fields = {
        "id": src.id,
        "title": src.title,
        "collection": "guidance",
        "citation": src.citation,
        "source_url": url,
        "retrieved_on": retrieved,
        "license": LICENSE,
    }
    return "---\n" + "\n".join(f"{k}: {v}" for k, v in fields.items()) + "\n---\n\n"


def build(src: Source, client: httpx.Client, dates: dict[int, str], force: bool) -> tuple[str, int]:
    raw = settings.raw_dir
    if src.kind == "ecfr":
        url = f"{ECFR}/full/{dates[src.cfr_title]}/title-{src.cfr_title}.xml?part={src.cfr_part}"
        body = ecfr_to_markdown(fetch(client, url, raw / f"{src.id}.xml", force), src.cfr_subpart)
    elif src.kind == "pdf":
        url = src.url
        body = pdf_to_markdown(fetch(client, url, raw / f"{src.id}.pdf", force))
    else:
        url = src.url
        body = html_to_markdown(fetch(client, url, raw / f"{src.id}.html", force))
    retrieved = dt.date.today().isoformat()
    out = settings.corpus_dir / "guidance" / f"{src.id}.md"
    out.write_text(front_matter(src, url, retrieved) + body + "\n", encoding="utf-8")
    return url, len(body.split())


def write_sources_md(rows: list[tuple[Source, str, int]]) -> None:
    lines = [
        "# Corpus sources",
        "",
        "Generated by `scripts/download_corpus.py`. Every guidance document is a U.S. federal",
        "government work and therefore in the public domain (17 U.S.C. § 105).",
        "Letters and records under `corpus/letters/` and `corpus/records/` are synthetic.",
        "",
        "| ID | Title | Citation | Words | Source |",
        "|---|---|---|---|---|",
    ]
    for src, url, words in rows:
        lines.append(f"| `{src.id}` | {src.title} | {src.citation} | {words:,} | [link]({url}) |")
    (settings.data_dir / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    (settings.corpus_dir / "guidance").mkdir(parents=True, exist_ok=True)

    rows, failures = [], []
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=90) as client:
        dates = ecfr_dates(client)
        for src in ALL_SOURCES:
            try:
                url, words = build(src, client, dates, args.force)
                rows.append((src, url, words))
                print(f"ok    {src.id:<40} {words:>8,} words")
            except Exception as exc:  # report and continue with the rest
                failures.append(src.id)
                print(f"FAIL  {src.id:<40} {type(exc).__name__}: {exc}")

    write_sources_md(rows)
    total = sum(w for _, _, w in rows)
    print(f"\n{len(rows)} sources, {total:,} words; {len(failures)} failed: {failures or '-'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
