from pathlib import Path

from download_corpus import ecfr_to_markdown, html_to_markdown


def test_html_drops_struck_out_amendment_text_and_share_links(tmp_path: Path):
    p = tmp_path / "s.html"
    p.write_text(
        "<html><body><main><h1>FOIA</h1><ul><li>Facebook</li></ul>"
        "<p>Records shall be made available <s>for public inspection and copying</s>"
        "<strong>in an electronic format</strong>.</p></main></body></html>",
        encoding="utf-8",
    )
    md = html_to_markdown(p)
    assert "public inspection and copying" not in md
    assert "in an electronic format" in md
    assert "Facebook" not in md
    assert md.startswith("# FOIA")


ECFR_XML = """<?xml version="1.0"?>
<DIV5 N="16" TYPE="PART"><HEAD>PART 16—DISCLOSURE</HEAD>
  <DIV6 N="A" TYPE="SUBPART"><HEAD>Subpart A—FOIA</HEAD>
    <DIV8 N="16.1" TYPE="SECTION"><HEAD>§ 16.1 General.</HEAD><P>(a) Scope text.</P></DIV8>
  </DIV6>
  <DIV6 N="B" TYPE="SUBPART"><HEAD>Subpart B—Privacy Act</HEAD>
    <DIV8 N="16.40" TYPE="SECTION"><HEAD>§ 16.40 Other.</HEAD><P>Privacy text.</P></DIV8>
  </DIV6>
</DIV5>"""


def test_ecfr_subpart_filter_keeps_only_requested_subpart(tmp_path: Path):
    p = tmp_path / "part.xml"
    p.write_text(ECFR_XML, encoding="utf-8")
    md = ecfr_to_markdown(p, "A")
    assert "## § 16.1 General." in md and "(a) Scope text." in md
    assert "Privacy text." not in md


def test_ecfr_whole_part_without_subpart(tmp_path: Path):
    p = tmp_path / "part.xml"
    p.write_text(ECFR_XML, encoding="utf-8")
    md = ecfr_to_markdown(p, None)
    assert "Scope text." in md and "Privacy text." in md
