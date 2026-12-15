"""Public-domain federal FOIA guidance used as the real part of the corpus."""

from dataclasses import dataclass

DOJ = "https://www.justice.gov"


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    kind: str  # "pdf" | "html" | "ecfr"
    url: str = ""
    citation: str = ""
    cfr_title: int | None = None
    cfr_part: str | None = None
    cfr_subpart: str | None = None
    agency: str = ""


STATUTE = [
    Source(
        "statute-5usc552",
        "Freedom of Information Act, 5 U.S.C. § 552",
        "html",
        f"{DOJ}/oip/freedom-information-act-5-usc-552",
        "5 U.S.C. § 552",
    ),
]

_DOJ_GUIDE = [
    ("introduction", "Introduction", "/media/1051086/dl?inline"),
    (
        "proactive-disclosures",
        "Proactive Disclosures",
        "/oip/foia-guide/proactive_disclosures/dl?inline",
    ),
    ("procedural-requirements", "Procedural Requirements", "/media/1162791/dl?inline"),
    ("fees-fee-waivers", "Fees and Fee Waivers", "/media/1389826/dl?inline"),
    ("exemption-1", "Exemption 1", "/media/1383286/dl?inline"),
    ("exemption-2", "Exemption 2", "/media/1299036/dl"),
    ("exemption-3", "Exemption 3", "/media/1380871/dl?"),
    ("exemption-4", "Exemption 4", "/oip/media/1404491/dl?inline"),
    ("exemption-5", "Exemption 5", "/oip/page/file/1573681/dl?inline"),
    ("exemption-6", "Exemption 6", "/media/1027586/dl?inline"),
    ("exemption-7", "Exemption 7 (Threshold)", "/oip/media/1379251/dl?inline"),
    ("exemption-7a", "Exemption 7(A)", "/oip/page/file/1485791/dl?inline"),
    ("exemption-7b", "Exemption 7(B)", "/media/1144276/dl"),
    ("exemption-7c", "Exemption 7(C)", "/oip/page/file/1206756/dl?inline"),
    ("exemption-7d", "Exemption 7(D)", "/media/1057196/dl?inline"),
    ("exemption-7e", "Exemption 7(E)", "/oip/media/1255891/dl?inline"),
    ("exemption-7f", "Exemption 7(F)", "/media/1385936/dl"),
    ("exemption-8", "Exemption 8", "/jmd/media/1239296/dl?inline"),
    ("exemption-9", "Exemption 9", "/oip/foia-guide/exemption_11_30_21/dl?inline"),
    ("exclusions", "Exclusions", "/oip/foia-guide/exclusions/dl?inline"),
    (
        "waiver-discretionary",
        "Waiver and Discretionary Disclosure",
        "/oip/page/file/1198006/dl?inline",
    ),
    ("litigation-1", "Litigation Considerations (Part 1)", "/oip/media/1341076/dl?inline"),
    ("litigation-2", "Litigation Considerations (Part 2)", "/oip/media/1341081/dl?inline"),
    ("attorney-fees", "Attorney Fees", "/oip/page/file/1207216/dl?inline"),
    ("reverse-foia", "Reverse FOIA", "/media/1027876/dl?inline"),
]

DOJ_GUIDE = [
    Source(
        f"doj-guide-{slug}",
        f"DOJ Guide to the FOIA: {name}",
        "pdf",
        DOJ + path,
        f"U.S. Dep't of Justice, Guide to the Freedom of Information Act, {name}",
    )
    for slug, name, path in _DOJ_GUIDE
]

_CFR = [
    ("doj", "Department of Justice", 28, "16", "A"),
    ("dhs", "Department of Homeland Security", 6, "5", "A"),
    ("epa", "Environmental Protection Agency", 40, "2", "A"),
    ("dol", "Department of Labor", 29, "70", None),
    ("hhs", "Department of Health and Human Services", 45, "5", None),
    ("treasury", "Department of the Treasury", 31, "1", "A"),
    ("commerce", "Department of Commerce", 15, "4", "A"),
    ("education", "Department of Education", 34, "5", None),
    ("doe", "Department of Energy", 10, "1004", None),
    ("dot", "Department of Transportation", 49, "7", None),
    ("nara", "National Archives and Records Administration", 36, "1250", None),
    ("usda", "Department of Agriculture", 7, "1", "A"),
]

AGENCY_REGS = [
    Source(
        f"cfr-{slug}",
        f"{agency} FOIA regulations, {title} CFR part {part}" + (f" subpart {sub}" if sub else ""),
        "ecfr",
        citation=f"{title} C.F.R. pt. {part}" + (f", subpt. {sub}" if sub else ""),
        cfr_title=title,
        cfr_part=part,
        cfr_subpart=sub,
        agency=agency,
    )
    for slug, agency, title, part, sub in _CFR
]

ALL_SOURCES = STATUTE + DOJ_GUIDE + AGENCY_REGS
