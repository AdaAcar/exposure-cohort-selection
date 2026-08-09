"""Normalized evidence-input layer.

An applicant's story arrives from several kinds of source: the CSV/form
export, applicant-uploaded PDFs (LinkedIn export, CV, resume, portfolio, or
anything else), and links this system resolves for itself (GitHub, website,
other public URLs). See `SOURCE_TYPES` / `DOCUMENT_TYPES` below for the exact
taxonomy.

Everything downstream — claim extraction, the credibility/accessibility
read, the reviewer's dossier — used to reach into `Applicant.text` or
`Applicant.artifacts` and implicitly assume "this came from the form" or
"this came from a resolved link". That assumption stops being safe the
moment a PDF the applicant typed up themselves enters the same pipeline as a
page this system fetched and can point at directly. Conflating the two is
exactly the failure claims.py's docstring already warns about for
accessibility vs credibility: it would make an unverifiable self-published
document look as trustworthy as an independently observed one.

`EvidenceSpan` is the fix: one small, source-tagged unit of text that every
extractor downstream can consume without needing to know or branch on where
it came from. Two fields carry the whole safety property:

    applicant_supplied   True for the form and for uploaded PDFs — text this
                         system did not independently fetch or check.
                         False for github/website/public_url — text this
                         system reached out and read for itself.
    location             page/column reference, so a reviewer challenged on
                         a claim can go find the exact sentence.

Nothing here computes a score, a triage state, or a rubric proposal. It only
produces spans; `triage.py`, `claims.py` and `pipeline.py` consume them.

PDF DEPENDENCY
---------------
The standard library has no PDF parser. A PDF's text lives inside per-page
content streams that are themselves compressed (usually Flate) and reference
a font's glyph-to-Unicode map to decode — `zlib` alone gets you the bytes,
not the characters. Reimplementing that object graph and font decoding to
avoid one dependency is a bespoke PDF parser, not a shortcut.

`pypdf` was chosen over the alternatives for this specific job:

  - `pdfminer.six` does the same page-scoped text extraction but with a
    heavier, lower-level API for a feature this narrow.
  - `PyMuPDF` (fitz) is faster but ships a compiled C extension; this project
    installs on a reviewer's laptop with no build step (see serve.py's
    docstring), and a pure-Python dependency keeps that true.

`pypdf` is pure Python, MIT-licensed, and its `page.extract_text()` already
returns text one page at a time, which is exactly the granularity the "page
reference" requirement needs — no extra bookkeeping to recover it.

OCR is deliberately not implemented. Most LinkedIn/CV exports carry a real
text layer, and the failure mode for the rest — a scanned image with no text
layer — is reported to the reviewer as an unreadable page rather than guessed
at. OCR is a materially heavier, slower, and less local addition (a
tesseract binary, not just a pure-Python import); it belongs in this project
only once plain extraction has demonstrably failed on real applicant
documents, which has not happened yet.

DOCUMENT MAPPING
------------------
Real filenames are not `A0001-linkedin.pdf`. They are `Ada Acar LinkedIn.pdf`,
`CV_final_v3.pdf`, `profile.pdf`. Filename inference (`candidate_applicant`,
`_infer_source_type`) is real but is deliberately kept a *suggestion*, never
a silent decision:

  - `suggest_mapping(s)` runs the same inference read-only, before anything
    is ingested, so the web UI can show a reviewer "this document looks like
    it belongs to Ada Acar (A0042), as a LinkedIn PDF" and let them confirm
    or change either field.
  - `attach_documents` only ever attaches a document once it has exactly one
    resolved applicant — via an explicit `id` the caller supplies (what the
    reviewer confirmed) or, failing that, the same unambiguous filename
    match `suggest_mapping` would have shown them. Two or more equally
    plausible applicants is `"ambiguous"`, not a coin flip, and is reported
    back rather than guessed.
  - An unrecognised *document type* is not a safety issue the way an
    unresolved applicant is: it safely becomes `other_pdf` rather than
    blocking the attachment. Only *who a document belongs to* is allowed to
    block ingestion — never *what kind of document it is*.
"""

from __future__ import annotations

import base64
import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# Every category evidence can enter from: the form, an uploaded PDF (of any
# recognised kind), a link this system resolved for itself, or a page this
# system found on its own through bounded external research (see
# research.py) and never was told about.
SOURCE_TYPES = ("application_form", "linkedin_pdf", "cv_pdf", "resume_pdf",
                "portfolio_pdf", "other_pdf", "github", "website", "public_url",
                "discovered_url")

# The document-type enum a reviewer chooses from in the upload-mapping UI —
# the subset of SOURCE_TYPES that applies to an uploaded PDF specifically.
DOCUMENT_TYPES = ("linkedin_pdf", "cv_pdf", "resume_pdf", "portfolio_pdf", "other_pdf")

# The one bit of judgement this module makes: is this text something the
# applicant handed us unchecked, or something this system went and read for
# itself? PDFs are unverified even though they look official — nothing here
# calls LinkedIn's servers to confirm one.
APPLICANT_SUPPLIED = {"application_form": True, "linkedin_pdf": True, "cv_pdf": True,
                      "resume_pdf": True, "portfolio_pdf": True, "other_pdf": True,
                      "github": False, "website": False, "public_url": False,
                      "discovered_url": False}

# A finer-grained provenance axis than APPLICANT_SUPPLIED's boolean: two of
# its False cases mean different things to a reviewer. "applicant_linked"
# is a page the applicant pointed at and this system fetched; "independently
# discovered" is a page the applicant never mentioned at all, found by
# bounded claim-driven research. Collapsing the two would let a discovered
# page read as if the applicant had vouched for it.
DISCOVERY = ("applicant_supplied", "applicant_linked", "independently_discovered")

_DOC_KEYWORDS = [("linkedin", "linkedin_pdf"), ("li-profile", "linkedin_pdf"),
                 ("resume", "resume_pdf"), ("cv", "cv_pdf"), ("portfolio", "portfolio_pdf")]


@dataclass
class EvidenceSpan:
    """One unit of source text with its provenance attached. Every claim
    extracted downstream is attributed back to one of these."""
    text: str
    source_type: str
    source_label: str = ""       # column name, filename, URL, or handle
    location: str = ""           # "column: traction", "page 2", ...
    applicant_supplied: bool = True
    ok: bool = True              # extraction/fetch succeeded and has content
    error: str = ""
    discovery: str = ""          # one of DISCOVERY; defaults from applicant_supplied

    def __post_init__(self):
        if not self.discovery:
            self.discovery = ("applicant_supplied" if self.applicant_supplied
                              else "applicant_linked")

    def to_dict(self) -> dict:
        return {"source_type": self.source_type, "source_label": self.source_label,
                "location": self.location, "applicant_supplied": self.applicant_supplied,
                "discovery": self.discovery,
                "ok": self.ok, "error": self.error,
                "snippet": (self.text or "")[:200]}


def form_spans(row: dict, text_columns: list[str]) -> list[EvidenceSpan]:
    """One span per non-empty free-text form answer. `applicant_supplied` is
    True because nothing here checks a form answer against anything else."""
    spans = []
    for h in text_columns:
        v = (row.get(h) or "").strip()
        if v:
            spans.append(EvidenceSpan(text=v, source_type="application_form",
                                      source_label="application form",
                                      location=f"column: {h}", applicant_supplied=True))
    return spans


def _pypdf():
    try:
        import pypdf
    except ImportError as e:
        raise RuntimeError(
            "PDF ingestion needs the 'pypdf' package (pip install pypdf). "
            "CSV-only ingestion does not use it and is unaffected."
        ) from e
    return pypdf


def pdf_spans(data: bytes, source_type: str, label: str) -> list[EvidenceSpan]:
    """Extract text per page, locally, from an applicant-supplied PDF.

    Every page becomes its own span so a reviewer can be pointed at "page 3",
    not just "somewhere in this document". A page with no extractable text
    (most often a scanned image) comes back with `ok=False` and a reason
    rather than vanishing silently or triggering OCR — see the module
    docstring for why OCR is out of scope here.
    """
    pypdf = _pypdf()
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                pass
        n_pages = len(reader.pages)
    except Exception as e:
        return [EvidenceSpan(text="", source_type=source_type, source_label=label,
                             location="whole document", applicant_supplied=True,
                             ok=False, error=f"unreadable PDF: {e}"[:200])]

    spans = []
    for i in range(n_pages):
        loc = f"page {i + 1} of {n_pages}"
        try:
            text = (reader.pages[i].extract_text() or "").strip()
        except Exception as e:
            spans.append(EvidenceSpan(text="", source_type=source_type, source_label=label,
                                      location=loc, applicant_supplied=True,
                                      ok=False, error=f"could not read {loc}: {e}"[:200]))
            continue
        if text:
            spans.append(EvidenceSpan(text=text, source_type=source_type, source_label=label,
                                      location=loc, applicant_supplied=True, ok=True))
        else:
            spans.append(EvidenceSpan(
                text="", source_type=source_type, source_label=label, location=loc,
                applicant_supplied=True, ok=False,
                error="no extractable text on this page (possibly a scanned "
                      "image — OCR was not attempted; ask for a text-based export)"))
    if not spans:
        spans = [EvidenceSpan(text="", source_type=source_type, source_label=label,
                              location="whole document", applicant_supplied=True,
                              ok=False, error="PDF has no pages")]
    return spans


def artifact_spans(app) -> list[EvidenceSpan]:
    """Fold what enrich() already fetched (Stage A, pass 2) into the same
    normalized shape, after the fact — no change to how those are fetched,
    only to how they're represented once they exist."""
    spans = []
    gh = (app.signals or {}).get("github") or {}
    if gh:
        spans.append(EvidenceSpan(
            text=gh.get("repo_text", ""), source_type="github",
            source_label=app.github or gh.get("handle", ""),
            location="public repositories", applicant_supplied=False,
            ok=bool(gh.get("ok")), error=gh.get("error", "")))
    for a in app.artifacts:
        stype = "website" if a.get("url") and a["url"] == app.website else "public_url"
        spans.append(EvidenceSpan(
            text=a.get("body", ""), source_type=stype, source_label=a.get("url", ""),
            location=(a.get("title") or a.get("url", ""))[:120], applicant_supplied=False,
            ok=bool(a.get("ok")), error=a.get("error", "")))
    return spans


def discovered_span(source, body: str, query: str) -> EvidenceSpan:
    """Wrap an independently-discovered page in the same normalized shape as
    every other span. `source` is a `research.DiscoveredSource`, duck-typed
    here rather than imported — this module has no dependency on research.py,
    and never will, since research.py is what depends on this one.
    `applicant_supplied=False` and `discovery="independently_discovered"`
    together mark evidence the applicant never mentioned, never conflated
    with a link they submitted themselves."""
    return EvidenceSpan(
        text=body, source_type="discovered_url", source_label=source.url,
        location=f"found via search: {query}", applicant_supplied=False,
        discovery="independently_discovered",
        ok=bool(getattr(source, "fetch_ok", False)),
        error=getattr(source, "error", "") or "")


def attribute(claims, spans: list[EvidenceSpan]) -> None:
    """Stamp each claim with the provenance of the span its matched text came
    from, in place. A claim's `text` is a verbatim substring of the corpus it
    was extracted from, so it is normally a verbatim substring of exactly one
    span; the rare case (a quantity straddling two joined spans) falls back
    to the first readable span rather than leaving a claim unattributed.

    Independently-discovered spans are deliberately excluded from matching
    here, from both the substring search and the fallback default — even
    when a claim's exact wording happens to also appear inside a page this
    system found on its own, that page did not originate the claim, and
    attributing to it would silently launder an applicant's own unverified
    statement into something that looks independently sourced."""
    ok_spans = [s for s in spans if s.ok and s.text
               and s.discovery != "independently_discovered"]
    default = ok_spans[0] if ok_spans else None
    for c in claims:
        span = next((s for s in ok_spans if c.text in s.text), default)
        if span:
            c.source_type = span.source_type
            c.applicant_supplied = span.applicant_supplied
            c.location = span.location
            c.source = span.source_label or span.source_type


# ---------------------------------------------------------------------------
# Document -> applicant mapping (suggestion, then explicit resolution)
# ---------------------------------------------------------------------------

def _infer_source_type(filename: str, declared: str | None) -> str:
    """Never returns None. An unrecognised document type safely becomes
    `other_pdf` rather than blocking the attachment — see the module
    docstring's DOCUMENT MAPPING section for why type and applicant identity
    get different treatment here."""
    if declared in DOCUMENT_TYPES:
        return declared
    name = filename.lower()
    for kw, stype in _DOC_KEYWORDS:
        if kw in name:
            return stype
    return "other_pdf"


# Turkish letters that a generic Unicode strip does not fix: ı/İ have no
# decomposition into "the letter" plus "a mark" the way é does (dotless i is
# its own base character, not i-minus-a-dot), so a filename typed with plain
# ASCII ("Aydin") would otherwise never match a CSV name spelled correctly
# ("Aydın"). Mapped explicitly, before case folding, so both the Turkish and
# the ASCII-typo spelling normalize identically. Applied only to the
# document-mapping suggestion, never to applicant data, claims or scoring.
_TURKISH_ASCII = str.maketrans({
    "ı": "i", "İ": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
    "ç": "c", "Ç": "c", "ö": "o", "Ö": "o", "ü": "u", "Ü": "u",
})


def _norm_text(s: str) -> str:
    """Case- and diacritic-insensitive text for filename/applicant-name
    matching only. Turkish letters go through the explicit table above
    first; anything else accented (é, ñ, à, ...) is then folded by Unicode's
    own canonical decomposition — NFKD splits a base letter from its
    combining accent mark, and dropping marks of category Mn (nonspacing)
    leaves the plain letter, all via stdlib `unicodedata`."""
    s = (s or "").translate(_TURKISH_ASCII)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _id_from_filename(filename: str, ids: set) -> str | None:
    stem = Path(filename).stem
    token = re.split(r"[-_\s.]", stem, maxsplit=1)[0].lower()
    for aid in ids:
        if aid.lower() == token:
            return aid
    return None


def _names_matched_in_filename(filename: str, pairs) -> list[str]:
    """Every applicant whose full name appears, wholly and case-insensitively,
    inside the filename — 'Ada Acar LinkedIn.pdf' matches 'Ada Acar', but a
    one-word filename never matches a multi-word name by partial overlap."""
    norm_file = _norm_text(Path(filename).stem)
    if not norm_file:
        return []
    return [aid for aid, name in pairs
            if name and _norm_text(name) and _norm_text(name) in norm_file]


def candidate_applicant(filename: str, pairs, declared: str | None = None) -> dict:
    """Who this filename most plausibly belongs to, and how sure we are.
    `pairs` is `[(applicant_id, applicant_name), ...]`. Never guesses when
    more than one applicant is a plausible match — that is reported as
    `"ambiguous"` and left for a human to resolve, never attached.

    Returns `{"id": str | None, "status": ..., "candidates": [id, ...]}`.
    `status` is one of:

        declared     the caller supplied an id and it is a real applicant
        id_match     the filename starts with a known applicant id
        name_match   exactly one applicant's name appears in the filename
        ambiguous    more than one applicant's name appears in the filename
        none         nothing matched
    """
    ids = {aid for aid, _ in pairs}
    if declared:
        if declared in ids:
            return {"id": declared, "status": "declared", "candidates": []}
        return {"id": None, "status": "none", "candidates": []}
    aid = _id_from_filename(filename, ids)
    if aid:
        return {"id": aid, "status": "id_match", "candidates": []}
    names = sorted(set(_names_matched_in_filename(filename, pairs)))
    if len(names) == 1:
        return {"id": names[0], "status": "name_match", "candidates": []}
    if len(names) > 1:
        return {"id": None, "status": "ambiguous", "candidates": names}
    return {"id": None, "status": "none", "candidates": []}


def suggest_mapping(pairs, filename: str) -> dict:
    """Read-only preview of what `attach_documents` would resolve this
    filename to if nothing else were said — for a reviewer to confirm or
    override before anything is ingested. Uses exactly the inference
    `attach_documents` falls back to, so the preview and the eventual
    ingestion can never disagree."""
    cand = candidate_applicant(filename, pairs)
    names = dict(pairs)
    return {
        "filename": filename,
        "suggested_applicant_id": cand["id"],
        "suggested_applicant_name": names.get(cand["id"], "") if cand["id"] else "",
        "match_status": cand["status"],
        "candidates": [{"id": i, "name": names.get(i, "")} for i in cand["candidates"]],
        "suggested_type": _infer_source_type(filename, None),
    }


def suggest_mappings(pairs, filenames: list[str]) -> list[dict]:
    return [suggest_mapping(pairs, fn) for fn in filenames]


# ---------------------------------------------------------------------------
# Document upload -> applicant attachment
# ---------------------------------------------------------------------------

def attach_documents(apps: list, documents: list[dict] | None) -> dict:
    """Extract each uploaded PDF's text locally and fold it into the matched
    applicant's `evidence` and `text`.

    Each `doc` may carry an explicit `id` and `source_type` — what a reviewer
    resolved in the web UI's document-mapping step (see `suggest_mappings`),
    which always wins when present. Without one, the same filename inference
    that produced the suggestion is used as a convenience fallback, so a
    script uploading well-named files directly still works unattended.

    Applicant identity is never guessed when it is ambiguous or unknown: a
    document that cannot be resolved to exactly one applicant is reported
    back, never dropped and never attached to the wrong person. An
    unrecognised *document type*, by contrast, safely defaults to
    `other_pdf` rather than blocking the attachment — see the module
    docstring.
    """
    pairs = [(a.id, a.name) for a in apps]
    by_id = {a.id: a for a in apps}
    matched, unmatched, unreadable = [], [], []

    for doc in (documents or []):
        filename = doc.get("filename") or "upload.pdf"
        raw = doc.get("data")
        if raw is None and doc.get("data_b64"):
            raw = base64.b64decode(doc["data_b64"])
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not raw:
            unmatched.append({"filename": filename,
                              "reason": "empty upload"})
            continue

        cand = candidate_applicant(filename, pairs, doc.get("id"))
        aid = cand["id"]
        if aid is None:
            if cand["status"] == "ambiguous":
                who = ", ".join(f"{by_id[i].name or i} ({i})" for i in cand["candidates"])
                reason = (f"filename matches more than one applicant ({who}) — "
                          f"choose the correct one explicitly")
            else:
                reason = ("could not match this filename to a known applicant id or "
                          "name — choose the applicant explicitly in the mapping table")
            unmatched.append({"filename": filename, "reason": reason})
            continue

        stype = _infer_source_type(filename, doc.get("source_type"))
        app = by_id[aid]
        spans = pdf_spans(raw, stype, filename)
        app.evidence.extend(spans)
        readable = [s for s in spans if s.ok]
        app.attachments.append({"filename": filename, "id": aid, "source_type": stype,
                                "pages": len(spans), "readable_pages": len(readable)})

        good_text = "\n".join(s.text for s in readable)
        if good_text:
            app.text = (app.text + "\n" + good_text) if app.text else good_text
            matched.append({"filename": filename, "id": aid, "source_type": stype,
                            "pages": len(spans), "readable_pages": len(readable)})
        else:
            unreadable.append({"filename": filename, "id": aid, "source_type": stype,
                               "reason": spans[0].error if spans else "no extractable text"})

    return {"matched": matched, "unmatched": unmatched, "unreadable": unreadable}
