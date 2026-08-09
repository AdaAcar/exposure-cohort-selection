"""CSV ingestion. Column names are matched loosely so an export from any
form tool works without renaming headers by hand."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .evidence import form_spans
from .rubric import Applicant

ALIASES = {
    "id": ["id", "application_id", "applicant_id", "submission_id", "uuid", "#"],
    "name": ["name", "full_name", "applicant", "isim", "ad soyad", "first_name"],
    "city": ["city", "location", "based", "sehir", "şehir", "country"],
    "github": ["github", "github_url", "gh", "git"],
    "website": ["website", "site", "portfolio", "personal_site", "url", "homepage"],
    "linkedin": ["linkedin", "linkedin_url", "li"],
    "product_urls": ["product", "products", "product_urls", "links", "projects",
                     "demo", "live_url", "app_url"],
}

URL_RE = re.compile(r"https?://[^\s,;|)\]]+")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").strip().lower()).strip("_")


def _build_map(headers: list[str]) -> dict[str, str]:
    norm = {_norm(h): h for h in headers}
    out: dict[str, str] = {}
    for field_name, opts in ALIASES.items():
        for o in opts:
            key = _norm(o)
            if key in norm:
                out[field_name] = norm[key]
                break
        else:
            for nh, orig in norm.items():
                if any(_norm(o) in nh for o in opts):
                    out[field_name] = orig
                    break
    return out


def load_applications(path: str | Path, text_columns: list[str] | None = None) -> list[Applicant]:
    """Every column not mapped to a structured field is concatenated into
    `text`, which is what the claim extractor reads. That way free-text
    answers never need to be identified in advance."""
    rows = list(csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines()))
    if not rows:
        return []

    headers = list(rows[0].keys())
    cmap = _build_map(headers)
    structured = set(cmap.values())

    apps: list[Applicant] = []
    for i, row in enumerate(rows):
        get = lambda f: (row.get(cmap[f]) or "").strip() if f in cmap else ""

        if text_columns:
            text_cols = [h for h in headers if h in text_columns]
        else:
            text_cols = [h for h in headers if h not in structured]
        text = "\n".join(f"{h}: {row[h]}" for h in text_cols if (row.get(h) or "").strip())

        product = get("product_urls")
        urls = URL_RE.findall(product) or [u for u in re.split(r"[,;|\s]+", product) if u.startswith("http")]
        urls += [u for u in URL_RE.findall(text) if "linkedin.com" not in u and "github.com" not in u]

        apps.append(Applicant(
            id=get("id") or f"A{i+1:04d}",
            name=get("name"),
            city=get("city"),
            github=get("github"),
            website=get("website"),
            linkedin=get("linkedin"),
            product_urls=sorted(set(urls))[:8],
            text=text,
            raw=dict(row),
            # Every free-text answer as its own provenance-tagged span, so
            # claim extraction can attribute back to "column: traction" and
            # not just to an undifferentiated blob. This is additive: `text`
            # above is built exactly as before, so anything that reads it
            # directly (triage, tier0, the CLI's LLM prompt) is unaffected.
            evidence=form_spans(row, text_cols),
        ))
    return apps


def applicant_index(csv_text: str) -> list[dict]:
    """Just the id/name pairs from a CSV, for previewing which applicant an
    uploaded document might belong to before a full load. Goes through
    `load_applications` itself — via a throwaway temp file, since that is
    what it accepts — rather than re-deriving id/name resolution here, so a
    suggestion can never name an id that the real ingest would not also
    produce."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                     encoding="utf-8") as f:
        f.write(csv_text)
        path = f.name
    try:
        apps = load_applications(path)
    finally:
        Path(path).unlink(missing_ok=True)
    return [{"id": a.id, "name": a.name} for a in apps]
