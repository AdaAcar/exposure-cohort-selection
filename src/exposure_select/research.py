"""Bounded, claim-driven external evidence research — Phase 2A.

This module answers one question per claim: does anything reachable on the
open web corroborate, partially corroborate, or fail to reach this specific
claim? It never asks "who is this person" — every query is built only from
terms already present in the claim's own context, its quantity and unit, and
the applicant's name used strictly as a claim-anchor, never alone. A query
that is not derivable from a claim is surveillance, not verification, and
`query_allowed` exists to make that a checkable property rather than a
promise.

FOUR RULES THIS MODULE EXISTS TO ENFORCE
-----------------------------------------

1. Absence of corroboration is neutral. A claim nothing was found for lands
   on `no_corroboration_found`, which enters no score and is rendered to a
   reviewer as "this is not evidence against" — the same argument
   claims.py's own docstring makes about NDAs, one level out: an applicant
   whose corroboration exists but is unreachable must not read as weaker
   than one who never had any claim worth checking.

2. Research never mutates `Claim.status` or `Claim.supporting_sources`.
   `contradicted` is the only negative status in the system
   (`STATUS_WEIGHT = -1.2`, credibility capped at 1.5); a machine deciding
   that on its own is exactly the probabilistic-rejection failure
   PROJECT.md's invariants forbid. A `ClaimResearch` is attached to the
   claim as data for a human to read; nothing here ever writes back into
   the fields `claims.credibility` reads.

3. Discovered evidence never enters `Applicant.text` or `Applicant.artifacts`.
   `enrich.derive_signals` builds its corpus from `artifacts` bodies, and
   `claims.accessibility` counts artifacts and their modalities — folding a
   discovered page into either would let a third party's numbers become the
   applicant's own claims, and would raise an applicant's evidence
   accessibility band because the machine found a news article about them,
   which is not a fact about whether *their own work* is inspectable
   (PROJECT.md §5.8). Discovered text lives only in `Applicant.evidence`, as
   an `EvidenceSpan` tagged `discovery="independently_discovered"`.

4. A search-provider failure and a specific blocked source are different
   things, and the difference matters. A dead search backend
   (`SearchResponse(ok=False)`) is a fact about our tooling — it ends
   research for that claim with `provider_ok=False` and no findings at all,
   never a finding. `inaccessible` is reserved for one specific discovered
   source this system found and then could not fetch or read; it is
   recorded under that claim's `ClaimResearch` and is otherwise inert in
   Phase 2A — it does not touch `accessibility`, `_missing`, or any queue.
   Routing a blocked source into the reviewer's manual-verification queue is
   Phase 2B, once there is an action to attach to it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .enrich import fetch_url
from .evidence import discovered_span
from .research_model import ClassificationRequest, RELATIONSHIPS
from .search import normalise_query

# Proposal map only — nothing in Phase 2A applies it. It exists so the
# reviewer UI can name what a finding would mean if accepted, and so the
# Phase 2B accept/reject path has one place to look up the mapping.
RELATIONSHIP_TO_STATUS = {
    "supports": "verified",
    "partially_supports": "partially_supported",
    "contradicts": "contradicted",
    "irrelevant": "irrelevant",
    "inaccessible": "unable_to_verify",
}

_DEFAULT_MATERIAL_TYPES = ("revenue", "funding", "traction", "audience",
                           "team", "recognition")

_STOPWORDS = {"the", "and", "for", "with", "our", "this", "that", "from",
             "into", "over", "we", "my", "in", "on", "at", "of", "a", "an",
             "i", "you", "your", "his", "her", "their", "us", "as", "by",
             "to", "have", "has", "had", "was", "were", "is", "are"}

_PROPER_NOUN = re.compile(r"\b([A-Z][A-Za-z0-9&.\'-]*(?:\s+[A-Z][A-Za-z0-9&.\'-]*){0,2})\b")

_YEAR_RE = re.compile(r"\b(20[12]\d)\b")

_TYPE_KEYWORD = {
    "revenue": "revenue", "funding": "raised", "traction": "users",
    "audience": "followers", "team": "team", "recognition": "award",
    "artifact": "launched", "role": "joined", "education": "graduated",
    "other": "announced",
}

# Every term here is rejected wherever it appears in a candidate query,
# whatever bounded field it might have arrived from. Grouped by why, not by
# where they came from: protected attributes, personal life, and
# adversarial-fishing language are all out of bounds for a claim-verification
# search regardless of the applicant's own claim text.
_DENY_TERMS = re.compile(
    r"\b(race|ethnicity|ethnic|religion|religious|nationality|immigration|"
    r"citizenship|sexual orientation|\bgay\b|lesbian|transgender|"
    r"gender identity|disability|disabled|medical|health condition|"
    r"diagnos\w*|pregnan\w*|union member\w*|political part\w*|"
    r"political affiliation|"
    r"home address|phone number|personal email|marital status|divorc\w*|"
    r"\bspouse\b|\bmarried\b|family member|relationship status|"
    r"date of birth|\bage\b|"
    r"arrest\w*|lawsuit\w*|criminal\w*|scandal\w*|\bfired\b|mugshot\w*|"
    r"leaked\w*|complaints?|controvers\w*|\breviews?\b)", re.I)


@dataclass
class DiscoveredSource:
    url: str
    title: str = ""
    discovered_by: str = ""      # the query that surfaced it
    fetch_ok: bool = False
    http_status: int | None = None
    error: str = ""
    blocked: bool = False        # 401/403 or an explicit fetch error —
                                 # routing to manual verification is Phase 2B
    span_index: int | None = None   # position in Applicant.evidence


@dataclass
class ClaimFinding:
    """One (claim, source) verdict. Never a score."""
    source_url: str
    relationship: str
    confidence: float = 0.0      # ordering only — never arithmetic
    rationale: str = ""
    quote: str = ""
    quote_verified: bool = False
    location: str = ""
    proposed_status: str = ""    # informational only in Phase 2A
    model: str = ""


@dataclass
class ClaimResearch:
    claim_id: str                # == Claim.fingerprint
    claim_text: str
    claim_type: str
    entity: str = ""
    provider: str = ""
    model: str = ""
    queries: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    searched: bool = False
    provider_ok: bool = True
    provider_error: str = ""
    skipped_reason: str = ""
    n_searches: int = 0
    n_fetches: int = 0

    @property
    def outcome(self) -> str:
        """What a reviewer sees at a glance. `no_corroboration_found` is
        deliberately not `unsupported`; `research_unavailable` is
        deliberately not `sources_blocked` — see the module docstring."""
        if not self.provider_ok:
            return "research_unavailable"
        rels = {f.relationship for f in self.findings}
        if "contradicts" in rels:
            return "conflict_found"
        if "supports" in rels:
            return "corroboration_found"
        if "partially_supports" in rels:
            return "partial_corroboration"
        if "inaccessible" in rels:
            return "sources_blocked"
        if self.searched:
            return "no_corroboration_found"
        return "not_researched"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["outcome"] = self.outcome
        return d


def select_consequential_claims(app, cfg: dict) -> list:
    """Deterministic gate: which claims are worth spending a bounded search
    budget on. Ranked by quantity and truncated, not filtered-then-taken-
    in-order, so an applicant's single largest claim is never crowded out by
    several smaller ones that merely appear first in the text.

    A claim is a candidate if it is not negated, not attributed to a third
    party, still `self_asserted` (already-verified or already-contradicted
    claims are not re-researched), and either its type is one this operator
    considers material or its quantity clears `min_quantity` — a large
    number is checkable regardless of what kind of claim it is attached to.
    """
    cfg = cfg or {}
    material_types = set(cfg.get("material_types", _DEFAULT_MATERIAL_TYPES))
    min_quantity = float(cfg.get("min_quantity", 1000))
    max_claims = int(cfg.get("max_claims", 3))

    candidates = [
        c for c in (getattr(app, "claims", None) or [])
        if not c.negated and not c.third_party and c.status == "self_asserted"
        and (c.claim_type in material_types
             or (c.quantity is not None and c.quantity >= min_quantity))
    ]
    candidates.sort(key=lambda c: (c.quantity or 0.0), reverse=True)
    return candidates[:max_claims]


def entity_terms(app, claim, max_terms: int = 2) -> list:
    """Deterministic. Every term returned is a substring already present in
    the claim's own context — nothing here reads `Applicant.text` as a
    whole, and nothing a discovered page contains ever feeds back into this
    (research never researches its own output)."""
    name_norm = (getattr(app, "name", "") or "").strip().lower()
    seen: set = set()
    out: list = []
    for m in _PROPER_NOUN.finditer(claim.context or ""):
        term = m.group(1).strip(" .,;:'\"")
        low = term.lower()
        if (len(term) < 3 or low in seen
                or all(w in _STOPWORDS for w in low.split())):
            continue
        if name_norm and (low == name_norm or low in name_norm or name_norm in low):
            continue
        seen.add(low)
        out.append(term)
        if len(out) >= max_terms:
            break
    return out


def _render_quantity(claim) -> str:
    if claim.quantity is None:
        return ""
    q = claim.quantity
    if q >= 1_000_000 and q % 1_000_000 == 0:
        rendered = f"{int(q // 1_000_000)}m"
    elif q >= 1_000 and q % 1_000 == 0:
        rendered = f"{int(q // 1_000)}k"
    else:
        rendered = f"{q:g}"
    unit = (claim.unit or "").strip()
    return f"{rendered} {unit}".strip()


def query_allowed(query: str, applicant_name: str = "") -> tuple:
    """The gate every generated query passes through — once right after
    `generate_queries` renders it, and again immediately before it is handed
    to a `SearchProvider`, so a future query source cannot bypass it by
    skipping `generate_queries`."""
    q = (query or "").strip()
    if not q:
        return False, "empty query"
    if _DENY_TERMS.search(q):
        return False, "matches a protected-attribute or adversarial term"
    stripped = re.sub(r"[\"']", "", q).strip().lower()
    name_norm = re.sub(r"[\"']", "", applicant_name or "").strip().lower()
    if name_norm and stripped == name_norm:
        return False, "bare identity search with no claim-derived term"
    return True, ""


def generate_queries(app, claim, entities: list, cfg: dict) -> list:
    """Every query is built only from: the applicant's name (an identity
    anchor, never issued alone), an entity term already present in the
    claim's own context, the claim's own quantity and unit, a fixed
    per-claim-type keyword, and a year already present in the claim's
    context. Nothing here reads `Applicant.text` or any other claim. Every
    candidate is filtered through `query_allowed` before it is returned."""
    cfg = cfg or {}
    max_q = int(cfg.get("max_queries_per_claim", 3))
    name = (getattr(app, "name", "") or "").strip()
    entity = entities[0] if entities else ""
    quantity_render = _render_quantity(claim)
    year_m = _YEAR_RE.search(claim.context or "")
    year = year_m.group(1) if year_m else ""
    keyword = _TYPE_KEYWORD.get(claim.claim_type, "announced")

    templates = []
    if entity and quantity_render:
        templates.append(f'"{entity}" "{quantity_render}"')
    if entity:
        kw_query = f'"{entity}" {keyword}' + (f" {year}" if year else "")
        templates.append(kw_query)
    if entity and name:
        templates.append(f'"{name}" "{entity}"')
    if not entity and quantity_render and name:
        templates.append(f'"{name}" "{quantity_render}"')

    out, seen = [], set()
    for raw in templates:
        q = re.sub(r"\s+", " ", raw).strip()
        if not q:
            continue
        norm = normalise_query(q)
        if norm in seen:
            continue
        allowed, _reason = query_allowed(q, name)
        if not allowed:
            continue
        seen.add(norm)
        out.append(q)
        if len(out) >= max_q:
            break
    return out


def _classify_source(claim, entities: list, source: DiscoveredSource,
                     body: str, model) -> ClaimFinding:
    if not source.fetch_ok or not body.strip():
        return ClaimFinding(
            source_url=source.url, relationship="inaccessible",
            rationale=source.error or "source could not be fetched or read",
            location=f"found via search: {source.discovered_by}",
            proposed_status=RELATIONSHIP_TO_STATUS["inaccessible"],
            model=getattr(model, "name", ""))

    req = ClassificationRequest(
        claim_text=claim.text, claim_type=claim.claim_type,
        claim_context=claim.context, quantity=claim.quantity, unit=claim.unit,
        entity=(entities[0] if entities else ""), source_url=source.url,
        source_title=source.title, source_text=body)
    result = model.classify(req)

    relationship = result.relationship if result.relationship in RELATIONSHIPS else "irrelevant"
    if relationship == "contradicts" and getattr(model, "name", "") == "deterministic":
        # Structural guard, not just a docstring promise: the deterministic
        # model is never trusted with the one negative signal in the
        # system, even if a future edit to its rules produced it by
        # accident.
        relationship = "partially_supports"

    quote = (result.quote or "")[:400]
    needs_quote = relationship in ("supports", "partially_supports", "contradicts")
    quote_verified = bool(quote) and quote in body
    if needs_quote and not quote_verified:
        relationship, quote, quote_verified = "irrelevant", "", False
        rationale = "citation not found in source — discarded"
    else:
        rationale = (result.rationale or "")[:400]

    return ClaimFinding(
        source_url=source.url, relationship=relationship,
        confidence=max(0.0, min(1.0, float(result.confidence or 0.0))),
        rationale=rationale, quote=quote, quote_verified=quote_verified,
        location=f"found via search: {source.discovered_by}",
        proposed_status=RELATIONSHIP_TO_STATUS.get(relationship, ""),
        model=getattr(model, "name", ""))


def research_claim(app, claim, provider, model, cfg: dict, fetch_fn,
                   cache=None) -> ClaimResearch:
    """Research one claim, bounded by `cfg["max_queries_per_claim"]` and
    `cfg["max_sources_per_claim"]`. A search-provider failure ends research
    for this claim immediately with `provider_ok=False` and no findings —
    see the module docstring, rule 4."""
    cfg = cfg or {}
    rr = ClaimResearch(claim_id=claim.fingerprint, claim_text=claim.text,
                       claim_type=claim.claim_type,
                       provider=getattr(provider, "name", ""),
                       model=getattr(model, "name", ""))
    entities = entity_terms(app, claim)
    rr.entity = entities[0] if entities else ""
    applicant_name = getattr(app, "name", "") or ""

    queries = generate_queries(app, claim, entities, cfg)
    if not queries:
        rr.skipped_reason = "no query derivable"
        return rr
    rr.queries = queries

    max_sources = int(cfg.get("max_sources_per_claim", 2))
    max_source_chars = int(cfg.get("max_source_chars", 4000))
    seen_urls: set = set()

    for q in queries:
        allowed, _reason = query_allowed(q, applicant_name)
        if not allowed:
            continue
        if len(rr.sources) >= max_sources:
            break
        resp = provider.search(q, k=max_sources)
        rr.n_searches += 1
        if not resp.ok:
            rr.provider_ok = False
            rr.provider_error = resp.error or "search provider failed"
            rr.searched = False
            return rr
        rr.searched = True
        for hit in resp.hits:
            if len(rr.sources) >= max_sources or hit.url in seen_urls:
                continue
            seen_urls.add(hit.url)
            fetched = fetch_fn(hit.url, cache)
            rr.n_fetches += 1
            src = DiscoveredSource(
                url=hit.url, title=hit.title or fetched.get("title", ""),
                discovered_by=q, fetch_ok=bool(fetched.get("ok")),
                http_status=fetched.get("status"), error=fetched.get("error", ""))
            src.blocked = (not src.fetch_ok) and (
                fetched.get("status") in (401, 403) or bool(fetched.get("error")))
            body = (fetched.get("body") or "")[:max_source_chars]
            if src.fetch_ok and body.strip():
                span = discovered_span(src, body, q)
                app.evidence.append(span)
                src.span_index = len(app.evidence) - 1
            rr.sources.append(src)
            rr.findings.append(_classify_source(claim, entities, src, body, model))
    return rr


def research_applicant(app, provider, model, cfg: dict, fetch_fn=None,
                       cache=None) -> dict:
    """Entry point `Pipeline` calls. Bounded per applicant by
    `select_consequential_claims`'s `max_claims` and, per claim, by
    `research_claim`'s query/source caps — plain config-driven bounds, no
    budget object, because Phase 2A has nothing more sophisticated to
    spend."""
    cfg = cfg or {}
    fetch_fn = fetch_fn or fetch_url
    claims = select_consequential_claims(app, cfg)
    for claim in claims:
        claim.research = research_claim(app, claim, provider, model, cfg,
                                        fetch_fn, cache)
    return {"n_claims_researched": len(claims)}


def research_summary(app) -> dict:
    """Simple counts for `research_pack` and the dashboard — no cost
    accounting beyond what's here in Phase 2A."""
    claims = getattr(app, "claims", None) or []
    researched = [c for c in claims if getattr(c, "research", None) is not None]
    outcomes: dict = {}
    n_sources = n_queries = 0
    for c in researched:
        rr = c.research
        outcomes[rr.outcome] = outcomes.get(rr.outcome, 0) + 1
        n_sources += len(rr.sources)
        n_queries += len(rr.queries)
    return {"n_claims_researched": len(researched), "n_sources": n_sources,
            "n_queries": n_queries, "outcomes": outcomes}
