"""Claim-level evidence.

The v4 pipeline carried a binary `verified_artifact` flag per applicant. That is
too coarse to review against and it conflates two different things:

    evidence ACCESSIBILITY  — can an outsider inspect the work?
    claim CREDIBILITY       — should we believe the claim?

An applicant three years into a company that ships nothing publicly has low
accessibility and possibly very high credibility. Collapsing those into one
number does not make them look uncertain; it makes them look weak, and it does
so systematically to everyone under an NDA. That is a selection bias with a
demographic shape, not a standard.

So evidence is represented per claim, with an explicit status:

    verified            an independent source confirms it
    partially_supported something corroborates part of it
    self_asserted       only the applicant says so, and nothing contradicts it
    contradicted        a source disagrees with the applicant
    irrelevant          true, but says nothing about their candidacy
    unable_to_verify    a source should exist and could not be reached

`self_asserted` and `unable_to_verify` are NOT failures. They are routing
states: they mean a human should ask. Only `contradicted` is negative evidence.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

STATUSES = ("verified", "partially_supported", "self_asserted",
            "contradicted", "irrelevant", "unable_to_verify")

CLAIM_TYPES = ("traction", "revenue", "audience", "artifact", "role",
               "education", "funding", "team", "recognition", "other")

# How much each status contributes to believing an applicant overall. Note that
# self_asserted is mildly positive, not zero: someone who states a checkable
# thing and turns out to be right most of the time is not the same as someone
# who states nothing. Contradiction is heavily negative — it is the only signal
# here that is genuinely bad news rather than merely absent news.
# Calibration note: an applicant whose claims are ALL self-asserted and none
# contradicted should land near the middle of the scale — "some material claims
# are corroborated, the largest ones are not" — not near zero. At a weight of
# 0.25 they scored 0.85 of 4, which is the exact NDA bias this module exists to
# avoid, arriving through the back door. Absence of corroboration is not
# evidence against; only `contradicted` is.
STATUS_WEIGHT = {"verified": 1.0, "partially_supported": 0.75, "self_asserted": 0.55,
                 "unable_to_verify": 0.45, "irrelevant": 0.0, "contradicted": -1.2}

_NEG = (r"(?:not|never|no|without|don'?t|haven'?t|hasn'?t|didn'?t|isn'?t|aren'?t"
        r"|lack|instead of|failed to|değil|hiç|yok|olmadan|asla)")
_FIRST = r"(?:\bi\b|\bmy\b|\bmine\b|\bwe\b|\bour\b|ben(?:im)?|biz(?:im)?)"
_THIRD = (r"(?:competitor|rival|\bthey\b|\btheir\b|the (?:client|company|team) i "
          r"(?:joined|worked)|my (?:employer|manager|boss)|rakip|onlar)")

_QUANT = re.compile(
    r"(?P<num>\d[\d.,]*)\s*(?P<mult>k|m|bn|bin|milyon|million|thousand|billion)?\s*\+?\s*"
    r"(?P<unit>mrr|arr|revenue|ciro|users?|customers?|clients?|subscribers?|followers?|"
    r"members?|downloads?|installs?|stars?|roas|employees?|kullanıcı|müşteri|üye)", re.I)

_MULT = {"k": 1e3, "bin": 1e3, "thousand": 1e3, "m": 1e6, "milyon": 1e6,
         "million": 1e6, "bn": 1e9, "billion": 1e9}

_TYPE_HINTS = [
    ("revenue", r"mrr|arr|revenue|ciro|profit|paying"),
    ("audience", r"subscriber|follower|newsletter|audience|impression|reach"),
    ("traction", r"user|customer|client|download|install|signup|waitlist"),
    ("funding", r"raise|raised|seed|pre-seed|series|investor|fund|angel|yc\b"),
    ("team", r"team of|hired|employee|co-?founder|headcount"),
    ("recognition", r"award|featured|top \d|winner|selected for"),
    ("education", r"university|bsc|msc|phd|degree|graduated"),
    ("role", r"\bi (?:am|was|work|led|managed|built|founded)\b"),
]

_AGENCY = re.compile(
    r"\b(founded|co-?founded|started|launched|initiated|built from scratch|"
    r"bootstrapped|self-taught|on my own|nobody asked|side project|shipped my|"
    r"created|organis?ed|ran my own|kurdum|başlattım)\b", re.I)


def _num(raw: str, mult: str | None) -> float:
    try:
        v = float(raw.replace(",", "").rstrip("."))
    except ValueError:
        return 0.0
    return v * _MULT.get((mult or "").lower(), 1.0)


@dataclass
class Claim:
    text: str
    claim_type: str = "other"
    source: str = "application"            # human-readable label for where this was said
    source_type: str = "application_form"  # one of evidence.SOURCE_TYPES
    applicant_supplied: bool = True        # True unless independently fetched (github/website/url)
    location: str = ""                     # "column: traction", "page 2 of 3", ...
    supporting_sources: list = field(default_factory=list)
    status: str = "self_asserted"
    ownership_confidence: float = 0.5      # is this THEIR achievement?
    claim_confidence: float = 0.5          # do we believe it happened at all?
    quantity: float | None = None
    unit: str | None = None
    context: str = ""
    negated: bool = False
    third_party: bool = False
    agency_signal: bool = False
    notes: list = field(default_factory=list)
    research: object | None = None   # research.ClaimResearch, if researched.
                                     # Read-only from the outside: nothing in
                                     # this module or research.py ever writes
                                     # `status` or `supporting_sources` from it.

    @property
    def fingerprint(self) -> str:
        norm = re.sub(r"[^a-z0-9]+", " ", self.text.lower()).strip()
        return hashlib.sha1(norm.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fingerprint"] = self.fingerprint
        if self.research is not None:
            d["research"] = self.research.to_dict()
        return d


def extract_claims(text: str, window: int = 110) -> list[Claim]:
    """Cheap, deterministic, no model. Quantitative claims with context, plus
    negation and attribution detection. Pass 1 of the cascade runs this on
    everybody, so it must stay fast and must never need the network."""
    claims: list[Claim] = []
    text = text or ""
    for m in _QUANT.finditer(text):
        lo, hi = max(0, m.start() - window), min(len(text), m.end() + window)
        ctx = re.sub(r"\s+", " ", text[lo:hi]).strip()
        before = text[max(0, m.start() - window):m.start()]
        unit = (m.group("unit") or "").lower()
        ctype = next((t for t, pat in _TYPE_HINTS if re.search(pat, ctx, re.I)), "other")
        negated = bool(re.search(_NEG + r"[^.!?]{0,40}$", before, re.I))
        third = bool(re.search(_THIRD, ctx, re.I))
        first = bool(re.search(_FIRST, ctx, re.I))
        claims.append(Claim(
            text=m.group(0).strip(), claim_type=ctype, context=ctx,
            quantity=_num(m.group("num"), m.group("mult")), unit=unit,
            negated=negated, third_party=third,
            # Attribution is a separate axis from truth. "Our competitor raised
            # $10m" may be perfectly true and still tell us nothing about them.
            ownership_confidence=0.15 if third else (0.85 if first else 0.5),
            claim_confidence=0.1 if negated else 0.5,
            status="irrelevant" if (negated or third) else "self_asserted",
            agency_signal=bool(_AGENCY.search(ctx)),
            notes=(["negated in context"] if negated else []) +
                  (["attributed to a third party"] if third else [])))
    return claims


def detect_duplicates(claims: list[Claim]) -> list[Claim]:
    """Same claim restated in three answers is one claim, not three. Without
    this, verbose applicants outscore concise ones for saying less."""
    seen: dict[str, Claim] = {}
    for c in claims:
        key = c.fingerprint
        if key in seen:
            seen[key].notes.append("restated elsewhere in the application")
        else:
            seen[key] = c
    return list(seen.values())


def detect_contradictions(claims: list[Claim], tol: float = 3.0) -> list[dict]:
    """Two claims of the same type and unit whose magnitudes differ by more than
    `tol`x. Reported for a human, never auto-scored: the usual cause is two
    different time points, which is fine, and the tool cannot tell."""
    out = []
    by_key: dict[tuple, list[Claim]] = {}
    for c in claims:
        if c.quantity and c.unit and not c.negated and not c.third_party:
            by_key.setdefault((c.claim_type, c.unit), []).append(c)
    for (ctype, unit), group in by_key.items():
        if len(group) < 2:
            continue
        lo, hi = min(group, key=lambda c: c.quantity), max(group, key=lambda c: c.quantity)
        if lo.quantity > 0 and hi.quantity / lo.quantity > tol:
            out.append({"claim_type": ctype, "unit": unit,
                        "low": lo.text, "high": hi.text,
                        "ratio": round(hi.quantity / lo.quantity, 1),
                        "note": "may be different time points — needs a human"})
    return out


def accessibility(artifacts: list[dict], claims: list[Claim]) -> dict:
    """How inspectable is this person's work? A property of their situation,
    not of their merit — kept strictly out of the quality scalar."""
    live = [a for a in artifacts if a.get("ok")]
    modalities = {a.get("modality") for a in live if a.get("modality")}
    n_claims = max(len([c for c in claims if c.status != "irrelevant"]), 1)
    covered = sum(1 for c in claims if c.supporting_sources)

    score = min(1.0, 0.45 * min(len(live), 3) / 3 + 0.35 * min(len(modalities), 3) / 3
                + 0.20 * covered / n_claims)
    band = "high" if score >= 0.6 else "partial" if score >= 0.25 else "low"
    return {
        "score": round(float(score), 3), "band": band,
        "live_artifacts": len(live), "modalities": sorted(m for m in modalities if m),
        "dead_links": sum(1 for a in artifacts if not a.get("ok")),
        # This is the whole point of the split.
        "needs_manual_verification": band == "low" and bool(claims),
        "note": ("Work is not publicly inspectable. This says nothing about "
                 "quality — route to manual verification, do not mark down."
                 if band == "low" else ""),
    }


def credibility(claims: list[Claim], access: dict) -> dict:
    """A provisional read on how much of the story holds up. Advisory only:
    the rubric item `claim_credibility` is scored by a human, and this is what
    gets proposed to them, with the reasoning attached."""
    material = [c for c in claims if c.status != "irrelevant"]
    if not material:
        return {"score": None, "n_material": 0, "contradicted": 0,
                "reason": "no material claims found — nothing to assess"}

    num = sum(STATUS_WEIGHT.get(c.status, 0) * max(c.ownership_confidence, 0.1)
              for c in material)
    raw = num / len(material)
    contradicted = sum(1 for c in material if c.status == "contradicted")

    # Ceiling, not a penalty: with nothing inspectable we cannot claim high
    # confidence, but we also do not push the score down toward zero. The
    # difference between "capped at 2.5" and "scored 1" is the whole argument.
    ceiling = {"high": 4.0, "partial": 3.2, "low": 2.5}[access["band"]]
    score = max(0.0, min(ceiling, 4.0 * max(raw, 0.0)))
    if contradicted:
        score = min(score, 1.5)

    return {"score": round(float(score), 2), "n_material": len(material),
            "verified": sum(1 for c in material if c.status == "verified"),
            "self_asserted": sum(1 for c in material if c.status == "self_asserted"),
            "contradicted": contradicted,
            "ceiling_applied": ceiling if score >= ceiling - 1e-9 else None,
            "reason": ("contradicted claims cap this at 1.5" if contradicted else
                       f"capped at {ceiling} by {access['band']} evidence accessibility"
                       if score >= ceiling - 1e-9 else
                       "derived from claim statuses weighted by ownership confidence")}


def research_pack(app, summary: str = "") -> dict:
    """The reviewer-facing dossier. Everything a human needs to confirm or
    overturn a proposed score, in one object, with provenance on every line."""
    from .evidence import EvidenceSpan, attribute
    from .research import research_summary

    spans = getattr(app, "evidence", None) or [
        EvidenceSpan(text=app.text or "", source_type="application_form",
                     source_label="application form", applicant_supplied=True)]
    if getattr(app, "claims", None):
        claims = detect_duplicates(app.claims)  # already attributed in triage pass 1
    else:
        claims = detect_duplicates(extract_claims(app.text))
        attribute(claims, spans)
    arts = app.artifacts
    acc = accessibility(arts, claims)
    cred = credibility(claims, acc)
    quantified = [c for c in claims if c.quantity and not c.negated and not c.third_party]
    return {
        "id": app.id, "name": app.name, "city": app.city,
        "summary": summary or app.signals.get("summary", ""),
        "claims": [c.to_dict() for c in claims],
        "n_claims": len(claims),
        "quantified_claims": len(quantified),
        "largest_claim": (max(quantified, key=lambda c: c.quantity).to_dict()
                          if quantified else None),
        "flagged": [c.to_dict() for c in claims if c.negated or c.third_party],
        "contradictions": detect_contradictions(claims),
        "artifacts": [{"url": a["url"], "ok": a.get("ok"), "modality": a.get("modality"),
                       "title": (a.get("title") or "")[:120]} for a in arts],
        "accessibility": acc,
        "credibility": cred,
        "agency_evidence": [c.context for c in claims if c.agency_signal][:5],
        "missing_evidence": _missing(app, claims, acc),
        "research": research_summary(app),
        "evidence_sources": [s.to_dict() for s in spans],
        "attachments": getattr(app, "attachments", []),
        "provenance": {
            "claims_from": "deterministic extraction (no model)",
            "source_types_present": sorted({s.source_type for s in spans if s.ok}),
        },
    }


def _missing(app, claims, acc) -> list[str]:
    gaps = []
    if not app.artifacts:
        gaps.append("no links submitted at all")
    if acc["dead_links"]:
        gaps.append(f"{acc['dead_links']} submitted link(s) did not resolve")
    if any(c.quantity and not c.supporting_sources for c in claims):
        gaps.append("quantitative claims with no corroborating source")
    if not app.github and "code_host" not in acc["modalities"]:
        gaps.append("no code host — expected for engineering-heavy claims, not for others")
    return gaps
