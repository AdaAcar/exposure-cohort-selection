"""Tier 0 — evidence discovery. Deliberately NOT scoring.

WHAT CHANGED AND WHY
--------------------
The previous Tier 0 assigned provisional direction scores from keyword
matches. Bag-of-words cannot represent negation or attribution, so it
systematically produced confident nonsense:

    "I have never worked with RAG or agents"   -> high applied_ai
    "Our competitor raised $10m"               -> capital traction
    "I worked with a team of 15"               -> built a team of 15

With ~150 applications for 25 places, an autonomous filtering model was never
the thing that was needed. What is needed is review efficiency. So Tier 0 now
does only two jobs:

  1. Resolve claimed links and classify them by MODALITY, so the reviewer sees
     what is real. Nothing here is direction-aware.
  2. Surface candidate EVIDENCE SPANS — quantities in context, with negation
     and first-person attribution flags — as pointers for a reader, never as
     scores.

It sets exactly two quality items, both derived from artifacts rather than
prose: evidence_verifiability and shipping_velocity. outcome_magnitude and
reciprocity are left as None because they require reading sentences, and are
filled at Tier 1-2.

NEUTRALITY
----------
Tier 0 no longer computes directions, so a direction-biased gate is now
impossible by construction rather than by discipline. What can still go wrong
is modality bias — a gate that quietly favours applicants whose evidence
happens to live on a code host. `modality_balance_report` checks exactly that.
"""

from __future__ import annotations

import re

from .rubric import Applicant, Rubric

# Modality classification is direction-neutral on purpose: a resolving App
# Store listing, pricing page, ad dashboard and code repo are all one unit of
# evidence. Weighting them differently is what deletes whole directions.
MODALITY_PATTERNS = [
    ("code_host", r"github\.com|gitlab\.com|codeberg\.org|huggingface\.co"),
    ("app_store", r"apps\.apple\.com|play\.google\.com|steampowered\.com|itch\.io"),
    ("publication", r"arxiv\.org|doi\.org|scholar\.google|/papers?/|substack\.com|medium\.com"),
    ("marketplace", r"producthunt\.com|shopify\.|gumroad\.com|etsy\.com|amazon\.\w+/dp"),
    ("company_registry", r"crunchbase\.com|pitchbook\.com|angel\.co|wellfound\.com"),
    ("social_audience", r"youtube\.com|tiktok\.com|instagram\.com|x\.com|twitter\.com"),
    ("live_product", r"."),                       # fallback for any live site
]

QUANTITY_RE = re.compile(
    r"(?P<num>\d[\d.,]*)\s*(?P<mult>k|m|bin|milyon|million|thousand)?\s*\+?\s*"
    r"(?P<unit>mrr|arr|revenue|ciro|users?|customers?|clients?|subscribers?|"
    r"followers?|members?|downloads?|kullanıcı|müşteri|üye|roas|stars?)", re.I)

NEGATORS = r"(?:not|never|no|without|don'?t|haven'?t|hasn'?t|didn'?t|isn'?t|" \
           r"aren'?t|lack|instead of|değil|hiç|yok|olmadan|asla)"
FIRST_PERSON = r"(?:\bi\b|\bmy\b|\bwe\b|\bour\b|\bme\b|ben|biz|benim|bizim)"
THIRD_PARTY = r"(?:competitor|rival|they|their|company i (?:joined|worked)|" \
              r"the client|customer'?s|rakip|onlar)"


def classify_modality(url: str) -> str:
    for name, pat in MODALITY_PATTERNS:
        if re.search(pat, url, re.I):
            return name
    return "live_product"


def extract_spans(text: str, window: int = 90) -> list[dict]:
    """Candidate quantitative claims with context, negation and attribution
    flags. These are POINTERS FOR A READER. They are never converted to
    scores — that is the whole point of the rewrite."""
    spans = []
    for m in QUANTITY_RE.finditer(text or ""):
        lo, hi = max(0, m.start() - window), min(len(text), m.end() + window)
        ctx = text[lo:hi]
        before = text[max(0, m.start() - window):m.start()]
        spans.append({
            "quote": m.group(0).strip(),
            "unit": (m.group("unit") or "").lower(),
            "context": re.sub(r"\s+", " ", ctx).strip(),
            "negated": bool(re.search(NEGATORS + r"[^.!?]{0,40}$", before, re.I)),
            "first_person": bool(re.search(FIRST_PERSON, before, re.I)),
            "third_party": bool(re.search(THIRD_PARTY, ctx, re.I)),
        })
    return spans


def _reliable(spans: list[dict]) -> list[dict]:
    return [s for s in spans if not s["negated"] and not s["third_party"]]


def auto_quality(app: Applicant) -> dict:
    """Only the two items an artifact can settle. The rest are left None and
    must be filled by a reader — returning a fabricated number would be worse
    than returning nothing."""
    s = app.signals
    live = s.get("n_links_live", 0)
    claimed = s.get("n_links_claimed", 0)

    verifiability = 0.0
    if claimed:
        verifiability = 1.0 + 3.0 * s.get("live_ratio", 0.0)
    if live >= 1:
        verifiability = max(verifiability, 2.0)
    if live >= 3 and s.get("live_ratio", 0) > 0.8:
        verifiability = 4.0

    days = s.get("github_commit_recency_days")
    velocity = None
    if days is not None:
        velocity = 4.0 if days <= 14 else 3.0 if days <= 60 else 2.0 if days <= 180 else 1.0
    if live >= 2:
        velocity = max(velocity or 0.0, 2.0)

    # claim_credibility is proposed by claims.credibility(), which reasons over
    # claim statuses rather than counting live links, and is capped rather than
    # penalised when evidence is inaccessible. Everything else needs a reader.
    return {"claim_credibility": None, "agency": None, "outcome_magnitude": None,
            "shipping_velocity": velocity, "reciprocity": None}


def run_tier0(apps: list[Applicant], rubric: Rubric) -> tuple[list[Applicant], list[Applicant]]:
    for app in apps:
        for a in app.artifacts:
            a["modality"] = classify_modality(a["url"]) if a.get("ok") else None
        app.evidence_spans = extract_spans(app.text)
        app.signals["reliable_spans"] = len(_reliable(app.evidence_spans))
        app.signals["flagged_spans"] = len(app.evidence_spans) - app.signals["reliable_spans"]
        app.quality = auto_quality(app)
        app.directions = {}                 # Tier 0 does not do directions
        app.score_source = "auto"

    # Tier 0 no longer gates on quality — that is Stage B's job, and gating on
    # partial scores here would reject people for not having been read yet.
    kept, rejected = list(apps), []

    kept.sort(key=lambda a: (len(a.verified_artifacts), len(a.modalities)), reverse=True)
    n = rubric.policy.get("tier0_shortlist")
    if n and len(kept) > n:
        for app in kept[n:]:
            app.notes.append("tier0: below shortlist cutoff")
        rejected += kept[n:]
        kept = kept[:n]
    return kept, rejected


def modality_balance_report(before: list[Applicant], after: list[Applicant]) -> dict:
    """Share of the pool holding evidence in each modality, before and after
    the gate. Direction bias is impossible here now, but modality bias is not:
    a gate that quietly favours code hosts still removes the people whose work
    lives on ad platforms and storefronts."""
    names = [m for m, _ in MODALITY_PATTERNS]

    def share(pool):
        n = max(1, len(pool))
        return {m: 100.0 * sum(1 for a in pool if m in a.modalities) / n for m in names}

    b, a = share(before), share(after)
    return {m: {"before_pct": round(b[m], 1), "after_pct": round(a[m], 1),
                "delta": round(a[m] - b[m], 1),
                "biased": b[m] >= 2.0 and abs(a[m] - b[m]) > 8.0}
            for m in names}
