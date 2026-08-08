"""Stage B — human-confirmed qualification.

    M  --(human intensive)-->  K

One question, and composition is not part of it:

    Is this applicant independently strong enough to belong in the pool?

The rule the whole architecture rests on: **everyone in the qualified set is
someone Exposure would be comfortable admitting even if cohort composition did
not exist.** Stage C then optimises only inside that set, which means the
optimiser can never rescue a weak applicant for being rare. Rarity earns a seat
among the qualified; it does not earn qualification.

The workflow is confirmation, not blank-form scoring. For each dimension the
reviewer sees a proposed score, the anchor it was matched against, the evidence
behind it, the counter-evidence, and how uncertain the proposal is. Confirming a
correct proposal should take two seconds; the reviewer's attention belongs on
the ones that are wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ScoreProposal:
    item: str
    proposed: float | None
    anchor: str
    evidence: list = field(default_factory=list)
    counter_evidence: list = field(default_factory=list)
    uncertainty: float = 0.5
    source: str = "auto"

    def to_dict(self) -> dict:
        return {"item": self.item, "proposed": self.proposed, "anchor": self.anchor,
                "evidence": self.evidence[:4], "counter_evidence": self.counter_evidence[:3],
                "uncertainty": round(self.uncertainty, 2), "source": self.source}


def propose_quality(app, rubric) -> list[ScoreProposal]:
    """What the machine is willing to propose, and — importantly — what it
    refuses to propose. Agency is left blank on purpose: judging whether
    somebody originated work or executed it requires reading their story, and a
    keyword count that guessed at it would be confidently wrong in exactly the
    cases that matter."""
    pack = app.signals.get("research_pack") or {}
    cred = pack.get("credibility") or {}
    acc = pack.get("accessibility") or {}
    props: list[ScoreProposal] = []

    def anchor(item, lvl):
        spec = rubric.quality.get(item, {})
        return spec.get("anchors", {}).get(int(round(lvl)), "") if lvl is not None else ""

    c = cred.get("score")
    props.append(ScoreProposal(
        "claim_credibility", c, anchor("claim_credibility", c),
        evidence=[f"{cred.get('verified', 0)} verified, "
                  f"{cred.get('self_asserted', 0)} self-asserted of "
                  f"{cred.get('n_material', 0)} material claims",
                  cred.get("reason", "")],
        counter_evidence=([f"{cred['contradicted']} contradicted claim(s)"]
                          if cred.get("contradicted") else []) +
                         ([acc.get("note")] if acc.get("note") else []),
        uncertainty=0.7 if acc.get("band") == "low" else 0.35))

    # Deliberately unproposed.
    props.append(ScoreProposal(
        "agency", None, "",
        evidence=pack.get("agency_evidence", []),
        counter_evidence=[], uncertainty=1.0, source="human_only"))

    big = pack.get("largest_claim")
    mag = None
    if big and big.get("quantity"):
        q = big["quantity"]
        mag = 4.0 if q >= 1e5 else 3.0 if q >= 1e4 else 2.0 if q >= 1e3 else 1.0
    elif acc.get("live_artifacts"):
        mag = 1.0
    props.append(ScoreProposal(
        "outcome_magnitude", mag, anchor("outcome_magnitude", mag),
        evidence=[big["context"]] if big else [],
        counter_evidence=(["largest claim has no corroborating source"]
                          if big and not big.get("supporting_sources") else []),
        uncertainty=0.6 if big and not big.get("supporting_sources") else 0.4))

    days = app.signals.get("github_commit_recency_days")
    vel = None
    if days is not None:
        vel = 4.0 if days <= 14 else 3.0 if days <= 60 else 2.0 if days <= 180 else 1.0
    elif acc.get("live_artifacts", 0) >= 2:
        vel = 2.0
    props.append(ScoreProposal(
        "shipping_velocity", vel, anchor("shipping_velocity", vel),
        evidence=([f"last public commit {days} days ago"] if days is not None else
                  [f"{acc.get('live_artifacts', 0)} live artifacts"]),
        counter_evidence=(["public commit history is not the whole picture for "
                           "non-engineering work"] if days is None else []),
        uncertainty=0.5))

    props.append(ScoreProposal(
        "reciprocity", None, "", evidence=[], counter_evidence=[],
        uncertainty=1.0, source="human_only"))
    return props


def apply_proposals(app, rubric) -> None:
    app.signals["proposals"] = [p.to_dict() for p in propose_quality(app, rubric)]
    for p in propose_quality(app, rubric):
        if p.proposed is not None and app.quality.get(p.item) is None:
            app.quality[p.item] = float(p.proposed)


# ---------------------------------------------------------------------------
# The qualified set
# ---------------------------------------------------------------------------

def qualified_set(apps, rubric) -> dict:
    """C = { i : independently admissible }. Nothing about the rest of the pool
    enters this decision."""
    qualified, blocked = [], []
    for a in apps:
        reasons = []
        if not a.directions or not any(v for v in a.directions.values() if v):
            reasons.append("no direction scores")
        missing = [k for k in rubric.quality_keys if a.quality.get(k) is None]
        if missing:
            reasons.append("unscored: " + ", ".join(missing))
        g = rubric.policy["gates"]
        if not missing:
            if (a.quality.get("claim_credibility") or 0) < g["min_claim_credibility"]:
                reasons.append("claim credibility below floor")
            if (a.quality.get("agency") or 0) < g["min_agency"]:
                reasons.append("builder agency below floor")
            if rubric.quality_scalar(a.quality) < g["min_quality"]:
                reasons.append("overall quality below floor")
        if g.get("require_human_confirmation") and a.score_source not in ("human",):
            reasons.append("not yet human-confirmed")
        (blocked if reasons else qualified).append(
            a if not reasons else (a, reasons))

    blocked_pairs = [(a, r) for a, r in (b if isinstance(b, tuple) else (b, []) for b in blocked)]
    return {
        "qualified": qualified,
        "blocked": [{"id": a.id, "name": a.name, "reasons": r} for a, r in blocked_pairs],
        "n_qualified": len(qualified),
        "rule": ("Everyone here is admissible on their own. Composition runs "
                 "only inside this set and can never rescue anybody into it."),
    }


# ---------------------------------------------------------------------------
# Reviewer reliability
# ---------------------------------------------------------------------------

def dual_review_sample(apps, rubric, n: int = 60, seed: int = 0) -> dict:
    """Who gets a second independent reviewer.

    Not a uniform sample. Reliability measured only on easy cases is
    meaninglessly high, and measured only on hard cases is a lower bound on a
    population nobody can define — so the sample is stratified across both,
    plus the strata where disagreement is diagnostic.
    """
    rng = np.random.default_rng(seed)
    scored = [a for a in apps if any(v is not None for v in a.quality.values())]
    if not scored:
        return {"sample": [], "strata": {}}

    q = np.array([rubric.quality_scalar(a.quality) for a in scored])
    lo, hi = rubric.policy["gates"]["min_quality"] - 0.4, rubric.policy["gates"]["min_quality"] + 0.4
    dirs = np.array([[float(a.directions.get(k) or 0) for k in rubric.direction_keys]
                     for a in scored])
    spread = dirs.std(axis=1) if dirs.size else np.zeros(len(scored))
    disagree = np.array([_disagreement(a) for a in scored])

    strata = {
        "borderline": [i for i in range(len(scored)) if lo <= q[i] <= hi],
        "unusual_profile": list(np.argsort(-spread)[:max(6, len(scored) // 10)]),
        "model_human_disagreement": list(np.argsort(-disagree)[:max(6, len(scored) // 10)]),
        "calibration_clear_accept": list(np.argsort(-q)[:max(4, len(scored) // 20)]),
        "calibration_clear_reject": list(np.argsort(q)[:max(4, len(scored) // 20)]),
    }
    quota = {"borderline": 0.40, "unusual_profile": 0.20,
             "model_human_disagreement": 0.20,
             "calibration_clear_accept": 0.10, "calibration_clear_reject": 0.10}

    chosen: list[int] = []
    for name, idxs in strata.items():
        want = max(1, int(round(n * quota[name])))
        pool = [i for i in idxs if i not in chosen]
        if pool:
            chosen += list(rng.choice(pool, size=min(want, len(pool)), replace=False))
    return {
        "sample": [scored[i].id for i in chosen],
        "strata": {k: len([i for i in v if i in chosen]) for k, v in strata.items()},
        "note": ("Stratified, not uniform: agreement measured only on easy cases "
                 "is meaninglessly high."),
    }


def _disagreement(app) -> float:
    props = {p["item"]: p["proposed"] for p in app.signals.get("proposals", [])
             if p["proposed"] is not None}
    if not props:
        return 0.0
    d = [abs(float(app.quality[k]) - float(v)) for k, v in props.items()
         if app.quality.get(k) is not None]
    return float(np.mean(d)) if d else 0.0


def disagreement_table(apps) -> list[dict]:
    rows = [{"id": a.id, "name": a.name, "delta": round(_disagreement(a), 2)}
            for a in apps if a.signals.get("proposals")]
    return sorted(rows, key=lambda r: -r["delta"])
