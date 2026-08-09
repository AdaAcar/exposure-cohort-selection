"""Stage A — high-recall triage.

    N  --(cheap, high recall)-->  M

This stage answers exactly one question: *is this person worth expensive human
review?* It does not rank for diversity, it does not touch the capability
geometry, and it never uses novelty or atypicality to reject anybody. Rarity is
a Stage C concept; using it here would filter people out for being unusual,
which is the precise opposite of what Exposure wants.

TWO IDEAS DO ALL THE WORK
-------------------------

1. Asymmetric thresholds. A false positive costs a reviewer a few minutes. A
   false negative loses someone who should have been in the batch, silently,
   with no way to ever find out. So the bands are deliberately lopsided:
   anything not clearly spam or clearly outstanding goes to a human.

       p >= t_high   -> advance
       p <  t_low    -> hold, low priority, WITH A REASON
       otherwise     -> human triage

   Note there is no automatic `reject` band. Reject is reserved for hard,
   checkable rules — empty submission, duplicate, spam — and is never the
   output of a score. A probabilistic model does not get to end someone's
   application on its own.

2. A cascade. The expensive work runs on a shrinking head of the pool:

       C = c1*N + c2*M1 + c3*M2,      M2 << M1 << N

   Pass 1 is parsing and lexical signals for everyone, no network. Pass 2
   resolves links for plausible candidates. Pass 3 reads deeply, and only for
   the uncertain band — which is where reading actually changes a decision.

   This is what makes dM/dN small. It is not that the optimiser gets faster;
   the optimiser was never the bottleneck. It is that human attention and
   expensive computation both concentrate on ambiguity instead of volume.

CALIBRATION
-----------
`p` is currently a transparent logistic score over hand-set weights. It is not
a calibrated probability and this module does not pretend otherwise — the field
is named `review_worthiness` everywhere it is reported. `fit_triage` replaces
the weights by logistic regression as soon as Exposure has labelled historical
decisions. Until then the weights and thresholds live in rubric.yaml where
anyone can see and change them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .claims import detect_duplicates, extract_claims, research_pack
from .evidence import EvidenceSpan, attribute

FEATURES = ["form_completeness", "has_resolvable_links", "artifact_breadth",
            "quantified_claims", "agency_language", "recent_activity",
            "spam_signals", "duplicate"]

STATES = ("advance", "human_triage", "hold", "reject")

_SPAM = re.compile(r"(crypto giveaway|guaranteed returns|click here|buy followers|"
                   r"seo services|\bhttps?://bit\.ly|casino|forex signals)", re.I)
_AGENCY_WORDS = re.compile(
    r"\b(founded|co-?founded|started|launched|initiated|bootstrapped|self-taught|"
    r"on my own|side project|shipped|created|organis?ed|built)\b", re.I)


@dataclass
class TriageResult:
    id: str
    state: str
    review_worthiness: float
    reason: str
    features: dict
    pass_reached: int
    uncertain: bool

    def to_dict(self) -> dict:
        return {"id": self.id, "state": self.state, "reason": self.reason,
                "review_worthiness": round(self.review_worthiness, 3),
                "features": {k: round(v, 3) for k, v in self.features.items()},
                "pass_reached": self.pass_reached, "uncertain": self.uncertain}


# ---------------------------------------------------------------------------
# Pass 1 — everyone. No network, no model.
# ---------------------------------------------------------------------------

def pass1_features(app, seen_fingerprints: set) -> dict:
    text = app.text or ""
    words = len(text.split())
    urls = [u for u in ([app.website] + list(app.product_urls)) if u]
    claims = detect_duplicates(extract_claims(text))
    # `text` is the whole corpus (form answers, plus any applicant-uploaded
    # PDF text folded in at load time) so extraction itself is unchanged from
    # before evidence spans existed — CSV-only applicants get byte-identical
    # claims. This only attaches, per claim, which span it actually came from.
    spans = app.evidence or [EvidenceSpan(text=text, source_type="application_form",
                                          source_label="application form",
                                          applicant_supplied=True)]
    attribute(claims, spans)
    app.claims = claims
    quantified = [c for c in claims if c.quantity and not c.negated and not c.third_party]

    # Full normalised text AND the submitted links. Hashing a 400-character
    # prefix flagged 76 of 160 synthetic applicants as duplicates, because
    # people answering the same form open the same way. A duplicate is the same
    # submission twice, not a similar-sounding opening paragraph.
    fp = hash((re.sub(r"[^a-z0-9]+", "", text.lower()),
               tuple(sorted(_host(u) for u in urls)), (app.github or "").lower()))
    duplicate = 1.0 if fp in seen_fingerprints else 0.0
    seen_fingerprints.add(fp)

    return {
        "form_completeness": min(1.0, words / 220.0),
        # Pass 1 has not resolved anything yet — this is "did they even give us
        # something checkable", which is a different question from "is it live".
        "has_resolvable_links": min(1.0, (len(urls) + bool(app.github)) / 3.0),
        "artifact_breadth": min(1.0, len({_host(u) for u in urls}) / 3.0),
        "quantified_claims": min(1.0, len(quantified) / 4.0),
        "agency_language": min(1.0, len(_AGENCY_WORDS.findall(text)) / 5.0),
        "recent_activity": 1.0 if re.search(r"20(2[4-9]|3\d)", text) else 0.4,
        "spam_signals": 1.0 if _SPAM.search(text) else 0.0,
        "duplicate": duplicate,
    }


def _cascade_budget(n: int, cfg: dict, name: str, coef: float, expo: float,
                    floor: int) -> int:
    """Same sublinear shape for the expensive computation passes. A fraction of
    N would make cost grow linearly, which is exactly what the cascade exists to
    avoid — c1*N + c2*M1 + c3*M2 only helps if M1 and M2 are sublinear in N."""
    coef = float(cfg.get(f"{name}_coef", coef))
    expo = float(cfg.get(f"{name}_exponent", expo))
    floor = int(cfg.get(f"{name}_min", floor))
    return int(min(n, max(floor, round(coef * (max(n, 1) ** expo)))))


def _host(u: str) -> str:
    m = re.match(r"https?://([^/]+)", u or "")
    return (m.group(1) if m else u or "").lower().replace("www.", "")


def score(features: dict, weights: dict, bias: float) -> float:
    z = bias + sum(weights.get(k, 0.0) * features.get(k, 0.0) for k in FEATURES)
    return 1.0 / (1.0 + math.exp(-z))


def hard_reject(features: dict, app) -> str | None:
    """Only checkable facts end an application here. Never a score."""
    if features["duplicate"] >= 1.0:
        return "duplicate of an earlier submission"
    if features["spam_signals"] >= 1.0:
        return "spam patterns in the submission"
    if not (app.text or "").strip() and not app.artifacts and not app.github:
        return "empty submission — no text, no links"
    return None


# ---------------------------------------------------------------------------
# Cascade
# ---------------------------------------------------------------------------

def run_triage(apps, rubric, resolve_fn=None, deep_fn=None, cfg: dict | None = None):
    """Three passes over a shrinking head of the pool.

    resolve_fn(subset) performs pass-2 network resolution in place.
    deep_fn(subset)    performs pass-3 model reading in place.
    Both are injected so this module stays testable without the network.
    """
    cfg = cfg or getattr(rubric, "triage", {}) or {}
    w = cfg.get("weights", {})
    bias = float(cfg.get("bias", -2.0))
    t_hi, t_lo = float(cfg.get("t_high", 0.62)), float(cfg.get("t_low", 0.18))

    # ---- pass 1: all N -----------------------------------------------------
    seen: set = set()
    results: dict = {}
    for app in apps:
        f = pass1_features(app, seen)
        why = hard_reject(f, app)
        p = score(f, w, bias)
        results[app.id] = TriageResult(app.id, "reject" if why else "hold", p,
                                       why or "", f, 1, False)

    live = [a for a in apps if results[a.id].state != "reject"]
    ranked = sorted(live, key=lambda a: -results[a.id].review_worthiness)

    # ---- pass 2: plausible head only ---------------------------------------
    n2 = _cascade_budget(len(ranked), cfg, "pass2", coef=20.0, expo=0.42, floor=80)
    pass2 = ranked[:min(n2, len(ranked))]
    if resolve_fn and pass2:
        resolve_fn(pass2)
    for app in pass2:
        r = results[app.id]
        live_links = sum(1 for x in app.artifacts if x.get("ok"))
        total = max(len(app.artifacts), 1)
        r.features["has_resolvable_links"] = min(1.0, live_links / 2.0)
        r.features["artifact_breadth"] = min(
            1.0, len({x.get("modality") for x in app.artifacts if x.get("ok")}) / 3.0)
        days = app.signals.get("github_commit_recency_days")
        if days is not None:
            r.features["recent_activity"] = 1.0 if days <= 90 else 0.6 if days <= 365 else 0.3
        if app.artifacts and live_links == 0:
            r.reason = "no submitted link resolved — verify manually before rejecting"
        r.review_worthiness = score(r.features, w, bias)
        r.pass_reached = 2

    # ---- pass 3: the uncertain band, where reading changes the answer -------
    band = [a for a in pass2 if t_lo <= results[a.id].review_worthiness <= t_hi]
    top = [a for a in pass2 if results[a.id].review_worthiness > t_hi]
    n3 = _cascade_budget(len(apps), cfg, "pass3", coef=8.0, expo=0.40, floor=40)
    pass3 = (band + top)[:min(n3, len(band) + len(top))]
    if deep_fn and pass3:
        deep_fn(pass3)
    for app in pass3:
        results[app.id].pass_reached = 3

    # ---- budgeted review pool ----------------------------------------------
    # Thresholds alone do NOT bound human effort: if the pool doubles, the band
    # between them roughly doubles too, and M grows linearly with N. The budget
    # is what actually delivers dM/dN << 1 — human attention is a fixed, slowly
    # growing resource spent on the most review-worthy cases, and the rest are
    # held with a stated reason rather than silently dropped.
    budget = review_budget(len(apps), cfg)
    ordered = sorted(live, key=lambda a: -results[a.id].review_worthiness)
    in_budget = {a.id for a in ordered[:budget]}

    for app in apps:
        r = results[app.id]
        if r.state == "reject":
            continue
        p = r.review_worthiness
        if app.id not in in_budget:
            r.state = "hold"
            r.reason = (f"outside this round's review budget of {budget} "
                        f"(ranked below it on review-worthiness) — held, not rejected")
        elif p >= t_hi:
            r.state, r.reason = "advance", "clears the automatic-advance threshold"
        elif p < t_lo:
            r.state = "hold"
            r.reason = r.reason or ("little checkable signal in the submission — held "
                                    "at low priority, not rejected")
        else:
            r.state, r.uncertain = "human_triage", True
            r.reason = r.reason or "ambiguous — a human decides whether to review fully"
        app.signals["triage"] = r.to_dict()
        app.signals["research_pack"] = research_pack(app)
    results["__budget__"] = budget
    return {k: v for k, v in results.items() if k != "__budget__"}


def review_budget(n: int, cfg: dict) -> int:
    """How many applicants a human will look at, as a function of how many
    applied. Sublinear on purpose.

        M = max(min_budget, coef * N^exponent)

    At the configured defaults: 150 -> 60, 1500 -> ~149, 15000 -> ~374, so
    dM/dN falls from 0.067 to 0.017 as the pool grows by two orders of
    magnitude. The numbers are not sacred; the exponent being well below 1 is.
    """
    coef = float(cfg.get("review_budget_coef", 8.0))
    expo = float(cfg.get("review_budget_exponent", 0.40))
    floor = int(cfg.get("review_budget_min", 60))
    return int(min(n, max(floor, round(coef * (max(n, 1) ** expo)))))


def band_health(results: dict, cfg: dict) -> dict:
    """Are the thresholds doing anything?

    An empty band is a silent miscalibration: if nothing ever clears t_high,
    every applicant lands in human triage and the automatic advance path is
    decorative. If nothing ever falls below t_low, the budget is doing all the
    filtering and the threshold is decorative. Either way the operator should
    be told, because both look like normal output.
    """
    ps = sorted(r.review_worthiness for r in results.values())
    if not ps:
        return {"ok": False, "note": "no applicants"}
    t_hi, t_lo = float(cfg.get("t_high", 0.62)), float(cfg.get("t_low", 0.18))
    counts = {s: sum(1 for r in results.values() if r.state == s) for s in STATES}
    warnings = []
    if counts["advance"] == 0 and max(ps) < t_hi:
        warnings.append(f"nothing reaches t_high={t_hi} (max p={max(ps):.3f}) — the "
                        f"automatic-advance band never fires. Lower t_high or "
                        f"recalibrate the weights.")
    if counts["hold"] and min(ps) >= t_lo and counts["reject"] == 0:
        warnings.append(f"nothing falls below t_low={t_lo} — holds are coming entirely "
                        f"from the review budget, not the threshold.")
    return {"ok": not warnings, "warnings": warnings,
            "p_quantiles": {q: round(ps[int(q / 100 * (len(ps) - 1))], 3)
                            for q in (0, 25, 50, 75, 100)},
            "counts": counts}


def funnel_summary(results: dict, n_total: int) -> dict:
    by = {s: sum(1 for r in results.values() if r.state == s) for s in STATES}
    reviewed = by["advance"] + by["human_triage"]
    p2 = sum(1 for r in results.values() if r.pass_reached >= 2)
    p3 = sum(1 for r in results.values() if r.pass_reached >= 3)
    return {
        "N": n_total, **by,
        "M_needing_human_attention": reviewed,
        "human_load_fraction": round(reviewed / max(n_total, 1), 3),
        "pass1_all": n_total, "pass2_resolved": p2, "pass3_deep_read": p3,
        "cost_shape": f"c1·{n_total} + c2·{p2} + c3·{p3}",
        "saved_vs_uniform": round(1 - (n_total + p2 + p3) / (3 * max(n_total, 1)), 3),
    }


# ---------------------------------------------------------------------------
# Recall and calibration
# ---------------------------------------------------------------------------

def recall_check(results: dict, known_good: set) -> dict:
    """The number that matters at this stage. `known_good` is any set of
    applicants believed to deserve review — past accepts, a reviewer's manual
    pass, a seeded sample. Recall below ~0.95 means the thresholds are too
    aggressive; fix them by lowering t_low, not by arguing about precision."""
    if not known_good:
        return {"recall": None, "note": "no labels supplied"}
    kept = {i for i, r in results.items() if r.state in ("advance", "human_triage")}
    caught = known_good & kept
    missed = sorted(known_good - kept)
    return {
        "recall": round(len(caught) / len(known_good), 3),
        "missed": missed,
        "missed_states": {i: results[i].state for i in missed if i in results},
        "verdict": ("recall is acceptable for a high-recall stage" if
                    len(caught) / len(known_good) >= 0.95 else
                    "TOO AGGRESSIVE — lower t_low. A missed strong applicant is "
                    "invisible and permanent; a false positive costs minutes."),
    }


def fit_triage(feature_rows: list[dict], labels: list[int], l2: float = 1.0) -> dict:
    """Replace the hand-set weights with logistic regression on historical
    decisions. `labels` is 1 where the applicant turned out to deserve review.

    Deliberately unregularised-away-from-zero and reported with its own
    validation: with fewer than a few hundred labelled decisions the fitted
    weights are noise, and the function says so rather than returning them
    quietly.
    """
    X = np.array([[1.0] + [r.get(k, 0.0) for k in FEATURES] for r in feature_rows], float)
    y = np.asarray(labels, float)
    if len(y) < 2 or len(set(y.tolist())) < 2:
        raise ValueError("need labelled examples of both classes")

    beta = np.zeros(X.shape[1])
    for _ in range(200):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        W = np.maximum(p * (1 - p), 1e-6)
        H = X.T @ (W[:, None] * X) + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - l2 * beta)
        beta += step
        if np.abs(step).max() < 1e-9:
            break

    p = 1.0 / (1.0 + np.exp(-X @ beta))
    ll = float(np.sum(y * np.log(np.clip(p, 1e-9, 1)) +
                      (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))))
    base = y.mean()
    ll0 = float(np.sum(y * np.log(base) + (1 - y) * np.log(1 - base)))
    return {
        "bias": float(beta[0]),
        "weights": {k: float(v) for k, v in zip(FEATURES, beta[1:])},
        "n_labels": int(len(y)), "positives": int(y.sum()),
        "mcfadden_r2": round(1 - ll / ll0, 3) if ll0 else None,
        "trustworthy": bool(len(y) >= 200 and y.sum() >= 40),
        "note": ("Fit on fewer than 200 decisions or 40 positives — these weights "
                 "are mostly noise. Keep the configured defaults."
                 if not (len(y) >= 200 and y.sum() >= 40) else
                 "Paste into rubric.yaml under triage.weights / triage.bias."),
    }
