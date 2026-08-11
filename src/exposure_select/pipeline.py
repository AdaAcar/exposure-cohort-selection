"""The funnel, end to end.

    N --[A: cheap, high recall]--> M --[B: human]--> K --[C: composition]--> 25

This module is glue. All of the substance lives in triage.py, qualify.py and
robust.py; what happens here is ordering, caching and the funnel accounting that
makes the scalability claim checkable rather than asserted.

The one architectural rule enforced here: **Stage C only ever sees the qualified
set.** There is no code path by which an unqualified applicant reaches the
optimiser, because "the algorithm let in someone weak because they were unusual"
is the failure that would end the product's credibility in one meeting.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .claims import research_pack
from .compare import build_standard_cohorts, compare_cohorts
from .enrich import Cache, derive_signals, enrich, fetch_url
from .evidence import artifact_spans, attach_documents
from .ingest import load_applications
from .qualify import (apply_proposals, disagreement_table, dual_review_sample,
                      qualified_set)
from .reliability import calibrate_noise_model
from .research import research_applicant, research_summary
from .research_model import make_model
from .robust import (classify_specifications, classify_stability, counterfactuals,
                     decision_stability)
from .search import make_provider
from .select import select_batch
from .sensitivity import specification_sensitivity
from .store import AuditEvent, Store
from .tier0 import classify_modality, modality_balance_report, run_tier0
from .triage import band_health, funnel_summary, review_budget, run_triage


class Pipeline:
    def __init__(self, rubric, out_dir="out", offline=False, github_token=None,
                research_provider=None, research_model=None, research_fetch_fn=None):
        self.rubric = rubric
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.out)
        self.offline = offline
        self.github_token = github_token
        # Injectable for tests (MockSearchProvider, a fake fetch function) —
        # the same dependency-injection idiom triage.run_triage already uses
        # for resolve_fn/deep_fn. Production leaves these None and builds
        # defaults from rubric.yaml in _research, below.
        self.research_provider = research_provider
        self.research_model = research_model
        self.research_fetch_fn = research_fetch_fn
        self.apps: list = []
        self.triage: dict = {}
        self.funnel: dict = {}
        self.balance: dict = {}
        self.timings: dict = {}

    # -- Stage A ----------------------------------------------------------
    def load(self, csv_path_or_text, is_text=False, documents=None) -> dict:
        """`documents` is an optional list of applicant-supplied PDFs
        (LinkedIn export, CV/resume) — see evidence.attach_documents. CSV-only
        callers pass nothing and get exactly the old behaviour."""
        t0 = time.time()
        if is_text:
            tmp = self.out / "_upload.csv"
            tmp.write_text(csv_path_or_text, encoding="utf-8")
            csv_path_or_text = tmp
        self.apps = load_applications(csv_path_or_text)
        doc_report = attach_documents(self.apps, documents) if documents else \
            {"matched": [], "unmatched": [], "unreadable": []}
        for a in self.apps:
            a.stage = "triage"
        self.timings["load_s"] = round(time.time() - t0, 2)
        return {"n": len(self.apps), "documents": doc_report}

    def _resolve(self, subset):
        """Pass 2 — network resolution, plausible candidates only. This is the
        line that makes the cost model real: `subset`, never `self.apps`."""
        enrich(subset, github_token=self.github_token,
               cache_path=str(self.out / ".enrich_cache.json"), offline=self.offline)
        for a in subset:
            for art in a.artifacts:
                art["modality"] = classify_modality(art["url"]) if art.get("ok") else None
            # Fold what enrich() just fetched into the same normalized shape as
            # the form/PDF spans — provenance-tagged as independently fetched,
            # never applicant_supplied, so it can never be mistaken for one of
            # the applicant's own unverified statements.
            a.evidence.extend(artifact_spans(a))

    def _deep(self, subset):
        """Pass 3 — the expensive read. Deterministic here; swap in a model call
        and only this shrinking subset pays for it. Pass 3b (external
        research, _research below) runs inside this same subset, never a
        separate budget, and strictly before the pack is built so a
        researched claim's findings are already there the first time a
        reviewer opens the applicant."""
        for a in subset:
            a.signals.update(derive_signals(a))
            a.signals["summary"] = _summarise(a)
        self._research(subset)
        for a in subset:
            a.signals["research_pack"] = research_pack(a, a.signals["summary"])

    def _research(self, subset):
        """Pass 3b — bounded, claim-driven, read-only external evidence
        research. Gated on `research.enabled` alone, not on `self.offline`:
        `offline` governs applicant-submitted link resolution (`_resolve`,
        above), and Phase 2A ships no real network SearchProvider —
        `make_provider` with no injected fixtures always returns
        NullSearchProvider, so flipping this on in rubric.yaml cannot cause
        a live network call unless a provider is explicitly injected via the
        constructor, which only tests do."""
        cfg = self.rubric.research or {}
        if not cfg.get("enabled"):
            return
        provider = self.research_provider or make_provider(cfg)
        model = self.research_model or make_model(cfg)
        fetch_fn = self.research_fetch_fn or fetch_url
        cache = Cache(str(self.out / ".enrich_cache.json"))
        max_applicants = int(cfg.get("max_applicants", 25))
        for a in subset[:max_applicants]:
            research_applicant(a, provider, model, cfg, fetch_fn=fetch_fn, cache=cache)

    def stage_a(self) -> dict:
        t0 = time.time()
        self.triage = run_triage(self.apps, self.rubric,
                                 resolve_fn=self._resolve, deep_fn=self._deep)
        run_tier0(self.apps, self.rubric)
        for a in self.apps:
            a.triage_state = self.triage[a.id].state
        advanced = [a for a in self.apps if a.triage_state in ("advance", "human_triage")]
        self.balance = modality_balance_report(self.apps, advanced)
        self.funnel = funnel_summary(self.triage, len(self.apps))
        self.funnel["review_budget"] = review_budget(len(self.apps), self.rubric.triage)
        self.funnel["band_health"] = band_health(self.triage, self.rubric.triage)
        self.timings["stage_a_s"] = round(time.time() - t0, 2)
        return self.funnel

    # -- Stage B ----------------------------------------------------------
    def review_pool(self):
        return [a for a in self.apps if a.triage_state in ("advance", "human_triage")]

    def stage_b_propose(self) -> dict:
        pool = self.review_pool()
        for a in pool:
            a.stage = "qualification"
            apply_proposals(a, self.rubric)
            for p in a.signals.get("proposals", []):
                self.store.record(AuditEvent(a.id, "propose", p["item"],
                                             proposed=p["proposed"],
                                             reviewer_id="system"))
        return {"n_pool": len(pool),
                "dual_review": dual_review_sample(pool, self.rubric),
                "human_only_items": [p["item"] for p in
                                     (pool[0].signals.get("proposals", []) if pool else [])
                                     if p["source"] == "human_only"]}

    def apply_scores(self, rows, reviewer_id="reviewer") -> dict:
        by_id = {a.id: a for a in self.apps}
        n = 0
        for row in rows:
            a = by_id.get(row.get("id"))
            if not a:
                continue
            props = {p["item"]: p["proposed"] for p in a.signals.get("proposals", [])}
            for k, v in (row.get("directions") or {}).items():
                if k in self.rubric.directions and v not in (None, ""):
                    prev = a.directions.get(k)
                    a.directions[k] = float(v)
                    self.store.record_score_change(a.id, k, prev, props.get(k),
                                                   float(v), reviewer_id,
                                                   row.get("reason", ""))
                    n += 1
            for k, v in (row.get("quality") or {}).items():
                if k in self.rubric.quality and v not in (None, ""):
                    prev = a.quality.get(k)
                    a.quality[k] = float(v)
                    self.store.record_score_change(a.id, k, prev, props.get(k),
                                                   float(v), reviewer_id,
                                                   row.get("reason", ""))
                    n += 1
            a.score_source = "human"
        return {"updated": n}

    def stage_b_qualify(self) -> dict:
        res = qualified_set(self.review_pool(), self.rubric)
        for a in res["qualified"]:
            a.stage = "qualified"
        return {"n_qualified": res["n_qualified"],
                "blocked": res["blocked"][:200], "rule": res["rule"],
                "disagreement": disagreement_table(self.review_pool())[:25]}

    def applicant_status(self, a) -> dict:
        """Per-applicant qualification, computed the same way the qualified
        set is — on a list of one. No pool-relative term can enter this
        (see test_qualification_ignores_composition_entirely), so surfacing
        it live in the reviewer workspace cannot let composition leak into
        qualification."""
        res = qualified_set([a], self.rubric)
        if res["blocked"]:
            return {"qualified": False, "reasons": res["blocked"][0]["reasons"]}
        return {"qualified": True, "reasons": []}

    def set_flag(self, a, flagged: bool, reviewer_id="reviewer", reason="") -> dict:
        """Reviewer-only uncertainty marker: 'I looked at this and I'm not
        ready to confirm or override — it needs deeper review.' Distinct from
        propose/confirm/override so the audit log keeps recording three
        separate kinds of event as three separate kinds of event."""
        a.flagged = bool(flagged)
        self.store.record(AuditEvent(a.id, "flag" if a.flagged else "unflag",
                                     reason=reason, reviewer_id=reviewer_id))
        return {"id": a.id, "flagged": a.flagged}

    # -- reviewer-noise calibration -----------------------------------------
    def calibrate(self, sheet_paths: list[str], *, attested_independent: bool = False,
                  sampling: str = "unknown") -> dict:
        """Estimate Stage-C decision-stability noise from independently
        completed dual-review sheets (reliability.calibrate_noise_model).

        Persisted to `calibration.json` in the run's output directory as a
        versioned COMPUTED artefact — rubric.yaml stays the operator's
        configuration and asserted fallback, never silently rewritten by
        this. `stage_c` only sees it if this method has been called on the
        current pipeline instance in the current process: calibration is
        never auto-loaded, because activating it is a decision an operator
        makes explicitly, not a side effect of restarting the server.

        Falls back explicitly to `provenance: "asserted"` with a named
        `fallback_reason` whenever the sufficiency gates in
        `calibrate_noise_model` are not met — this never raises on
        insufficient, non-independent or malformed calibration input, and
        never substitutes a weak estimate without saying so.
        """
        result = calibrate_noise_model(sheet_paths, self.rubric,
                                       attested_independent=attested_independent,
                                       sampling=sampling)
        self.rubric.calibration = result
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        payload = {"calibrated_at": stamp, "rubric_version": self.store.versions.rubric_version,
                  **result}
        (self.out / "calibration.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.store.versions.calibration_version = (
            stamp if result["provenance"] == "reviewer_disagreement" else "none")
        self.store.record(AuditEvent(
            "__calibration__", "calibrate", final=result["provenance"],
            reason=result.get("fallback_reason") or "", reviewer_id="operator"))
        return payload

    # -- Stage C ----------------------------------------------------------
    def vectors(self, pool):
        X = np.array([[float(a.directions.get(k) or 0.0)
                       for k in self.rubric.direction_keys] for a in pool], float)
        q = np.array([self.rubric.quality_scalar(a.quality) for a in pool], float)
        return X, q

    def stage_c(self, k=25, locked=None, excluded=None, human=None,
                n_draws=None) -> dict:
        """The recommendation, then two separate analyses OF that recommendation.

        Order matters for reading this: `select_batch` below, with every
        argument at its default, IS the recommendation. Both analyses are
        computed afterwards and neither feeds back into it — decision stability
        reruns the same model on noisy inputs, specification sensitivity reruns
        alternative models on the same inputs, and the deterministic cohort is
        unaffected by either.
        """
        t0 = time.time()
        pool = qualified_set(self.review_pool(), self.rubric)["qualified"]
        if len(pool) < 2:
            raise ValueError(f"only {len(pool)} applicants are qualified — "
                             f"Stage C runs strictly inside the qualified set")
        ids = [a.id for a in pool]
        pos = {a.id: i for i, a in enumerate(pool)}
        lock_i = [pos[x] for x in (locked or []) if x in pos]
        excl_i = [pos[x] for x in (excluded or []) if x in pos]
        k = min(k, len(pool))

        X, q = self.vectors(pool)
        sel, trace, meta = select_batch(X, q, k=k, preselected=lock_i, excluded=excl_i)
        for a in (pool[i] for i in sel):
            a.stage = "cohort"

        # Quality items go in so that a change of ordinal coding is applied to X
        # and to q together, and — when reviewer-noise calibration is active
        # (self.rubric.calibration) — so decision_stability can propagate
        # per-quality-item rater disagreement into a per-applicant log-q sd.
        # Still only the qualified set, and still only that set's own scores —
        # q is derived from these, so nothing new about the pool reaches the
        # optimiser (PROJECT.md §5.2, §5.3).
        quality_items = [dict(a.quality) for a in pool]
        stability = decision_stability(X, q, self.rubric, k=k, preselected=lock_i,
                                       excluded=excl_i, n_draws=n_draws,
                                       reference_cohort=sel, quality_items=quality_items)
        specs = specification_sensitivity(
            X, q, self.rubric, k=k, preselected=lock_i, excluded=excl_i,
            quality_items=quality_items, reference_cohort=sel)

        cf = counterfactuals(X, q, self.rubric, sel,
                             self._boundary_candidates(stability, sel))
        cohorts = build_standard_cohorts(
            X, q, self.rubric, k,
            stability_consensus=stability["stability_consensus_cohort"],
            human=[pos[h] for h in (human or []) if h in pos])
        cmp = compare_cohorts(X, q, self.rubric, cohorts,
                              inclusion_frequency=stability["inclusion_frequency"],
                              noise_model=stability["noise_model"])

        for x in (locked or []):
            self.store.record(AuditEvent(x, "lock", reviewer_id="reviewer"))
        for x in (excluded or []):
            self.store.record(AuditEvent(x, "exclude", reviewer_id="reviewer"))

        self.timings["stage_c_s"] = round(time.time() - t0, 2)
        atyp = meta.pop("atypicality")
        meta.pop("intensity", None)
        return {
            "ids": ids,
            "selected": [ids[i] for i in sel],
            "decision_stability": {
                **{kk: vv for kk, vv in stability.items()
                   if kk not in ("inclusion_frequency", "monte_carlo_se",
                                 "stability_consensus_cohort", "reference_cohort",
                                 "fixed_by_reviewer")},
                "inclusion_frequency": {ids[i]: v for i, v
                                        in stability["inclusion_frequency"].items()},
                "monte_carlo_se": {ids[i]: v for i, v
                                   in stability["monte_carlo_se"].items()},
                "groups": classify_stability(stability, ids),
            },
            "specification_sensitivity": {
                **{kk: vv for kk, vv in specs.items()
                   if kk not in ("cohorts", "selected_in", "selected_under",
                                 "specification_core", "specification_contested",
                                 "never_selected", "entries", "exits",
                                 "reference_cohort")},
                "cohorts": {name: [ids[i] for i in s]
                            for name, s in specs["cohorts"].items()},
                "selected_in": {ids[i]: c for i, c in specs["selected_in"].items()},
                "groups": classify_specifications(specs, ids),
            },
            "counterfactuals": [{**c, "candidate_id": ids[c["candidate"]],
                                 "would_displace_id": ids[c["would_displace"]],
                                 "closest_substitute_ids":
                                     [ids[s] for s in c["closest_substitutes"]]}
                                for c in cf],
            "comparison": {"cohorts": {n: [ids[i] for i in s] for n, s in cohorts.items()},
                           **cmp},
            "trace": [{**t, "id": ids[t["index"]]} for t in trace],
            "atypicality": {ids[i]: round(float(v), 2) for i, v in enumerate(atyp)},
            "meta": meta,
            "n_draws": stability["n_draws"],
            "mean_pairwise_jaccard": stability["mean_pairwise_jaccard"],
            "seats_contested": stability["seats_contested"],
            "locked": locked or [], "excluded": excluded or [],
        }

    @staticmethod
    def _boundary_candidates(stability: dict, selected: list[int],
                             limit: int = 20) -> list[int]:
        """Who the reviewer argues about: the applicants closest to getting in.

        Ordered by inclusion frequency, descending. The previous rule took
        `composition_sensitive + near_misses[:10]` and truncated at 20, but both
        of those lists were sorted by POOL INDEX, so the reviewer was shown the
        twenty lowest-indexed contested candidates — an arbitrary slice
        presented as the boundary. Ties break on index only to keep the output
        deterministic.
        """
        f = stability["inclusion_frequency"]
        chosen = set(selected)
        return sorted((i for i, v in f.items() if i not in chosen and v > 0),
                      key=lambda i: (-f[i], i))[:limit]

    # -- reporting --------------------------------------------------------
    def dashboard(self) -> dict:
        pool = self.review_pool()
        qual = qualified_set(pool, self.rubric)
        scored = [a for a in pool if a.score_source == "human"]
        ov = self.store.override_rate()
        packs = [a.signals.get("research_pack", {}) for a in self.apps]
        conflicts = sum(1 for p in packs if p.get("contradictions"))
        manual = sum(1 for p in packs
                     if (p.get("accessibility") or {}).get("needs_manual_verification"))
        research_counts: dict = {}
        for a in self.apps:
            for outcome, n in research_summary(a).get("outcomes", {}).items():
                research_counts[outcome] = research_counts.get(outcome, 0) + n
        return {
            "total_applications": len(self.apps),
            "automatically_processed": len(self.apps),
            **{k: self.funnel.get(k, 0) for k in
               ("advance", "human_triage", "hold", "reject")},
            "human_triage_queue": self.funnel.get("human_triage", 0),
            "advanced_to_qualification": len(pool),
            "fully_reviewed": len(scored),
            "qualified": qual["n_qualified"],
            "target_cohort": self.rubric.policy.get("batch_size", 25),
            "human_load_fraction": self.funnel.get("human_load_fraction"),
            "cost_shape": self.funnel.get("cost_shape"),
            "human_override_rate": ov["override_rate"],
            "evidence_conflict_rate": round(conflicts / max(len(self.apps), 1), 3),
            "manual_verification_required": manual,
            "high_uncertainty": sum(1 for r in self.triage.values() if r.uncertain),
            "research": research_counts,
            "timings": self.timings,
            "versions": self.store.versions.to_dict(),
        }

    def table(self) -> list[dict]:
        """One row per applicant — the primary interface at any N."""
        qual_ids = {a.id for a in qualified_set(self.review_pool(), self.rubric)["qualified"]}
        rows = []
        for a in self.apps:
            pack = a.signals.get("research_pack") or {}
            acc = pack.get("accessibility") or {}
            cred = pack.get("credibility") or {}
            tri = a.signals.get("triage") or {}
            missing = [k for k in self.rubric.quality_keys if a.quality.get(k) is None]
            rows.append({
                "id": a.id, "name": a.name or a.id, "city": a.city,
                "stage": a.stage, "triage_state": a.triage_state,
                "review_worthiness": tri.get("review_worthiness"),
                "review_status": ("scored" if a.score_source == "human" else
                                  "proposed" if a.signals.get("proposals") else "unreviewed"),
                "agency": a.quality.get("agency"),
                "quality": (round(self.rubric.quality_scalar(a.quality), 2)
                            if not missing else None),
                "evidence_accessibility": acc.get("band"),
                "claim_confidence": cred.get("score"),
                "n_claims": pack.get("n_claims", 0),
                "evidence_conflict": bool(pack.get("contradictions")),
                "needs_manual_verification": bool(acc.get("needs_manual_verification")),
                "uncertainty": tri.get("uncertain", False),
                "qualified": a.id in qual_ids,
                "unscored_items": missing,
                "flagged": a.flagged,
                "research_outcome": _worst_research_outcome(a),
            })
        return rows


QUEUES = {
    "needs_deeper_review": lambda r: r["flagged"],
    "ambiguous_triage": lambda r: r["triage_state"] == "human_triage",
    "evidence_conflict": lambda r: r["evidence_conflict"],
    "manual_verification": lambda r: r["needs_manual_verification"],
    "qualification_boundary": lambda r: (r["quality"] is not None
                                         and 1.1 <= r["quality"] <= 1.9),
    "unscored": lambda r: (r["triage_state"] in ("advance", "human_triage")
                           and bool(r["unscored_items"])),
    "qualified": lambda r: r["qualified"],
    "low_priority_hold": lambda r: r["triage_state"] == "hold",
}


def queues(rows: list[dict]) -> dict:
    """Reviewers work a queue, never the whole pool. At 15,000 applicants
    browsing is not a workflow, and multiple reviewers can hold different
    queues concurrently without colliding."""
    return {name: [r["id"] for r in rows if fn(r)] for name, fn in QUEUES.items()}


_RESEARCH_PRIORITY = ("conflict_found", "sources_blocked", "research_unavailable",
                      "partial_corroboration", "no_corroboration_found",
                      "corroboration_found")


def _worst_research_outcome(app) -> str:
    """Display-only, for the table row. Never used for gating, scoring, or a
    queue predicate — Phase 2A adds no queue for research (see TODO.md)."""
    outcomes = {c.research.outcome for c in (app.claims or [])
               if getattr(c, "research", None) is not None}
    for o in _RESEARCH_PRIORITY:
        if o in outcomes:
            return o
    return ""


def _summarise(app) -> str:
    """Neutral 3-sentence summary. Deterministic so the demo runs without a key;
    replace with a model call in pass 3 and only that subset pays for it."""
    pack_claims = getattr(app, "claims", []) or []
    quant = [c for c in pack_claims if c.quantity and not c.negated and not c.third_party]
    live = [a for a in app.artifacts if a.get("ok")]
    who = f"{app.name or app.id}" + (f", based in {app.city}" if app.city else "")
    what = (f"Submitted {len(app.artifacts)} link(s), {len(live)} of which resolve"
            if app.artifacts else "Submitted no links")
    claim = (f"Largest stated figure is {max(quant, key=lambda c: c.quantity).text}"
             if quant else "States no quantitative outcomes")
    return f"{who}. {what}. {claim}."


def scaling_projection(triage_cfg: dict, sizes=(150, 1500, 15000)) -> list[dict]:
    """What the cascade implies at larger N — computed from the SAME functions
    the pipeline runs, not from a parallel formula.

    An earlier version of this recomputed the budgets from `pass2_fraction` /
    `pass3_fraction` keys that no longer exist, silently fell back to fractional
    defaults, and reported dM/dN = 0.25 in the interface while the pipeline
    itself was running the sublinear budget. A projection that does not call the
    thing it projects is a decorative number.
    """
    from .triage import _cascade_budget, review_budget

    out, prev = [], None
    for n in sizes:
        m1 = _cascade_budget(n, triage_cfg, "pass2", 20.0, 0.42, 80)
        m2 = _cascade_budget(n, triage_cfg, "pass3", 8.0, 0.40, 40)
        m = review_budget(n, triage_cfg)
        row = {"N": n, "pass2_resolved": m1, "pass3_deep_read": min(m2, m1),
               "human_attention_M": m, "human_fraction": round(m / n, 4)}
        if prev:
            row["dM_dN"] = round((m - prev[1]) / (n - prev[0]), 4)
        out.append(row)
        prev = (n, m)
    return out
