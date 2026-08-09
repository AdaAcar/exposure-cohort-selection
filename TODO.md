# TODO.md — work in flight

Current work, in order. Statements are marked **[current]** where they describe
code that exists and runs today, **[in progress]** where they are being built
now, and **[planned]** where they are agreed but not started — the same
convention PROJECT.md uses.

Read PROJECT.md first. Nothing in this file may violate the invariants in
PROJECT.md §5; where an item touches one, the invariant is named.

---

## Recently completed

### Phase 2A — bounded claim-driven external evidence research (read-only)

**[current]**

The first working version of the external research layer. Its only goal was to
prove that bounded, claim-driven external research produces useful, correctly
attributed evidence. It is read-only: it writes no score, no claim status, and
no triage feature.

**Scope — all delivered and verified**

1. Pick up to 3 consequential claims per applicant, deterministically. ✓
2. Generate up to 3 safe, claim-derived search queries per claim. ✓
3. Search through a provider interface (`SearchProvider`). ✓
4. Fetch discovered pages through the existing `enrich.fetch_url`. ✓
5. Store them as `independently_discovered` `EvidenceSpan` objects. ✓
6. Classify them with `DeterministicResearchModel`. ✓
7. Attach `ClaimResearch` to the claim. ✓
8. Show the evidence under that claim in the reviewer workspace. ✓
9. Never affect triage, credibility, qualification, or Stage C. ✓

**New files**

- `src/exposure_select/search.py` — `SearchHit`, `SearchResponse`,
  `SearchProvider`, `NullSearchProvider` (default), `MockSearchProvider`,
  `normalise_query`, `make_provider`.
- `src/exposure_select/research_model.py` — `ClassificationRequest`,
  `ClassificationResult`, `ResearchModel`, `DeterministicResearchModel`
  (default), `OllamaResearchModel` (written, unused by the suite), `make_model`.
- `src/exposure_select/research.py` — `RELATIONSHIPS`,
  `RELATIONSHIP_TO_STATUS`, `DiscoveredSource`, `ClaimFinding`,
  `ClaimResearch`, `select_consequential_claims`, `entity_terms`,
  `generate_queries`, `query_allowed`, `research_claim`, `research_applicant`,
  `research_summary`.

**Modified files**

- `evidence.py` — `DISCOVERY` tuple, `discovered_url` source type,
  `EvidenceSpan.discovery`, `discovered_span()`; `attribute()` skips
  independently-discovered spans so a discovered page can never steal
  attribution from an applicant's own claim.
- `claims.py` — `Claim.research`; `research_pack["research"]` summary.
  No change to `accessibility`, `credibility`, `STATUS_WEIGHT`, or
  `detect_contradictions`.
- `pipeline.py` — `_research(subset)` as the last statement of `_deep`;
  `table()` gains a display-only `research_outcome`; `dashboard()` gains
  research counts. No new queue.
- `rubric.yaml` — a `research:` block, disabled by default.
- `serve.py` — `api_config` exposes `research_enabled`. No new route.
- `web/index.html` — one read-only research row under each researched claim.

**Rules this phase establishes and must not break**

- Absence of corroboration is neutral. `no_corroboration_found` is not
  `unsupported` and enters no score.
- Research never mutates `Claim.status` or `Claim.supporting_sources`.
- `contradicts` cannot be emitted by the deterministic model at all.
  Contradiction is the only negative signal in the system (PROJECT.md §5.1);
  a substring matcher cannot know it is reading about the same entity at the
  same time point.
- **Search-provider failure is a research-level state**
  (`provider_ok=False`, `outcome="research_unavailable"`), never a finding.
  `inaccessible` is reserved for one specific discovered source that was found
  but could not be fetched or read.
- **Blocked discovered sources are inert.** They do not modify evidence
  accessibility, `_missing`, or any queue. They are visible only as
  `outcome="sources_blocked"` under that claim's `ClaimResearch`.
  Queue integration is deferred to Phase 2B.
- Discovered evidence never enters `Applicant.text` or `Applicant.artifacts` —
  otherwise a third party's numbers become the applicant's claims
  (`derive_signals` corpus) and a found news article raises their evidence
  accessibility band (PROJECT.md §5.8).
- Research is never a triage feature (PROJECT.md §5.4).
- No provider SDK is imported anywhere in the research path.
- `confidence` orders the reviewer's attention. It is never arithmetic.

**Bounds** — ≤3 claims, ≤3 queries per claim, ≤9 searches and ≤6 fetches per
applicant, ≤25 applicants per round, all plain constants from `rubric.yaml`.

**Verified (2026-08-09)**

- Full suite: **134/134 passing**, standalone (`python tests/test_all.py`) and
  dependency-free of any new package — the environment has no `pytest`
  installed, so this is the runner that matters here.
- The 11 non-interference / neutrality tests re-run in isolation, all green:
  `research.enabled` false vs. true produces identical `review_worthiness`,
  `triage_state`, `accessibility`, `credibility`, `derive_signals` corpus,
  `_missing`, and queue membership; a search-provider failure produces zero
  findings/sources (`research_unavailable`), never an `inaccessible` finding;
  a blocked discovered source changes neither `accessibility` nor any queue;
  no discovered span can steal attribution from an applicant's own claim.
- Manual browser smoke test against the real `serve.py` app (network
  boundaries faked, nothing else): confirmed in the live reviewer workspace
  that (a) an independently-discovered source renders directly under the
  claim it corroborates, badged "independently discovered" and visually
  distinct from the claim's own "application_form / unverified" badge; (b)
  `research_unavailable` renders as a neutral, uncoloured tag reading "search
  unavailable — not researched"; (c) `sources_blocked` renders as a neutral
  amber tag reading "sources found but not readable — verify manually"; (d)
  across all four outcomes (including `corroboration_found`) the claim's own
  `status` stayed `self_asserted`, `supporting_sources` stayed empty, and
  `qualification` was identical and unaffected; (e) `Queue` tab showed the
  same 8 queues as before Phase 2A — no new queue was added.

Two test-authoring bugs found and fixed along the way (missing import; a
fixture whose two sentences sat close enough that claims.py's 110-character
context window made a valid claim look third-party) — both were in
`tests/test_all.py` only, confirmed by inspection not to touch any Phase 2A
production file.

---

## Next

In order. Each phase is a decision point, not a commitment — later phases may
be dropped if the earlier ones do not earn them.

### Phase 2B — reviewer action loop **[planned]**

Makes research actionable. The first phase in which a finding can change
anything, and it changes it only because a human said so.

- `POST /api/research_finding`; `pipeline.apply_finding(app, claim_id,
  source_url, decision, reviewer_id)`.
- Accept writes `Claim.status` and appends to `Claim.supporting_sources`;
  reject records the rejection and writes nothing.
- Two new audit actions, `accept_finding` / `reject_finding`, kept distinct
  from `propose` / `confirm` / `override` (PROJECT.md §5.10).
- New queue `evidence_conflict_external`, placed second after
  `needs_deeper_review`.
- Blocked discovered sources route to manual verification here — deferred out
  of 2A because a routing signal with no action attached is noise.
- Accept/Reject controls in the reviewer panel.

### Phase 2C — local model classification **[planned]**

- `OllamaResearchModel` goes live behind `research.model: "ollama"`.
- Frozen system prompt and JSON result schema in `research_model.py`.
- A model may emit `contradicts`, because 2B put a human between the finding
  and the status.
- Quote verification already gates every model; no new trust surface.
- Ollama stays optional. The suite never requires it.

### Phase 3 — real search provider **[planned]**

- `StaticIndexProvider` over an operator-supplied allowlist of registries.
- `HttpSearchProvider` against one real backend; adapter contract only, chosen
  when there is a reason to choose.
- `CachedProvider`, throttle, bounded retry, per-run deadline.
- Domain denylist for people-search and data-broker aggregators.

### Phase 4 — cost and scale controls **[planned]**

- Sublinear pass-3b budget via `triage._cascade_budget`, so research cost has
  the same shape as the rest of the cascade and `scaling_projection` reports it
  from the same function it projects.
- Classification cache keyed by `(claim fingerprint, source content hash)`, so
  a re-run costs nothing unless the claim or the page actually changed.
- Per-round cost reporting in `dashboard()`.

### Phase 5 — hosted-model classifier **[planned]**

- A hosted model behind the same `ResearchModel` interface. Provider-independent
  by construction: no hosted SDK may appear outside its own adapter module.
- Batch processing for non-interactive Stage A runs.
- Requires a demonstrated quality gap over 2C on real applications. Not
  otherwise worth the dependency or the data-egress question (PROJECT.md §5.13).

### Phase 6 — source characterisation and UX depth **[planned]**

- `source_kind` from the existing `tier0.classify_modality` vocabulary.
- Independent / affiliated / self-published, computed from domain comparison.
  **Displayed, not weighted** — see "Out of scope" below.
- Reviewer-initiated "research this claim" for a claim outside the budget.
- External-request log carrying no personal data.

---

## Deferred

Agreed to exist eventually; deliberately not built yet, and not blocking.

- Search-response caching and retry infrastructure (Phase 3).
- Sublinear research budget and cost accounting (Phase 4).
- Hosted-model classifier and batch processing (Phase 5).
- Manual per-claim research trigger (Phase 6) — human-initiated, so it
  threatens no invariant, but it makes per-round cost unbounded from the UI.
- Source characterisation beyond what a reviewer reads (Phase 6).
- External-request telemetry beyond the local audit log (Phase 6).

---

## Out of scope

Not deferred — decided against. Each would violate a PROJECT.md invariant or
the reasoning behind one. Reopening any of these needs an argument, not a
ticket.

- **Research findings as triage features.** Who gets reviewed must not depend
  on what a search engine returned (§5.4).
- **Autonomous status change.** No model writes `Claim.status`. `contradicted`
  is the only negative signal and caps credibility at 1.5; a probabilistic
  negative judgement on an applicant is exactly what §5.1 forbids.
- **Absence of corroboration as negative evidence.** The NDA argument in
  `claims.py`'s docstring, one level out: an applicant whose corroboration sits
  behind a paywall must not score below one whose sits on a free blog.
- **Source prestige as a weight.** Characterising a source is useful;
  multiplying by its prestige silently favours applicants whose field gets
  press coverage — the same defect `enrich.py`'s docstring exists to prevent
  ("evidence existence per modality, never evidence quality in one modality").
- **Research reaching Stage C.** Stage C sees only the qualified set and only
  `X` and `q` (§5.2).
- **Person-directed search.** Queries are derived from claims. A query that is
  not derivable from a claim is surveillance, not verification.
- **The LLM browsing.** Models receive already-fetched, already-truncated text.
  They never hold a URL or a fetch tool.

---

## Elsewhere

Product priorities beyond the research layer — reviewer workspace UX,
review-queue prioritisation, held-tail safety auditing, real application
ingestion, retrospective Recall@M validation, reviewer-time measurement,
cohort decision UX, real-data validation, outreach-ready deployment — are
listed in PROJECT.md §6 and in README.md's "Still open". They are not
duplicated here; this file tracks what is actually in flight.
