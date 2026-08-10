# TODO.md — work in flight

Current work, in order. Statements are marked **[current]** where they describe
code that exists and runs today, **[in progress]** where they are being built
now, and **[planned]** where they are agreed but not started — the same
convention PROJECT.md uses.

Read PROJECT.md first. Nothing in this file may violate the invariants in
PROJECT.md §5; where an item touches one, the invariant is named.

Completed means merged to main and tests passing.

---

## Next

In order. Each item is a decision point, not a commitment — later items may be
dropped if the earlier ones do not earn them.

The Stage-C robustness redesign is done and sits under "Completed" below, on
`feat/stage-c-robustness`. It surfaced one follow-up, which is now first in
line.

### Calibrate the decision-stability noise model **[planned]**

Calibrate the decision-stability noise model from measured reviewer
disagreement / reliability data before pilot interpretation.

- `decision_stability.direction_score_sd` is currently **asserted** at 0.5
  rubric points per direction item. Nobody has checked it against what
  reviewers actually disagree by, and it is reported as `asserted`
  everywhere it is shown.
- `reliability.py` already computes per-item Krippendorff's α, ICC(2,1) and
  rater leniency spread from dual-review sheets. That is the calibration
  source; it needs dual-review data, not new machinery.
- Decide whether the sd should be per-item rather than one global constant —
  the reliability report is already per-item, and the items almost certainly
  do not agree equally well.
- Until this lands, inclusion frequency is conditional on a guess. Do not
  present it to a reviewer as though it were calibrated.

Why this matters more than it looks — measured on the synthetic stress pool
during the redesign, holding everything else fixed:

| `direction_score_sd` | stable admits (of 25, threshold 0.85) |
|---|---|
| 0.0 | 17 |
| 0.1 | 3 |
| 0.25 | 2 |
| 0.5 (asserted) | 0 |

The asserted value, not the old conflation, is what decides whether the
result looks settled or diffuse. Splitting the analyses was still correct and
necessary — it was a semantics defect regardless — but it did not by itself
concentrate the frequency, and nobody should expect the next change to
either. `test_stability_concentrates_as_the_asserted_noise_falls` pins this
decomposition so it cannot be quietly forgotten.

Do **not** respond to a diffuse result by lowering the 0.85 threshold. On the
stress pool the tie diagnostic reports 44 applicants sitting within one
declared noise sd of the last seat, with a quality gap of 0.016 to the next —
if that survives calibration, the honest finding is "the marginal seats are
ties", not "the threshold is too high".

### Stage-C quality/composition control **[planned]**

- Measure current qualified-pool skew automatically.
- Add operator-controlled composition strength.
- Expose a quality/composition frontier.
- Show quality, concentration, coverage, faultline, and cohort
  counterfactuals across operating points on that frontier.
- Onur chooses the trade-off; the tool presents the frontier, it does not
  pick a point on it.
- Do not introduce explicit archetype quotas — a frontier the reviewer moves
  along, not a fixed set of buckets.

Findings driving this item:

- Plain quality-weighted DPP handled skew well in the synthetic tests.
- Under realistic/extreme skew scenarios, it improved archetype coverage and
  reduced dominant-profile concentration while giving up only modest mean
  quality — a result specific to those synthetic scenarios, not yet shown on
  real cohorts.

### Learned productive-difference decision gate **[planned]**

- Plain quality-weighted DPP is the default / null model.
- Learned productive-difference geometry (`metric.py`) remains experimental
  and stays out of production selection (PROJECT.md §5.11) until this gate
  exists.
- Predictive R² / permutation significance / specification fit are necessary
  but not sufficient conditions for activation.
- Learned geometry may only activate if it improves held-out cohort-level
  decision utility versus identity/plain DPP.
- Add an explicit benchmark: `ΔU = U_heldout(S_A) - U_heldout(S_I)`.
- Do not call this "synergy optimization" — it is a validated fallback
  decision, not an optimisation target.

Findings driving this item:

- The learned productive-difference metric passed predictive/specification
  validation in its compatible synthetic world but did not outperform plain
  DPP on realized synthetic cohort utility — validation passing is not the
  same as the metric earning its way into selection.
- In a position-dependent complementarity world, the learned metric
  correctly failed validation and fell back to identity/plain diversity —
  the fallback behaved as intended.

### Permanent Stage-C stress-test harness **[planned]**

- Move the current skew/complementarity/robustness experiments into
  reproducible validation infrastructure.
- Preserve mild / realistic / extreme skew scenarios.
- Preserve metric-compatible and position-dependent complementarity worlds.
- Preserve plain DPP vs. learned-metric DPP vs. quality-only comparison.
- Preserve robustness reoptimisation diagnostics.
- Make it runnable independently of normal unit tests, so stress-test runs
  don't slow down the suite that gates every commit.

### Phase 2B — Local agentic reasoning **[planned]**

- Make `OllamaResearchModel` operational.
- Bounded agent loop.
- Local evidence classification.
- Iteration/time ceilings.
- Compare deterministic vs. local-model findings.

### Phase 2C — Real external search **[planned]**

- Add `SearXNGSearchProvider`.
- Test real claim-driven searches.
- Measure search quality / latency / failure modes.
- Decide later whether a paid provider is necessary.

### Later phases **[planned]**

Unchanged from PROJECT.md §6, listed there in more detail:

- Held-tail safety audit.
- Pilot metrics.
- Presentation polish.
- Pilot-ready release.

---

## Deferred

Agreed to exist eventually; deliberately not built yet, and not blocking.

- Anthropic/OpenAI hosted research classifier.
- Paid search API.
- Automatic research-finding → claim-status mutation.
- Manual "Research this claim" button.
- Source prestige weighting.
- Advanced retry/batching infrastructure.
- Production activation of the learned productive-difference metric without
  the new decision gate (see "Learned productive-difference decision gate"
  above).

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

## Completed

Merged to main, tests passing.

- Three-stage selection funnel (Stage A triage → Stage B human qualification
  → Stage C composition).
- CLI human-confirmation gate fix — `require_human_confirmation` now checks
  `score_source == "human"` instead of `bool(verified_artifacts)`
  (PROJECT.md §5, "Resolved discrepancy — invariant 5 on the CLI path").
- Review-confirmation semantics fix — `read_review_sheet` now confirms a row
  when marked `reviewed` or actually changed, not only on change
  (PROJECT.md §5, "Resolved discrepancy — confirmation was disagreement").
- Queue-first reviewer workspace.
- Normalized evidence layer.
- Stage-C robustness redesign (see below).
- LinkedIn/CV PDF ingestion.
- Explicit document mapping.
- Turkish/Unicode-safe document matching.

### Stage-C robustness redesign

One number that answered two questions became two analyses that each answer
one. The deterministic recommendation is unchanged — verified numerically, not
asserted.

**What was wrong.** `robust_selection()` averaged measurement uncertainty
(reviewer scores, quality) together with model-family ablations (ordinal
coding, intensity coordinate on/off, soft normalisation on/off, shrinkage
target) in a single perturbation set. The mixing weights were an implicit prior
over model families that nobody chose and that appeared in no rubric —
`Bernoulli(0.75)` for intensity-on, uniform over four codings — so the
resulting `P(i ∈ S)` estimated no defined quantity. It also computed one
bandwidth under the reference embedding and imposed it, in absolute units, on
every variant; since soft normalisation bounds the coordinates below 1 and the
raw whitened geometry does not (~4× larger natural bandwidth on the stress
pool), a quarter of all runs had their kernel driven to the identity
(mean off-diagonal 0.0017 vs 0.39) and silently degenerated into ranking by
quality.

**What replaced it.**

- `robust.decision_stability` — inputs perturbed, model family held fixed.
  Direction-score and log-quality noise, shrinkage intensity from its bootstrap
  distribution, and bandwidth scaled modestly *relative to each draw's own
  median heuristic*. Reports inclusion frequency with Monte-Carlo SE, stable
  admits, contested, rarely selected, never selected, seats contested, a
  symmetric mean pairwise Jaccard, the stability-consensus cohort, reviewer
  locks/exclusions as constraints, the declared noise model with provenance, a
  tie diagnostic and `stability_threshold_observed`.
- `sensitivity.specification_sensitivity` — 12 named deterministic
  specifications, inputs held fixed, each computing its own bandwidth. Reports
  a count out of 12, never a probability, plus per-specification entries,
  exits, overlap and ranked axis influence.

**Rules this establishes and must not break**

- The reference specification IS `select_batch`'s defaults, and must reproduce
  the deterministic recommendation exactly. A test asserts it.
- Decision stability must not vary the model family. Enforced by recording the
  kwargs at the `select_batch` call boundary, not by prose.
- Specification sensitivity must never expose probability semantics. Enforced
  by a word-boundary key scan over its whole payload.
- Bandwidth perturbation is always relative (`sigma_scale`), never absolute.
- A change of ordinal coding is applied to `X` and `q` together.
- The 0.85 threshold is pinned by a test. Diffuseness is not fixed by moving it.
- Retired names carry bad semantics and are **not** kept as aliases:
  `inclusion_probability`, `robust_admits`, `composition_sensitive`,
  `near_misses`, `consensus_cohort`, `stability`, `bandwidth_only_candidates`.

**Two bugs found and fixed along the way**

- `measurement.coding_sensitivity` pre-coded `X` and then let `select_batch`
  apply its default `linear` coding on top; the second pass clips to [0, 4], so
  `convex` (reaching 10) and `wide_zero` (5) were measured as milder codings
  than themselves. On the synthetic pool the fix moved min overlap 0.724 →
  0.786 and the stable core 17 → 20 of 25. **README.md's quoted "0.43 overlap
  with 13/25 stable" predates this and needs re-measuring on a real pool.**
- `pipeline.stage_c` picked counterfactual candidates from two index-sorted
  lists truncated at 20, so the reviewer argued about the twenty
  lowest-indexed contested candidates rather than the twenty closest to
  getting in. Now ordered by inclusion frequency.

**Verified**

- Full suite **154/154** passing (was 134; +20 tests).
- The deterministic recommendation is byte-identical to the pre-split
  implementation — selected cohort, pick order, per-step gains, `logdet`,
  `sigma`, `shrinkage_alpha`, `soft_norm_c`, atypicality — checked both at
  `select_batch` level across four configurations (including locks/exclusions
  and a non-reference geometry) and end to end through `stage_c` against a
  pristine checkout. The only diff in the whole payload is the intended
  `mean_inclusion_probability` → `mean_inclusion_frequency` rename.
- Stress fixture, 200 draws / 12 specifications: old mixed output gave 1 robust
  admit of 25 with 24 seats contested; new decision stability gives 0 stable
  admits at the same threshold (the asserted noise model, see the calibration
  item above); new specification sensitivity gives 10 of 25 seats held under
  all 12 specifications, 21 in ≥8, no degenerate specifications, and coding as
  the most influential axis at 0.43 min overlap.

### Phase 2A — bounded claim-driven external evidence research (read-only)

The first working version of the external research layer. Its only goal was
to prove that bounded, claim-driven external research produces useful,
correctly attributed evidence. It is read-only: it writes no score, no claim
status, and no triage feature.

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
  Queue integration is deferred (see "Deferred" above).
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
- **11/11** non-interference / neutrality checks passing, re-run in isolation:
  `research.enabled` false vs. true produces identical `review_worthiness`,
  `triage_state`, `accessibility`, `credibility`, `derive_signals` corpus,
  `_missing`, and queue membership; a search-provider failure produces zero
  findings/sources (`research_unavailable`), never an `inaccessible` finding;
  a blocked discovered source changes neither `accessibility` nor any queue;
  no discovered span can steal attribution from an applicant's own claim.
- Manual browser smoke test completed against the real `serve.py` app
  (network boundaries faked, nothing else): confirmed in the live reviewer
  workspace that (a) an independently-discovered source renders directly
  under the claim it corroborates, badged "independently discovered" and
  visually distinct from the claim's own "application_form / unverified"
  badge, with `independently_discovered` provenance verified; (b)
  `research_unavailable` renders as a neutral, uncoloured tag reading "search
  unavailable — not researched"; (c) `sources_blocked` renders as a neutral
  amber tag reading "sources found but not readable — verify manually"; (d)
  across all four outcomes (including `corroboration_found`) the claim's own
  `status` stayed `self_asserted`, `supporting_sources` stayed empty, and
  `qualification` was identical and unaffected; (e) `Queue` tab showed the
  same 8 queues as before Phase 2A — no new queue was added.
- No research finding changes claim status, scores, qualification, queues,
  Stage C inputs, or existing numerical outputs — the property the whole
  phase exists to establish.

Two test-authoring bugs found and fixed along the way (missing import; a
fixture whose two sentences sat close enough that claims.py's 110-character
context window made a valid claim look third-party) — both were in
`tests/test_all.py` only, confirmed by inspection not to touch any Phase 2A
production file.

---

## Elsewhere

Product priorities beyond the research layer — reviewer workspace UX,
review-queue prioritisation, held-tail safety auditing, real application
ingestion, retrospective Recall@M validation, reviewer-time measurement,
cohort decision UX, real-data validation, outreach-ready deployment — are
listed in PROJECT.md §6 and in README.md's "Still open". They are not
duplicated here; this file tracks what is actually in flight.
