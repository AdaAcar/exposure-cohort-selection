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

The Stage-C robustness redesign and its reviewer-noise calibration follow-up
are both done and sit under "Completed" below — implemented and verified on
`feat/stage-c-robustness`, not yet merged to main. The next decision point is
composition strength, not measurement noise.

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

### Reviewer workflow and UI redesign **[planned]**

The final product-facing phase before pilot release, placed after the
analytical/model work above and before "Later phases" below. Not
cosmetic-only — the current interface exposes too many internal states
(eight overlapping queues, raw diagnostics on equal footing with decisions)
and is confusing to operate day to day. Absorbs the earlier "presentation
polish" item; not tracked as a separate pass.

- Simplify primary navigation to five screens: Load, Triage, Review, Cohort,
  Audit. Move Advanced / raw diagnostics behind secondary disclosure, not
  primary navigation.
- Replace the overlapping top-level queues with one primary workflow state
  per applicant — Review now / Hold / Reviewed. Keep evidence conflict,
  ambiguous triage, manual verification, etc. as reasons/badges under that
  state rather than as competing queues.
- Rank every applicant by triage priority, including held applicants, and
  make explicit that the rank means "who should receive reviewer attention
  first" — never "who should be admitted" (the distinction PROJECT.md §3.3–
  3.4 draws between triage attention and admission).
- For held applicants: suppress urgent-looking Verify actions; show
  evidence as pending / review-if-promoted rather than as an open task.
- Review workspace: applicant, evidence and claims prominent; rubric and
  proposed assessment alongside; Save & next by priority; visible review
  progress.
- Cohort screen: prominently compare "Top 25 by individual quality" against
  the Exposure-recommended cohort, show exactly which applicants differ
  between them, and for each substitution explain why the lower-ranked
  applicant entered, why the higher-ranked one was left out, and how it
  moves quality, concentration and coverage. Preserve the full
  individual-quality ranking so a reviewer can see the system does not
  simply take the top 25.
- The quality/composition frontier surfaces here eventually, once "Stage-C
  quality/composition control" above exists — this phase covers the
  presentation, not the underlying mechanism; do not re-derive it here.
- Progressive disclosure throughout: decision → why → evidence → technical
  diagnostics. The primary interface must not require understanding the
  DPP, the kernel, inclusion-frequency semantics or internal queue names to
  operate it.

### Later phases **[planned]**

Unchanged from PROJECT.md §6, listed there in more detail:

- Held-tail safety audit.
- Pilot metrics.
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
- Stage-C reviewer-noise calibration (see below) — implemented and verified
  on `feat/stage-c-robustness`, not yet merged to main.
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
  admits at the same threshold (the asserted noise model, see "Stage-C
  reviewer-noise calibration" below); new specification sensitivity gives 10
  of 25 seats held under all 12 specifications, 21 in ≥8, no degenerate
  specifications, and coding as the most influential axis at 0.43 min
  overlap.

### Stage-C reviewer-noise calibration

Implemented and verified on `feat/stage-c-robustness` — **not yet merged to
main**. Replaces the asserted-only `decision_stability` noise model with an
optional empirically-calibrated one, estimated from independent dual-review
sheets, while keeping the asserted rubric.yaml constants as the explicit
fallback whenever calibration data are absent or insufficient.

**What it does**

- Direction-score noise (`direction_score_sd`) is estimated from the
  two-way random-effects residual mean square of independent dual ratings
  (`reliability.calibrate_noise_model`) — not from Krippendorff's α or
  ICC(2,1) directly. Both are reliability *ratios* that depend on the
  spread of whoever happened to be double-scored, not an absolute error
  scale; the same true rater error can produce different α on a wide vs. a
  narrow calibration sample, which α/ICC are reported alongside as a
  cross-check but never fed into the noise model itself.
- Quality-item disagreement is estimated the same way, per item, then
  propagated into a **per-applicant** log-q uncertainty through
  `Rubric.quality_scalar`'s own weights by the delta method
  (`robust._quality_log_sd_vector`) — not a second global constant.
- Calibration activates only when the supplied dual-review data clear every
  sufficiency gate: at least 2 distinct raters, at least 20 completely
  double-scored applicants, explicit independent/blind-rating attestation
  (default **off** in the UI — blindness cannot be inferred from the data),
  and a disagreement rate of at least 5%.
- Any gate failure falls back **explicitly** to the asserted rubric.yaml
  constants, with a named `fallback_reason` (`single_rater` /
  `blindness_not_attested` / `insufficient_double_scored` /
  `implausible_agreement` / `malformed_calibration_input`) — never a silent
  substitution of a weak estimate.
- The `implausible_agreement` gate exists specifically because this
  repository's own `out/audit.jsonl` has 793 (applicant, item) pairs
  re-submitted by the same reviewer, every one byte-identical — a naive
  estimator reading that as agreement would report zero noise and present a
  falsely "settled" cohort. Calibration never reads audit history; it only
  reads independently-supplied review sheets, and sheets with implausibly
  low disagreement are rejected as data, not treated as evidence of a
  perfect rubric.
- Provenance (`asserted` / `reviewer_disagreement`) and, when calibrated,
  the sample size behind it are reachable from every surface that shows an
  inclusion frequency — the Cohort tab's noise-model box, the Advanced
  table's caveat, and the Compare tab's `mean_inclusion_frequency` note.
  Sigma is never shown without its `n`.

**Do not overclaim.** Calibration is a measurement, not a lever toward more
stable admits — it may leave the result equally or *more* diffuse than the
asserted default. The asserted `direction_score_sd = 0.5` corresponds to
roughly α ≈ 0.86 on a plausible rater-error model, which is an unusually
well-behaved rubric; a real calibration is at least as likely to raise the
noise as to lower it.

**Corrects a stale claim this ticket used to make.** The `direction_score_sd`
sweep previously quoted here (0.0 → 17, 0.1 → 3, 0.25 → 2, 0.5 → 0 stable
admits) implicitly zeroed `quality_log_sd` at the same time. At the rubric's
actual asserted `quality_log_sd = 0.0625`, `direction_score_sd = 0` alone
gives **8** stable admits, not 17 — `quality_log_sd` was the more influential
constant on this fixture, not `direction_score_sd` as originally assumed.
Both are now calibrated together, not only the one this ticket originally
named.

**Verified**

- Full suite **176/176** passing (was 156; +20 tests).
- Deterministic Stage-C recommendation is bit-identical with and without
  calibration active — selected cohort, pick order, `meta`, `atypicality`
  checked directly, and the RNG draw sequence itself confirmed identical
  when calibration is absent, not merely equal outputs by chance.
- `specification_sensitivity`'s entire payload is bit-identical whether or
  not calibration is active — calibration has no code path into it.
- Qualification, applicant scores, and the audit log's score/confirm/
  override trail are unchanged by calibrating; calibrating appends exactly
  one `calibrate` audit event and nothing else.
- Stress fixture (n=200, k=25), calibrated end to end through the real
  pipeline at several plausible nominal σ:

  | nominal σ | σ̂ (measured) | stable admits | mean pairwise Jaccard |
  |---|---|---|---|
  | 0.35 | 0.330 | 1 | 0.255 |
  | 0.50 | 0.493 | 0 | 0.240 |
  | 0.65 | 0.619 | 0 | 0.232 |
  | 0.85 | 0.753 | 0 | 0.230 |

  Consistent with "do not overclaim" above: calibration did not concentrate
  the result on this fixture.
- Manual browser smoke test against the real `serve.py` app: loaded and
  qualified 20 applicants, composed under the asserted default, calibrated
  from two independently-generated dual-review sheets, recomposed, and
  confirmed the Cohort / Advanced / Compare surfaces all switched to
  reporting "measured from reviewer disagreement" with `n` and raters
  shown, while the attestation checkbox stayed unchecked by default
  throughout.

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

Product priorities beyond the research layer and beyond "Reviewer workflow
and UI redesign" above — review-queue prioritisation, held-tail safety
auditing, real application ingestion, retrospective Recall@M validation,
reviewer-time measurement, real-data validation, outreach-ready deployment —
are listed in PROJECT.md §6 and in README.md's "Still open". They are not
duplicated here; this file tracks what is actually in flight.
