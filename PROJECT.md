# PROJECT.md — Exposure Batch Review Copilot

Canonical high-level specification. Read this before modifying the project.
It states product intent and the invariants that must survive any change. It is
not an implementation guide — see "Relationship to other documentation" at the end.

Statements below are marked **[current]** where they describe code that exists and
runs today, and **[planned]** where they describe intent that is not yet built.

---

## 1. Product

**What it is.** A local, human-in-the-loop review copilot for a selective builder
community that admits a fixed-size batch (default 25 seats) from a pool of
applications. It automates the evidence work around each application, structures
reviewer judgement against a fixed rubric, surfaces uncertainty, and supports
cohort-level rather than rank-level decisions. It is **not** an admissions
algorithm.

**Who it is for.** The small review committee running an Exposure admissions
round — a handful of reviewers, not an ops department. It runs entirely on one
machine (`python serve.py`, stdlib-only HTTP server on 127.0.0.1); no account,
no upload, no telemetry.

**The problem it solves.** Two problems in one pipeline:

1. *Throughput.* Reading every claimed link, checking whether quantitative claims
   are negated or belong to somebody else, and assembling a per-applicant dossier
   is hours of clerical work. The constraint that matters is `dM/dN << 1`: the
   number of applicants a human reviews must grow sublinearly in the number who
   apply.
2. *Composition.* The best 25 individuals are not the best batch of 25. Selecting
   a *set* that covers ground requires a different objective from ranking, plus an
   honest account of how much of the answer is modelling noise.

**Intended workflow.** Load a CSV → machine triages and builds evidence dossiers →
reviewer confirms or corrects proposed scores per applicant → the qualified set is
established → the optimiser composes cohorts *inside* that set under perturbed
assumptions → reviewer locks/excludes and decides. Every consequential judgement
is made by a person; the machine's job is to make that judgement cheap and
well-evidenced.

---

## 2. Core pipeline

```
   N  ──[A: cheap, high recall]──►  M  ──[B: human]──►  K  ──[C: composition]──►  25
  all          triage             review           qualified                   seats
```

**Stage A — ingestion, evidence enrichment, triage.** [current]
Loose-matched CSV ingestion (`ingest.py`); a three-pass cascade (`triage.py`)
whose cost is `c1·N + c2·M1 + c3·M2` with `M1`, `M2` sublinear in `N`:

- Pass 1, everyone: parsing, lexical features, deterministic claim extraction with
  negation / third-party / duplicate flags (`claims.py`). No network, no model.
- Pass 2, plausible head: link resolution and GitHub lookup (`enrich.py`), link
  modality classification (`tier0.py`).
- Pass 3, the uncertain band: the deep read. Currently a deterministic summariser
  plus dossier assembly; this is the seam where an expensive model call belongs
  [planned], and only this shrinking subset would pay for it.

Triage emits `review_worthiness` and one of `advance` / `human_triage` / `hold` /
`reject`. `reject` is reachable **only** from hard checkable rules (duplicate,
spam pattern, empty submission) — never from a score. A sublinear review budget
(`M = max(min, coef·N^exp)`) bounds human effort; everyone outside it is *held with
a stated reason*, not dropped. `band_health` warns when a threshold has stopped
firing. Tier 0 assigns no direction scores at all, by design.

**Stage B — human review and independent qualification.** [current]
`qualify.py` proposes a score per quality item with evidence, counter-evidence,
matched anchor and an uncertainty value; `agency` and `reciprocity` are
deliberately left unproposed because a keyword count would be confidently wrong
exactly where it matters. The reviewer confirms or corrects. The output is the
**qualified set**: applicants who clear the rubric gates (`min_claim_credibility`,
`min_agency`, `min_quality`, `require_human_confirmation`) on their own merits.
Nothing about the rest of the pool enters this decision. Dual-review sampling is
stratified, and per-item model-vs-human disagreement is reported.

**Stage C — cohort composition, and two separate analyses of it.** [current]
`select.py` / `geometry.py` build the DPP objective and produce the
recommendation. Two analyses then report on that recommendation without
changing it:

- `robust.py` — **decision stability.** Reruns selection under noisy inputs with
  the model family held fixed, and reports an inclusion *frequency* per
  applicant, its Monte-Carlo standard error, stable admits, contested
  candidates, a tie diagnostic and counterfactual swaps.
- `sensitivity.py` — **specification sensitivity.** Reruns selection under a
  fixed registry of named, defensible alternative models with the inputs held
  fixed, and reports a *count* — "selected under 8 of 12 specifications" — plus
  which specifications caused each entry and exit.

These answer different questions and are never combined into one number. The
first is a frequency conditional on a declared noise model; the second is not a
probability at all, because there is no defensible prior over model families to
average with. `compare.py` puts quality-only / composition / stability-consensus
/ hand-picked cohorts side by side with a selection ratio.

**Data flow.** Stage A writes onto the `Applicant` objects (`signals`,
`artifacts`, `claims`, `triage_state`) and `research_pack`. Stage B writes
`directions` and `quality` and flips `score_source` to `human`. Stage C reads
**only** the qualified subset, as `X` (n × 8 direction scores) and `q` (quality
scalar) — plus, for specification sensitivity alone, the five raw quality items
`q` is computed from. Those items carry no new information about the pool; they
are needed because a change of ordinal coding has to be applied to `X` and to
`q` together, and recoding only `X` understates how much the coding matters.
Every score change is appended to a JSONL audit log with rubric, model and
geometry versions (`store.py`). In the CLI, stage boundaries are files on disk
(`review.csv`, `selection.json`, `report.html`), so a run can be stopped, edited
by hand and resumed.

**Two entry points exist today.** [current]
`serve.py` + `pipeline.py` (the web reviewer workspace) implement Stage A/B/C as
described above. `run.py` / `exposure-select run` (`cli.py`) implements an older,
simpler Tier 0 → Tier 1 (LLM) → Tier 2 (review sheet) → Tier 3 (select) path that
does **not** use `triage.py`, `qualify.py` or `robust.py`. Its qualification check
is `rubric.passes_gates`, which duplicates the gate logic in
`qualify.qualified_set`; see §5 for the invariant divergence this once created.

---

## 3. Core design principles

1. **AI reduces clerical, research and repetitive review work** — resolving links,
   extracting claims, assembling dossiers, pre-filling scores with citations.
2. **Humans retain consequential admissions judgement.** Confirmation, not
   blank-form scoring; the machine's proposal is a starting point.
3. **Triage allocates reviewer attention; it does not determine admission.**
   Rarity, novelty and atypicality are Stage C concepts and must never be used in
   Stage A — filtering people out for being unusual is the inverse of the goal.
4. **Learned triage scores cannot autonomously reject anyone.** `review_worthiness`
   is not a calibrated probability and is never a rejection reason.
5. **Qualification precedes composition optimisation.** Stage C runs strictly
   inside the qualified set.
6. **Diversity cannot make an unqualified applicant admissible.** Coverage earns a
   *seat among the qualified*; it never earns qualification.
7. **Evidence provenance stays traceable.** Every claim carries its context,
   status and source; every score carries a citation; every change is appended to
   an audit log with version stamps.
8. **Uncertainty is surfaced, not hidden — and kinds of uncertainty are kept
   apart.** Inclusion frequencies instead of a rank; input noise reported
   separately from modelling choice, because one is a reason to look harder at
   an applicant and the other is a reason to look harder at the model;
   accessibility separated from credibility; sensitivity, reliability and
   ablation commands that can return an unflattering answer. Where a number is
   conditional on an assumption, the assumption is reported next to it.

---

## 4. Mathematical architecture

High level only; `geometry.py`, `select.py`, `robust.py` and `metric.py` carry the
derivations and the reasons each step exists.

- **Rubric representation.** Two instruments over genuinely different latent
  variables. Eight *direction* items (engineering, applied AI, distribution,
  commercial, product/design, domain, capital, organising) share one 0–4 scale
  measuring how capability is *allocated*, never how much was achieved. Five
  *quality* items (claim credibility, agency, outcome magnitude, shipping
  velocity, reciprocity) are where achievement lives. Evidence *accessibility* is
  deliberately not a quality item — it is a fact about an employer's
  confidentiality posture, and gating on it would systematically penalise anyone
  under an NDA.
- **Quality construction.** Weighted **geometric** mean, so weakness in one item
  cannot be bought off by strength elsewhere.
- **Direction vs intensity.** Direction scores are read as a *composition* — only
  proportions matter — so overall level cannot be counted twice as both direction
  and quality. Closure discards total magnitude, which is real and is not in `q`,
  so log-total is carried as an explicit extra coordinate.
- **Compositional / ILR representation.** Zeros are replaced *multiplicatively* on
  the already-closed composition (which keeps scale invariance exact; an additive
  pseudocount breaks it), then mapped to Euclidean space by the isometric
  log-ratio transform.
- **Covariance shrinkage / whitening.** Coordinates are centred on the pool and
  whitened under a Schäfer–Strimmer shrinkage estimate that shrinks correlations
  (the halo signal) toward zero while leaving variances alone, with an eigenvalue
  floor so no direction is amplified without bound.
- **Soft normalisation.** `z / sqrt(c + ||z||²)` — monotone in norm and bounded —
  so genuine outliers stay distinguishable from merely unusual profiles and
  near-mean applicants stay near the origin. Can be disabled for ablation.
- **Similarity kernel.** RBF over the embedded coordinates, bandwidth by median
  heuristic plus a small ridge. Chosen over a linear Gram because the latter is
  rank-limited and would make the objective degenerate at batch sizes above the
  coordinate count.
- **Quality-weighted DPP cohort construction.** `L = diag(q) K diag(q)`, maximised
  greedily by incremental Cholesky, with optional partition-matroid quotas, locks
  and exclusions. The greedy gain decomposes additively into a quality term and a
  residual/novelty term, so every pick carries an explicit reason.
- **Decision stability.** Selection is rerun many times with the *inputs*
  perturbed and the model held fixed: direction scores jittered, `q` jittered on
  the log scale, the shrinkage intensity drawn from its bootstrap distribution,
  and the kernel bandwidth scaled modestly *relative to each draw's own median
  heuristic*. Output is an inclusion frequency with its Monte-Carlo standard
  error, plus stable admits, seats contested, a symmetric mean pairwise overlap
  and a stability-consensus cohort. The declared noise model is reported
  alongside, because the frequency is conditional on it and it is currently
  asserted rather than measured.
- **Specification sensitivity.** Selection is rerun once under each of twelve
  named alternative models — ordinal coding, intensity coordinate, soft
  normalisation, wider and narrower kernels, shrinkage alternatives — with the
  inputs held fixed. Output is a count out of twelve, never a probability, plus
  the entries and exits each specification causes. Every specification computes
  its own median-heuristic bandwidth: that quantity is a property of the
  coordinates, and imposing one embedding's bandwidth on another drives the
  kernel to the identity and silently degenerates the DPP into ranking by `q`.
- Locks and exclusions are honoured in every draw and every specification —
  reviewer decisions are not something to be uncertain about, and are reported
  as constraints rather than as findings.
- **Counterfactual cohort analysis.** For each boundary candidate: who they would
  displace, the change in batch volume, coverage gained and lost, closest
  substitutes, and change in faultline strength (the share of variance on the
  strongest two-way split — aligned variety that would cleave the batch into two
  non-interacting cliques).
- **Interaction learning that exists but must not influence selection.**
  `interactions.py` records member pairings and raw outcomes (with `assigned_by`
  distinguishing curated from randomised), and asserts `USED_IN_SELECTION = False`.
  `metric.py` can fit a PSD *productive-difference metric* with confound controls,
  a permutation-gated held-out `R²` (returning the identity when the signal fails
  validation), a nested specification test against a general bilinear pair model,
  and a stratified randomisation plan. **No production code path passes a learned
  metric into selection** — `select_batch` accepts `A_sqrt`, but nothing in
  `pipeline.py`, `serve.py` or `cli.py` supplies it. Historical pairings are
  confounded by whoever made the introductions; until a cycle of randomised
  introductions exists, any fitted metric recovers organisers' priors.

---

## 5. Architectural invariants

Future modifications must not violate these.

1. **No probabilistic rejection.** Automatic `reject` comes only from hard,
   checkable facts. Everything else is *held with a stated reason*.
2. **Stage C sees only the qualified set.** There must be no code path by which an
   unqualified applicant reaches the optimiser.
3. **Composition never affects qualification.** Gates are computed from an
   applicant's own scores; no pool-relative term may enter them.
4. **No novelty, rarity or atypicality in Stage A.** Those quantities belong to
   Stage C only.
5. **Human confirmation before composition.** `require_human_confirmation` must be
   enforced by the qualification check.
6. **Direction items never encode achievement.** Scale, revenue, funding and
   prestige raise `q`, never a direction score. The compositional/ILR treatment is
   what enforces this structurally; do not replace it with something that reads
   raw magnitudes.
7. **Scale invariance of the direction embedding stays exact.** Zero replacement
   is part of the geometry, not a numerical detail.
8. **Accessibility is a routing signal, never a score.** Low accessibility routes
   to manual verification; it must never lower quality.
9. **Tier 0 assigns no direction scores.** Bag-of-words cannot read negation or
   attribution.
10. **The audit log is append-only and version-stamped.** Nothing is overwritten;
    proposal, confirmation and override are three distinct recorded events.
11. **Interaction outcomes do not touch selection.** `USED_IN_SELECTION` stays
    `False`, and a learned metric stays out of production selection until
    randomised pairing data exists. Outcomes are stored raw, never collapsed into
    a single score at write time.
12. **Stage C refuses rather than guesses.** If nobody has been scored, the
    pipeline stops.
13. **Local by default.** The server binds to 127.0.0.1; applicant data does not
    leave the machine.

**Resolved discrepancy — invariant 5 on the CLI path.** The CLI used to pass
`bool(a.verified_artifacts)` as `passes_gates`'s `human_confirmed` argument, so an
applicant with live links counted as human-confirmed and a run with
`ANTHROPIC_API_KEY` set and no review sheet could compose a batch from model-only
scores. It now passes `a.score_source == "human"`, the same test the web path
(`qualify.qualified_set`) applies, and refuses with exit 2 — naming the blocking
gate and the sheet to fill — when that leaves nobody qualified. The decision
behind it: a working link is evidence about an artifact, never evidence that a
person read the application, and `require_human_confirmation` is the one gate
whose whole purpose is to wait for the human. Two tests in `tests/test_all.py`
pin both halves (refusal without a sheet, composition once a reviewer has moved a
score). Nothing on the web path changed.

**Resolved discrepancy — confirmation was disagreement, not review, on the CLI
path.** `rubric_score.read_review_sheet` set `score_source = "human"` only when
at least one score in the sheet differed from what was already on the
applicant, so a reviewer who checked every proposed value and agreed with all
of them was indistinguishable from a sheet nobody had opened, and stayed
unconfirmed. The web path never had this bug: `pipeline.apply_scores` sets
`score_source = "human"` on every applicant a reviewer submits, whether or not
any value moved, because submission is itself the review event. The CLI's CSV
format had no equivalent signal — an untouched, machine-prefilled cell and a
deliberately reconfirmed one are byte-identical — so `write_review_sheet` now
emits a `reviewed` column, and `read_review_sheet` treats a row as confirmed
when either that column is marked or a score actually changed; regenerating or
re-opening a sheet does neither. `read_review_sheet` also takes an optional
`store`, and the `run` command now supplies one, so every scored cell in a
confirmed row is appended to `audit.jsonl` as `score` / `confirm` / `override`
via the same `Store.record_score_change` the web path uses (invariant 10) —
the CLI path previously wrote no audit log at all. Three tests in
`tests/test_all.py` pin this: an unchanged-but-marked-reviewed sheet confirms
and logs only confirmations, an untouched or never-scored sheet stays
unconfirmed and logs nothing, and an actual override still confirms and is
logged as `override` alongside `confirm` events for the cells around it.

---

## 6. Current product priorities

In order:

1. Reviewer workspace UX
2. Review-queue prioritisation
3. Held-tail safety auditing (are we losing strong applicants in the held band?)
4. Real application ingestion
5. Retrospective Recall@M validation
6. Reviewer-time measurement
7. Cohort decision UX
8. Real-data validation
9. Outreach-ready deployment

Items 3–6 and 8 currently have supporting machinery but no real-data results:
`recall_check` exists and accepts a labelled `known_good` set [current], but no
retrospective validation has been run [planned]; reviewer-time measurement is not
instrumented [planned].

---

## 7. Non-goals

- **Fully autonomous admissions.** Removing the human is not a future milestone;
  it is out of scope. It also keeps the system outside fully-automated-decision
  rules (GDPR Art. 22).
- **Adding mathematical sophistication without demonstrated need.** Every step in
  the geometry exists to fix a named defect. A new component needs a defect and a
  measurement, not elegance.
- **Optimising generic classification accuracy.** The metric that matters is
  review recall at a bounded review budget, not precision or AUC on a
  reconstructed label.
- **Learning productive-difference metrics from insufficient or confounded data.**
  Observational pairings recover organisers' priors. The fix is randomised
  introductions, not a better estimator.
- **Hiding model uncertainty behind deterministic rankings.** A single ordered
  list of 25 implies precision the inputs do not support.

---

## 8. Success criteria

The empirical quantities that will eventually decide whether this works. None have
been measured on real data yet.

- **Recall@M** — of applicants who should have been reviewed, the share inside the
  review budget `M`. The primary Stage A metric; target ≳0.95, and a shortfall is
  fixed by lowering `t_low`, not by arguing about precision.
- **Strong-candidate miss rate** — how often a genuinely strong applicant lands in
  the held tail. A miss is invisible and permanent; this is the safety number.
- **Manual review fraction** — `M / N`, and its slope `dM/dN`. The scalability
  claim is that the slope keeps falling as `N` grows.
- **Minutes per reviewed applicant** — target on the order of 2–3 minutes against
  a ~15-minute manual baseline. Currently an estimate, not a measurement.
- **Total reviewer hours saved** per round, the product of the two above.
- **Robustness of final cohort composition** — two numbers, not one:
  inclusion-frequency stability under the declared input-noise model, and the
  count of named specifications each seat survives. Plus cohort overlap under
  anchor recoding (`sensitivity`), inter-rater agreement (`reliability`), and
  whether the composition cohort beats quality-only on coverage and redundancy
  at the round's selection ratio (`compare`). Note that inclusion frequency is
  only as meaningful as `decision_stability.direction_score_sd`, which is
  asserted until it is calibrated against measured reviewer disagreement — on
  the synthetic stress pool it is what decides whether 17 of 25 seats clear the
  0.85 threshold or none of them do.

Supporting checks that gate trust in the above: Krippendorff's α per item (below
~0.667 the item is not measuring anything), halo PC1 variance share (above ~0.60
the rubric is measuring reviewer impression), and modality balance (the evidence
gate must not favour applicants whose work happens to live on a code host).

---

## 9. Relationship to other repository documentation

- **PROJECT.md** (this file) — product intent, principles and invariants. The
  document to read before changing anything.
- **ARCHITECTURE.md** — implementation architecture: module responsibilities, data
  structures, call graph. *Does not exist yet.* Until it does, the module
  docstrings are the architecture documentation, and they are unusually detailed —
  read `geometry.py`, `triage.py`, `qualify.py`, `robust.py`, `metric.py` and
  `measurement.py` before modifying the mathematics.
- **DECISIONS.md** — record of important architectural and product decisions and
  what they replaced. *Does not exist yet.* The reasoning it should hold is
  currently distributed across module docstrings and `rubric.yaml` comments.
- **TODO.md** — current work in flight. Open items are also listed under "Still
  open" in README.md and in §6 above.
- **README.md** — the user-facing setup and usage document: install, run, the
  interface, validation commands. It stays user-facing; product intent belongs
  here, not there.
- **QUICKSTART.md** — the four-screen reviewer walkthrough.
- **rubric.yaml** — the only file a reviewer should normally need to edit; its
  comments carry the measurement rationale.

**Known documentation discrepancies** (flagged, not silently corrected):

- README.md's rubric section describes "four quality items — evidence
  verifiability, outcome magnitude, shipping velocity, reciprocity". The rubric
  has **five**: `claim_credibility`, `agency`, `outcome_magnitude`,
  `shipping_velocity`, `reciprocity`. `evidence_verifiability` no longer exists —
  a test asserts its absence — but stale references remain in `tier0.py`'s
  docstring and in a dead branch of `rubric_score.py`.
- README.md's install section says "52 tests"; the suite is **154** tests
  (`python tests/test_all.py` reports 154/154 passing).
- README.md's `sensitivity` section quotes "0.43 overlap with 13/25 stable" from
  a run that predates a bug fix in `measurement.coding_sensitivity`: it used to
  pre-code `X` and then let `select_batch` apply its default `linear` coding on
  top, and the second pass clipped to [0, 4] — so `convex` (which reaches 10)
  and `wide_zero` (5) were being measured as something milder than themselves.
  The number needs re-measuring on a real pool; it has not been.
- The repository root contains `exposure-batch-review-copilot/`, a byte-identical
  packaged snapshot of the source tree, plus a `.zip`. **`src/`, `serve.py` and `rubric.yaml` at the
  repository root are the live copy**; the nested directory is `pack.sh` output and
  must not be edited.
