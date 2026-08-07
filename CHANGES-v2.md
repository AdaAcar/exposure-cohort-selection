# Response to the review — what changed, what didn't, and why

Every point is answered. Two are not accepted as stated; the reasoning is below.
Everything accepted has a regression test in `tests/test_all.py` (29 tests, all passing).

---

## Accepted and fixed

### 1. Row normalisation destroyed magnitude — correct, and it was the worst bug

`r -> r/||r||` mapped `(0.1, 0, ...)` and `(4, 0, ...)` to the same unit vector, so an
applicant barely distinguishable from the pool mean and a genuine outlier became
geometrically identical. Worse: after centring, an applicant sitting at the mean has a
residual that is *pure rubric noise*, and normalisation inflated that noise to unit length.

Replaced with `z / sqrt(c + ||z||²)`, `c` = median squared norm. Monotone in `||z||`,
bounded so no single outlier dominates the kernel, scale-free. Near-mean applicants now
stay near the origin — which means near each other, which correctly marks them as mutually
redundant. `||z||` is exported as `atypicality` per applicant.

Test: `test_soft_normalisation_preserves_magnitude_ordering`

### 2. Raw sample covariance was too aggressive to invert — correct

`1e-6 * I` was numerical stabilisation, not statistical regularisation. On ordinal 0-4
judgements the smallest sample eigenvalue is mostly noise, and `1/sqrt(λ)` declares the
dimension nobody can distinguish people on to be the most important one.

Replaced with Schäfer–Strimmer target-D shrinkage: correlations shrink toward zero at an
analytically chosen intensity, variances untouched, plus a relative eigenvalue floor as a
second line of defence. Measured behaviour: α = 0.37 at n=20, 0.16 at n=60, 0.05 at n=200,
0.002 at n=5000. It is reported in the run output and the HTML report — if α comes back at
1.00, the rubric found no reliable correlation structure and you should know that.

Test: `test_shrinkage_intensity_falls_as_data_grows`

### 3. The rubric's "directions" were achievement ladders — correct, and the deepest point

`capital_access` ran "no exposure → top-tier backing". `monetization` ran "none → six
figures". So an accomplished applicant got a high `q` *and* a distinctive direction, and
the same success was counted twice. The separation was asserted in the comments and
contradicted by the anchors.

The rubric is rewritten (`version: 2`). Direction items now measure **allocation of
capability** on one shared 0–4 scale — "not part of how they work" → "the defining thing
they do" — with a `looks_like` description instead of an achievement ladder. `capital_access`
became `capital` ("how much of their work is about how ventures get financed"),
`monetization` became `commercial`, `systems_depth` became `engineering`.

Then the geometry enforces it rather than trusting it: direction vectors are treated as
**compositions** and mapped through the isometric log-ratio transform. ilr is
scale-invariant, so `(4,4,2,2)` and `(2,2,1,1)` are the same point. Overall level *is*
quality, and quality is `q`. The separation is now structural.

This also brought a correctness fix in its own right. Direction scores are constant-sum
once read as allocations, and Euclidean geometry on constant-sum data carries spurious
negative correlation and is not subcompositionally coherent (Aitchison 1986). ilr maps
the simplex isometrically into R^(d−1), where the Mahalanobis and RBF steps are legitimate.
A useful side effect: d−1 = 7 coordinates rather than 8, which sharpens the reason the
kernel must be RBF rather than linear.

Tests: `test_ilr_is_scale_invariant`, `test_ilr_is_an_isometry_of_aitchison_distance`,
`test_rubric_direction_anchors_carry_no_achievement_language`

### 4. `fit_metric` had the wrong semantics — correct, and worse than described

The old code fitted `synergy ≈ xᵢᵀ M xⱼ` and then applied `M` as a Mahalanobis distance.
Expanding it shows the failure is not merely a mismatch but a **sign inversion**:

```
(xᵢ - xⱼ)ᵀ M (xᵢ - xⱼ) = xᵢᵀMxᵢ + xⱼᵀMxⱼ - 2·xᵢᵀMxⱼ
```

High learned synergy → small distance → large kernel value → the DPP treats the pair as
**redundant and pushes them apart**. It did the exact opposite of its stated purpose.

Rewritten to regress distance on outcome directly. Since
`d_A(i,j) = ⟨A, ddᵀ⟩` is *linear* in `A`, this is a ridge regression on `vec(ddᵀ)` followed
by projection onto the PSD cone. No reinterpretation step, no sign ambiguity. Measured
correlation between learned distance and residual outcome: **+0.88**.

Three further problems surfaced while building it, each fixed:

- **A fixed ridge shrinks identically at 30 pairs and 3000.** λ is now selected by
  generalised cross-validation, so shrinkage is heavy when the data cannot support
  p(p+1)/2 parameters and light when it can.
- **Flooring eigenvalues at ~0 annihilated directions.** That asserts the data *proved* a
  direction irrelevant, which thin data never proves. Floored relatively instead, which
  compresses rather than deletes.
- **In-sample fit proves nothing.** A ridge fit distorts `A` on pure noise just as readily
  as on real structure — the first working version reported `deviation_from_identity ≈ 0.78`
  whether or not any complementarity existed. Every fit is now gated by k-fold held-out R²
  against a 200-draw permutation null. **If it doesn't clear the null, `A` comes back as the
  identity.** Measured: 0/30 false accepts on null data; power rises 0/5 at 30 pairs → 5/5 at 300.

Tests: `test_metric_returns_identity_on_pure_noise`,
`test_learned_distance_has_the_right_sign`, `test_metric_recovers_true_structure_with_enough_pairs`

### 5. Confounding in pairing outcomes — correct

`y_ij = a + b₁(qᵢ+qⱼ) + b₂|qᵢ−qⱼ| + batch FE + e_ij` is fitted first, and `A` is fitted on
`e_ij` only. `controls_r2` is reported: if quality and batch alone explain most of the
variance, there is little left for complementarity to claim, and you are told so.

This handles *composition* confounding. It does not handle *assignment* confounding, and no
regression can — if organisers paired people they already expected to succeed, the pairing
indicator is endogenous. That needs design, so `randomisation_plan()` builds a stratified
randomised-introduction schedule (default 15%, stratified so pairs stay plausible enough
that members actually engage). The accepted-metric warning says this out loud.

Test: `test_metric_controls_for_quality`

### 6. The quality scalar was fully compensatory — correct

A weighted arithmetic mean let strong velocity and reciprocity buy off weak verifiability,
contradicting the stated premise that unverified evidence undermines everything. Switched to
a weighted **geometric** mean (`quality_aggregation: geometric`, switchable back). Same
reasoning that moved the UN Human Development Index off an arithmetic mean in 2010.

Test: `test_quality_is_non_compensatory`

### 7. Tier 0 keyword scoring was indefensible — correct

Bag-of-words cannot represent negation or attribution: *"I have never worked with RAG"*
scored applied-AI, *"our competitor raised $10m"* scored capital traction, *"I worked with a
team of 15"* scored as having built one.

**Tier 0 no longer produces direction scores at all.** It resolves links, classifies them by
*modality*, and surfaces quantitative claims as **evidence spans** with negation, first-person
and third-party flags — pointers for a reader, never numbers. It sets exactly two quality
items, both artifact-derived (`evidence_verifiability`, `shipping_velocity`);
`outcome_magnitude` and `reciprocity` are left `None` because they require reading sentences.

Consequence, and the right one: with no model and no filled review sheet there is nothing to
compose a batch from, and **the CLI exits 2 rather than fabricating directions.**

The flags are also passed to the Tier 1 prompt, which now instructs explicitly on negation
and attribution.

Tests: `test_negation_is_flagged`, `test_third_party_attribution_is_flagged`,
`test_cli_refuses_to_fabricate_directions`

### 8. "This is a review-efficiency problem, not a ranking problem" — correct

150 applications for 25 places does not need an autonomous filter. `tier0_shortlist` now
defaults to `null`: everyone clearing the evidence gate goes to rubric scoring. The
throughput win comes from pre-filled sheets with citations, not from machine rejection.

### 9. Packaging — fixed defensively

The layout was already `src/exposure_select/` with `rubric.py` present, so the flat archive
you saw was an extraction artifact rather than the source tree. Fixed so it cannot bite
regardless: `run.py` runs with **no install at all** and falls back to a flat layout,
`python -m exposure_select` works, and `verify_install.py` checks every required file,
every dependency, every import, and runs the full test suite in one command.

---

## Not accepted as stated

### "Exposure explicitly mentions a Community Brain product"

I could not verify this. I fetched `exposureai.org`, `/apply`, `/academy` and `/verified`,
and searched. There is no "Community Brain" anywhere in their public material. The strategic
conclusion drawn from it — that the longitudinal interaction graph is the defensible asset —
is right on its own merits and is in the README. But do not put that phrase in a pitch as
something they said. If it is real it is from a source I could not reach, and the risk of
attributing a roadmap to someone who never announced it is not worth the rhetorical gain.

### "Use the whitened residual directly" (as the primary option)

Half-accepted. Dropping normalisation entirely restores magnitude but lets a single extreme
outlier dominate every RBF distance, which collapses the rest of the pool into mutual
indistinguishability — the same pathology in the opposite direction. The soft normalisation
offered as the alternative is the right answer, and it is what was implemented, with `c` set
from the data rather than hand-tuned.

---

## Found while fixing, not in the review

- **`read_review_sheet` routed every direction score into `quality`.** It chose the
  destination by testing `k in app.directions`, and Tier 0 now leaves `directions` empty —
  so a reviewer's whole afternoon of direction scores silently vanished. Routing is now by
  rubric membership. (`test_review_sheet_routes_scores_to_the_right_instrument`)
- **A garbled cell killed the run.** Unparseable values are now noted per applicant and
  skipped. (`test_review_sheet_survives_a_garbled_cell`)
- **`to_composition` produced `-inf` silently** on a zero score with `pseudocount=0`. Now
  raises with a message naming the fix.
- **Faultline diagnostic added** (Lau & Murnighan 1998; Thatcher & Patel 2012). A batch can
  cover every direction and still split into two cliques that never talk. What you want is
  *cross-cutting* variety, not *aligned* variety. `Fg` is the share of variance explained by
  the strongest two-way split, reported per run.

---

## Still open

- **Rolling review.** You cannot optimise a set you accept sequentially. Needs a threshold
  policy: observe ~1/e of expected volume, estimate the marginal-gain distribution, accept
  above a declining threshold, hold ~5 of 25 seats for late arrivals. Not implemented — it
  needs a volume estimate from one real cycle.
- **Rater calibration.** Dual-score one batch and check per-item agreement before trusting
  any number. If PC1 of the rubric explains >60% of variance, the instrument is measuring
  "how impressed was the reviewer" rather than direction, and the anchors need rewriting.
  The reported shrinkage α is an early warning: α near 1.00 means no reliable correlation
  structure was found.
