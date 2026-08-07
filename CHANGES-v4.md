# v4 — measurement theory, and the four empirical checks

52 tests. Verified from the src layout **and** from a flattened archive, including
the data-file resolution that broke v3.

---

## The main objection: ordinal anchors read as a ratio scale

**Correct, and it is the deepest thing said about this design so far.** The direction
items are ordered categories with behavioural anchors. The log-ratio geometry reads them
far more strongly: coding them `0,1,2,3,4` asserts that "defining" is exactly twice "a real
part" in the same multiplicative sense that "a real part" is twice "peripheral". Nothing in
the anchors establishes that.

**It is worse than stated.** The objection was raised against ilr and the intensity
coordinate. It applies equally to `q`, which is a weighted *geometric* mean —
`exp(Σ wₖ log(vₖ + ε))` — and therefore assumes exactly the same cardinality. That was my
own addition in v2, defended on non-compensatoriness grounds, and I did not notice it
carried a measurement assumption. It is now recoded alongside everything else in the
sensitivity analysis; leaving it fixed would have understated the sensitivity.

**On the standard defence, and why it does not apply.** The usual answer — Likert data is
fine for parametric statistics — is well supported (Lord 1953; Norman 2010; Carifio & Perla
2008, against Jamieson 2004), but it concerns means and correlations under interval-like
coding. Log-ratios need more than interval: a ratio scale with a true zero. Behavioural
anchoring (Smith & Kendall 1963) was designed to push rating scales toward interval
properties and helps, but the evidence that it achieves them is mixed (Jacobs, Kafry &
Zedeck 1980) — and interval is still weaker than what ilr needs. So the defence does not
reach.

Three responses shipped, in ascending cost:

**1. Measure what the assumption costs.** `coding` is now a first-class rubric setting, and
`exposure-select sensitivity` re-runs the whole selection under five monotone codings —
linear, convex `[0,1,3,6,10]`, concave `[0,1,1.8,2.7,4]`, wide-zero, threshold — reporting
cohort overlap and the stable core.

**On the sample pool this comes back at 0.43 worst-case overlap and 13/25 stable.** The
assumption is *not* harmless here. That is a real finding and it is now the headline of the
sensitivity command rather than a footnote. Anyone running this on real data needs to look
at that number before trusting a cohort.

**2. Calibrate the anchors instead of assuming them.** `measurement.calibrate_anchors` fits
a Bradley-Terry model to reviewers' paired comparisons *of the anchor labels* — the logit
twin of Thurstone's (1927) law of comparative judgement, which is what a small sample
supports — and returns a coding to drop into `rubric.yaml`. This is the tradition of the
magnitude-estimation work on verbal quantifiers (Cliff 1959; Bass, Cascio & O'Connor 1974).
It costs an hour from two or three reviewers and needs no applicant data. Tested against a
known convex spacing: correlation > 0.95, convexity recovered.

**3. Documented, not built: a graded response model.** Several indicators per dimension,
estimate a latent continuous θ (Samejima 1969). Correct long-run answer, overkill for a
first cohort. Noted in `measurement.py` so the path is visible.

**The claim language is fixed.** "The composition is structurally correct" was wrong. Scale
invariance of the *composition* is exact (v3, and still true); the *cardinalisation of the
anchors* is a working approximation whose cost is now measured and reported.

## The "1/8 of the geometry" claim

**Correct, and the fix is not just documentation.** Post-whitening variance share came back
at exactly 0.125 for all eight coordinates — because whitening exists to equalise variance.
The number looks like confirmation and measures nothing. It is retained only behind a field
literally named `variance_share_is_uninformative`.

Replaced with a drop-one-out measure: re-run selection without the intensity coordinate and
count the picks that change. On the sample pool, **5 of 25**. That is what intensity
contributes.

---

## The four empirical checks

### 1. Packaging — fixed at the root cause

v3 shipped a flattened archive where `data/sample_applications.csv` sat at the root as
`sample_applications.csv`. `verify_install.py` and `test_cli_refuses_to_fabricate_directions`
looked only in `data/`. **36/37, not the 37/37 the changelog claimed.** The changelog was
false about the artifact actually sent, for the second release running.

Root cause was hard-coded folder paths. `_bootstrap.resolve_asset()` now searches the root,
`data/`, and two levels up; `verify_install.py` and the test suite both use it and
`verify_install` prints where it found the file. The class of bug is gone rather than the
instance.

The standing rule, since I have now got this wrong twice: **run `./pack.sh`, extract the
zip somewhere clean, run `python verify_install.py` there, and quote that number.**

### 2. Coding sensitivity — implemented, and it found something

`exposure-select sensitivity <review.csv>`. Reports per-coding overlap, worst case, stable
core, and the intensity drop-out. Verdict thresholds: ≥0.8 robust, ≥0.6 report your coding,
below that calibrate before trusting the cohort.

### 3. Inter-rater reliability — implemented

`exposure-select reliability <sheet1> <sheet2> ...`. Per item: **Krippendorff's α with the
ordinal difference function** (any number of raters, tolerates missing, counts 3-vs-4 as
milder than 1-vs-4), **ICC(2,1) and ICC(2,k)** (Shrout & Fleiss 1979 — ICC(2,k) is what
tells you whether double-rating pays for itself), rater leniency spread, and the halo
diagnostic (Thorndike 1920).

α is validated against a hand calculation, both limits, the ordinal near/far ordering, and
missing data. My first implementation was wrong — the coincidence loop compared float
*identity* rather than rating *position*, so same-valued ratings were mishandled and random
data scored 0.14 instead of 0. Caught by the limit check.

`dual_rating_assignment` draws the second-rating sample at random rather than from cases a
reviewer found hard — reliability estimated on difficult cases only is a lower bound on a
sample nobody can define.

### 4. Soft-normalisation ablation and blind reviewer protocol — implemented

`exposure-select ablation <review.csv> --reviewers a,b,c`. Compares both geometries on mean
q, atypicality, **extreme-profile retention**, faultline and coverage, then writes one
anonymised cohort sheet per reviewer plus a key file they never see. Labels are randomised
per reviewer, so a reviewer who guesses the pattern from one sheet learns nothing about
another's.

**The concern was right.** On the sample pool, soft normalisation retains **0.48** of the
most atypical qualified applicants against **0.60** for raw whitened, with 5 of 25 picks
differing. Compression is measurably removing outlier profiles — the thing Exposure says it
selects for. Not enough to settle it internally, which is why the reviewer protocol exists.

`analyse_blind_preferences` runs a two-sided exact binomial — **and flags underpowered
panels.** With three reviewers the smallest achievable p is 0.25, so no result can be
significant. Returning a quiet null there invites someone to read 3/3 as proof; the report
now says six reviewers is the minimum panel that could detect anything, and points at the
written reasons as the real output.

---

## Not changed

Soft normalisation stays the default. The ablation reports a difference; it does not
establish which is better, and that is a question about what Exposure wants. Reviewers
decide, and the switch is one flag.

## Still open

- **Rolling review.** Unchanged. Needs a volume estimate from one real cycle.
- **Causal validity.** Unchanged and unfixable in code. Until introductions are randomised,
  a fitted `A` is a hypothesis.
- **Graded response model.** The proper fix for the measurement issue, deferred on purpose.

Agreed with the recommendation to stop redesigning the core. Everything in v4 is
measurement and validation; the selection mathematics is untouched.
