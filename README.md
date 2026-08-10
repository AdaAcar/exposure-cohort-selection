# Exposure Batch Review Copilot

A three-stage review funnel built around a cohort-composition engine.

    N  --cheap, high recall-->  M  --human-->  K  --composition-->  25

Not an autonomous admissions algorithm. It automates the evidence work, structures human
judgment, surfaces uncertainty, and supports cohort-level decisions. The committee stays
human — and the pipeline refuses to compose a batch nobody has scored.

**The scalability constraint is dM/dN much less than 1.** Human review is a budget that
grows sublinearly with applications: 150 applications means 60 reviewed, 15,000 means 375.
Expensive computation follows the same shape (`c1·N + c2·M1 + c3·M2`). The optimiser was
never the bottleneck; deciding who deserves expensive review is.

See `QUICKSTART.md` for the workflow. What follows is the engine underneath.

Two problems, one pipeline:

1. **Throughput.** Hundreds of applications reviewed by hand. This reads every claimed link, flags which quantitative claims are negated or belong to somebody else, and hands a reviewer a pre-filled sheet with a citation behind every number.
2. **Composition.** The last 25 are not the top 25. This picks the *set* that covers the most ground, and says for each pick whether it got in on strength or on coverage.

Nothing decides anything on its own. A human scores every direction before the optimiser runs — and if nobody has, the pipeline stops rather than guess.

---

## The interface

```bash
python serve.py          # opens http://127.0.0.1:8000
```

Standard library only — no Flask, no npm, no build step.

| Module | Stage | What it does |
|---|---|---|
| `claims.py` | A | claim-level evidence; **accessibility separated from credibility** |
| `triage.py` | A | three-pass cascade, confidence bands, sublinear review budget |
| `qualify.py` | B | proposal-and-confirm scoring, the qualified set, dual-review sampling |
| `robust.py` | C | decision stability — inclusion frequency under input noise, model fixed; counterfactuals |
| `sensitivity.py` | C | specification sensitivity — selected under n of 12 named alternative models |
| `compare.py` | C | four cohorts side by side, with selection ratio |
| `select.py`, `geometry.py`, `metric.py` | C | the engine — unchanged except for lock/exclude |
| `store.py` | — | append-only audit, rubric/model/geometry versions |
| `interactions.py` | — | pairing-outcome schema, deliberately unused in selection |

## Install

```bash
python verify_install.py                       # files, deps, imports, 154 tests — run this first
pip install -e .                               # optional
export GITHUB_TOKEN=ghp_...                    # optional; else GitHub is rate-limited
export ANTHROPIC_API_KEY=sk-ant-...            # optional; else score by hand
```

`python run.py ...` works with no install at all, so a partial extraction can't block you.

## Run

```bash
python run.py run applications.csv --stop-after-tier1 -o out/
#   fill out/review.csv — direction and quality scores, citations pre-filled
python run.py run applications.csv --review out/review.csv -k 25 -o out/
open out/report.html
```

Column names are matched loosely — export from any form tool. Anything not recognised as a structured field is treated as free-text answers. `--offline` skips network fetching for a dry run; `--no-llm` skips model scoring.

| Output | What it is |
|---|---|
| `report.html` | The whole thing, self-contained, opens from disk |
| `review.csv` | Scoring sheet with citations and flagged claims |
| `selection.json` | Picks, gain trace, atypicality, diagnostics |

---

## The rubric

`rubric.yaml` is the only file you should need to edit. It defines two instruments measuring **genuinely different latent variables**:

**Eight direction items** — engineering, applied AI, distribution, commercial, product/design, domain, capital, organising. One shared 0–4 scale: *"not part of how they work"* → *"the defining thing they do"*. These measure how capability is **allocated**, never how much was achieved.

**Four quality items** — evidence verifiability, outcome magnitude, shipping velocity, reciprocity. Achievement lives here and only here. Aggregated by weighted **geometric** mean, so weak verifiability can't be bought off with strong everything else.

The separation is enforced by the geometry, not trusted: direction scores are read as **compositions** and mapped through the isometric log-ratio transform, which is scale-invariant. `(4,4,2,2)` and `(2,2,1,1)` are the same direction — exactly, at production defaults, because zeros are replaced multiplicatively rather than with an additive pseudocount. Verify on your own pool with `scale_invariance_distortion()`.

Closure discards one real thing: **intensity**, `log(Σⱼ xⱼ)`. A polymath and a competent generalist can be allocated identically and have identical `q`. So intensity is carried as a ninth coordinate rather than pretended into `q`. Three quantities: quality `q`, composition `z`, intensity `b`.

---

## How it works

**Tier 0 — evidence discovery. Not scoring.** Resolves claimed URLs and classifies them by *modality*; surfaces quantitative claims as spans with negation, first-person and third-party flags. Sets only the two quality items an artifact can settle. It assigns **no direction scores** — bag-of-words cannot read negation, and a filter that scores *"I have never worked with agents"* as AI experience is worse than no filter.

Tier 0 measures **evidence existence per modality**, never evidence quality in one modality: a live pricing page, an App Store listing and a code repo count identically. Weight them differently and you delete whole directions before the optimiser sees them. The report's **gate neutrality check** verifies this per modality every run.

**Tier 1 — model proposes.** Every item scored with a citation quoting the justifying phrase. No citation, no score. Instructed explicitly on negation and attribution, and shown Tier 0's flags.

**Tier 2 — human confirms.** `review.csv` arrives pre-filled. ~2–3 minutes per applicant instead of ~15. Overrides are logged, and per-item model-vs-human disagreement is reported — the items with the most disagreement have the worst anchors, and those are what to fix first. Keeping a human here also keeps this outside fully-automated-decision rules (GDPR Art. 22).

**Tier 3 — composition.** `L = diag(q) K diag(q)`, `K` an RBF kernel over embedded directions, maximise `log det L_S` by greedy incremental Cholesky. Five steps, each fixing a specific defect — see `geometry.py`:

| Step | Why |
|---|---|
| multiplicative zero replacement | keeps scale-invariance exact; an additive pseudocount breaks it by ~28% of typical spread |
| composition → ilr | scale-invariance; correct geometry for allocation data |
| + intensity coordinate | the one thing closure discards, and it is not in `q` |
| centre on pool | the shared component carries no selection information |
| shrinkage whiten | corrects halo without inverting noise (Schäfer–Strimmer) |
| soft-normalise | keeps atypicality; hard normalisation inflated noise to unit length |
| RBF kernel | stays full rank; a linear Gram has rank ≤ 7, so `det(L_S) ≡ 0` at k=25 |

The greedy gain decomposes exactly: `gain = 2·log(q) + log(residual)`. Every pick carries an honest reason; every near-miss a counterfactual.

**Faultline check.** A batch can cover every direction and still split into two cliques that never talk (Lau & Murnighan 1998). Cross-cutting variety is what you want; aligned variety is not. `Fg` is reported per run.

---

## Validation commands

The selection mathematics is only as good as the ratings going in and the assumptions
underneath. Three commands check that, and all three should be run before a cohort is
treated as an answer.

```bash
exposure-select sensitivity out/review.csv          # does the cohort survive a different anchor coding?
exposure-select reliability out/r1.csv out/r2.csv   # do two reviewers agree?
exposure-select ablation out/review.csv --reviewers onur,cem,umut
```

**Sensitivity.** The rubric anchors are ordered *categories*; the log-ratio geometry reads
them as a ratio scale. Coding them `0,1,2,3,4` asserts that "defining" is exactly twice "a
real part" — nothing in the anchors establishes that, and it applies equally to the
intensity coordinate and to `q`'s geometric mean. `sensitivity` re-runs selection under five
monotone codings and reports overlap and the stable core. Read `min_overlap`: it is the
worst-case share of the cohort that survives a defensible change of coding. If it is low,
use `measurement.calibrate_anchors` to estimate the spacing from reviewers' paired
comparisons of the anchor labels rather than assuming it.

> This section previously quoted "0.43 overlap with 13/25 stable" from a sample-pool run.
> That number predates a fix in `coding_sensitivity`, which used to apply each coding to the
> direction scores and then let `select_batch` apply its default `linear` coding on top —
> the second pass clips to [0, 4], so `convex` (which reaches 10) and `wide_zero` (5) were
> measured as milder codings than themselves. **The figure needs re-measuring on a real
> pool; it has not been.** The same question is now also answered inside the reviewer
> workspace, on the qualified set, by the Cohort tab's specification-sensitivity panel.

The Cohort tab reports two things about the recommended batch, and they are not
interchangeable:

- **Decision stability** — how often each applicant is selected when the scores are noisy
  and the model is held fixed. A frequency, with its Monte-Carlo standard error, conditional
  on a noise model that is currently *asserted* rather than measured and is printed next to
  the result.
- **Specification sensitivity** — how many of 12 named alternative models select them.
  A count, never a probability: there is no defensible prior over model families to average
  with, so none is applied and the specifications are listed instead.

**Reliability.** Krippendorff's α (ordinal), ICC(2,1) and ICC(2,k), rater leniency spread,
and the halo diagnostic, per item. Nothing downstream means anything if two reviewers scoring
the same applicant disagree, and only dual-rating can tell you. Items below α 0.667 get named.

**Ablation.** Soft normalisation compresses radial magnitude, so genuinely extreme profiles
become less distinguishable from merely unusual ones — and Exposure says it selects for
outliers. Measured on the sample pool: soft retains 0.48 of the most atypical applicants,
raw whitened 0.60. The command writes blind, per-reviewer-randomised cohort sheets plus a
key, and the analyser flags panels too small to be significant (below six reviewers, nothing
can be).

---

## The learned metric

`metric.fit_productive_difference_metric()` learns a PSD `A` whose induced distance tracks pairing outcomes, controlling for quality and batch. It learns **which kinds of difference have been productive** — not general complementarity. A Mahalanobis form is symmetric and global, so it cannot represent position-dependent structure like *"builder + seller works, seller + domain expert does not"*.

That restriction is what makes it estimable at these sample sizes, and it is **testable**: `specification_test()` fits the difference model against the general symmetric bilinear pair model — of which it is exactly the nested restriction — on identical folds. Measured gap of +0.02 when a difference metric is the right family, +0.64 when it isn't. That is how you learn whether it's time to go collect randomised interaction data.

It is **gated**: k-fold held-out R² against a permutation null. If the signal doesn't clear it, `A` comes back as the identity and `accepted` is `False`. Passing its output to `select_batch` is always safe. Measured — 0/30 false accepts on null data, power rising from 0/5 at 30 pairs to 5/5 at 300.

Regression cannot fix *assignment* confounding: if organisers paired people they already expected to succeed, `A` absorbs their priors. `randomisation_plan()` builds a stratified randomised-introduction schedule. Until some pairings are randomised, treat a fitted `A` as a hypothesis, not a result.

That longitudinal graph — members × introductions × outcomes — is the asset nobody outside the network can reproduce. The applicant filter is not.

---

## Still open

- **Rolling review.** You cannot optimise a set you accept sequentially. Needs a threshold policy with seats held back for late arrivals; needs a volume estimate from one real cycle first.
- **Rater calibration.** Dual-score one batch before trusting any number. If PC1 of the rubric explains >60% of variance, you are measuring reviewer impressions, not direction. A reported shrinkage α near 1.00 is the early warning.

## Try it

```bash
python run.py run data/sample_applications.csv --offline --no-llm --stop-after-tier1 -o out/
```

160 synthetic applicants, no network. Shows the sheet and the report shape before you point it at real data.

## Sending it to someone

```bash
./pack.sh                    # builds a zip that preserves the directory structure
```

Some download paths flatten folders, which strips `src/exposure_select/` and leaves loose modules that cannot resolve their relative imports. `_bootstrap.py` recovers from that automatically and it is covered by a test — but ship a correct archive rather than relying on the recovery path, and have the recipient run `python verify_install.py` before you claim anything about it.
