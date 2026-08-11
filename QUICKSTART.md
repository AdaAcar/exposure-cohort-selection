# Exposure Batch Review Copilot — quickstart

You need Python 3.10+ and three packages.

```bash
pip install numpy pyyaml requests
python verify_install.py        # checks everything is present, runs 85 tests
python serve.py                 # opens http://127.0.0.1:8000
```

Nothing leaves your machine. Localhost only, no account, no upload, no telemetry.

---

## What this is

Not an admissions algorithm. A copilot that automates the evidence work, structures your
judgment, surfaces uncertainty, and helps you reason about cohorts. **The committee stays
human**, and the tool refuses to compose a batch if nobody has scored anybody.

```
   N  ──cheap, high recall──►  M  ──human──►  K  ──composition──►  25
 all           Stage A       review        qualified            seats
```

The point is that **M grows far more slowly than N**. At 150 applications you review 60.
At 15,000 you review 375 — not 6,000. Reviewer effort tracks the number of genuinely
ambiguous cases, not the number of submissions.

---

## The four screens

**Load.** Drop in a CSV. Stage A runs three passes: cheap parsing for everyone, link
resolution for plausible candidates, deep reading only for the uncertain band. Every claim
is extracted with its provenance, and claims that are *negated* ("I have **never** worked
with agents") or *someone else's* ("**our competitor** raised $10m") are flagged rather than
counted.

Nothing is rejected by a score. Rejection is reserved for checkable facts — duplicate, spam,
empty submission. Everything else that does not make the review budget is **held with a
stated reason**, so you can always go back and look.

**Applicants.** One row per person, with filters and queues so you never scroll the pool.
Two columns are deliberately separate:

- **Evidence accessibility** — can an outsider inspect the work?
- **Claim confidence** — should you believe it?

Someone three years inside a company that ships nothing publicly has low accessibility and
possibly very high credibility. Collapsing those into one score doesn't make them look
uncertain, it makes them look weak — systematically, to everyone under an NDA. Low
accessibility routes to *manual verification*, never to a low score.

**Review.** Confirm or correct, not blank-form scoring. Each item shows the proposed score,
the anchor it matched, the evidence, the counter-evidence, and how uncertain the proposal is.

Two items are left entirely to you: **builder agency** and **reciprocity**. Whether someone
originated work or executed work somebody else defined requires reading their story, and a
keyword count guessing at it would be confidently wrong in exactly the cases that matter.

The output is a **qualified set**, and the rule is strict: everyone in it is someone you'd
be comfortable admitting *even if cohort composition did not exist*. Composition then runs
only inside that set, so it can never rescue a weak applicant for being unusual.

**Cohort.** Not a ranked list of 25. You get a recommended batch, and then two separate
readings of how much to trust it. They answer different questions and the screen keeps them
apart on purpose.

*1 — Decision stability.* "If the reviewers had scored slightly differently, would the same
people get in?" The optimiser is rerun a hundred times with the **scores** perturbed and the
**model held fixed**, and reports:

- **stable admits** — in under nearly every draw; noise alone won't move them
- **contested** — genuinely competing for the last seats; your call matters most
- **rarely selected** — seldom in, but worth seeing before you close

Each row shows a frequency *and* its margin of error. Read the noise-model box above it
first: those numbers are currently **asserted, not measured from your reviewers**, so the
frequencies are conditional on an assumption. If the tie diagnostic says a lot of people sit
within one noise sd of the last seat, the marginal seats are genuinely tied and no amount of
computation will separate them — that's a finding about your pool, not a failure.

*2 — Specification sensitivity.* "If we'd built the maths slightly differently, would the
same people get in?" The optimiser is rerun once under each of **12 named alternative
models** — different anchor codings, the intensity coordinate off, soft normalisation off,
wider and narrower kernels, different shrinkage — with the scores held fixed. You get
**"selected under 8 of 12 specifications"**, the list of which eight, and for each
specification exactly who enters and who leaves.

This is deliberately *not* a percentage. There's no honest way to say how much to believe
one defensible coding over another, so the tool doesn't pretend to: it shows you the twelve
and lets you weigh them.

**Lock** anyone you're certain about and the optimiser fills the remaining seats around them.
**Exclude** anyone you can't take and it recomputes instantly. Locks and exclusions hold in
every draw and every specification — they're marked as your decisions, not as results.
Every candidate near the boundary shows who they'd displace, what coverage that gains or
loses, and what it costs.

**Compare.** Quality-only, composition, the stability consensus, and whatever you picked by
hand, side by side. If composition isn't earning its place, this screen says so — and it
reports the **selection ratio**, because taking 25 of 40 leaves nothing to differentiate,
and that's a property of how selective the round is rather than a fault in the method.

---

## What it refuses to do

- Compose a batch from unscored applicants — it stops and tells you what's missing.
- Reject anyone on a probabilistic score.
- Let composition influence whether someone is admissible.
- Use past 1:1 pairing outcomes to shape selection. The schema is there and recording, but
  historical pairings are confounded by whoever made the introductions. Randomise a tenth of
  them for a cycle first; until then any learned metric recovers your own priors.

## Versioning

Nothing is overwritten. Every proposal, confirmation and override is appended with its
rubric, model and geometry version, the reviewer, and a timestamp. When the rubric changes
you can still tell which decisions were made under which version — otherwise every
comparison against last batch quietly becomes meaningless.

## If something breaks

`python verify_install.py` prints files, dependencies, import mode and test results in four
lines. Send that output.
