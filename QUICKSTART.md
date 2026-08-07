# Quickstart

You need Python 3.10+ and three packages. That is all.

```bash
pip install numpy pyyaml requests
python verify_install.py        # confirms everything is present and runs the test suite
python serve.py                 # opens http://127.0.0.1:8000
```

Nothing leaves your machine. The server binds to localhost, there is no account, no
upload, no telemetry.

---

## The four steps

**1 · Load.** Drop in a CSV export of your applications. Column names are matched loosely —
you do not need to rename anything. Every link an applicant claimed gets fetched and
checked, and quantitative claims get flagged when they are negated ("I have *never* worked
with agents") or belong to someone else ("*our competitor* raised $10m"). Anyone with no
verifiable artifact at all is filtered here, and you can see exactly who and why.

**2 · Score.** Two separate instruments, and keeping them separate is the whole idea:

- **Direction** — how is this person's capability *allocated*? Not how much they achieved.
  A 4 in one direction and 0 in the rest is a healthy profile, not a weak one.
- **Quality** — how good are they? Achievement lives here and only here.

Score in the grid. Every applicant's evidence, dead links, flagged claims and full answers
are one click away in the same row. With an API key a model will propose scores with a
citation behind each one, but you confirm every one — and the tool records where you
disagreed with it, which tells you which rubric items are badly written.

**3 · Batch.** Composes the set, not the top individuals. For each pick you get an honest
reason: they got in on strength, or because nobody else covers their direction. You also
see who *would* have been taken on quality alone and was not.

**4 · Checks.** Run all three before treating a batch as an answer:

- **Sensitivity** — the 0–4 anchors are ordered categories, but the maths reads them as
  a ratio scale. This re-runs the whole selection under five different but equally
  defensible codings. If the batch barely moves, the assumption is harmless. If it moves
  a lot, you have learned your batch is partly an artifact of an arbitrary choice.
- **Reliability** — have a second reviewer independently score 50–100 of the same
  applicants, upload both sheets, and find out whether you actually agree. Nothing
  downstream means anything if you do not.
- **Ablation** — one setting compresses how extreme a profile can look, which may be
  removing exactly the outliers you select for. This measures the difference and writes
  blind cohort sheets so your reviewers can settle it without knowing which is which.

---

## What it will refuse to do

If nobody has scored the direction items, it stops and says so instead of composing a
batch out of nothing. That is deliberate. The evidence checks can tell you who is real;
only a person can say what kind of builder they are.

## If something goes wrong

`python verify_install.py` prints file status, dependencies, import mode and the full
test result in four lines. Send that output.
