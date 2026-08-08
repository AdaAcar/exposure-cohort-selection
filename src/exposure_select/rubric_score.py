"""Tier 1-2 — rubric scoring.

Tier 1: a model proposes every rubric item WITH a citation to a specific
artifact. It is never asked for an overall impression, and it never sees
the selection objective. Optional: without an API key the Tier 0 automatic
scores carry through unchanged and the pipeline still runs end to end.

Tier 2: a human confirms. `write_review_sheet` emits a CSV pre-filled with
the proposals and their citations; `read_review_sheet` reads it back. Every
override is recorded so you can measure model-vs-human disagreement per
rubric item — that is the calibration loop, and it is the reason to keep
the sheet rather than trusting the model.

Human confirmation records that a reviewer looked at the applicant, not that
they disagreed with the model. A reviewer who checks every proposed score and
agrees with all of them must still count as `score_source == "human"` — that
is what `require_human_confirmation` is actually gating on (PROJECT.md
invariant 5). Moving a score is unambiguous evidence of that: nobody edits a
cell by accident. Agreeing with every value leaves the numbers identical to
what `write_review_sheet` prefilled, so the sheet carries an explicit
`reviewed` column for that case — the CSV analogue of clicking "confirm" in
the web workspace, which sets `score_source` on submission regardless of
whether any value changed (`pipeline.apply_scores`). Generating or re-opening
a sheet nobody has touched must leave `reviewed` blank and every value
unmoved, so it stays unconfirmed.

Keeping a human on this step is also what keeps fully-automated-decision
rules (GDPR Art. 22) out of scope, which matters given how much of the
membership sits in the EU.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from .rubric import Applicant, Rubric

SYSTEM = """You score applicants to a builder community against a fixed rubric.

Rules:
- Score ONLY from evidence in the material provided. Absent evidence scores 0.
- Every non-zero score needs a `cite` quoting the exact phrase or naming the
  specific artifact that justifies it. No citation means the score must be 0.
- Check negation and attribution before scoring. "I have never worked with
  agents" is evidence AGAINST an AI orientation. "Our competitor raised $10m"
  and "I worked with a team of 15" are not the applicant's own achievements.
- Do not reward writing quality, ambition, enthusiasm, or fluency.
- Do not compare the applicant to anyone else.
- DIRECTION items measure how the person's capability is ALLOCATED, never how
  much they achieved. Scale, revenue, funding and prestige must never raise a
  direction score — those belong to the quality items. A 4 in one direction
  and 0 in every other is a normal, healthy profile, not a weak one.
- Return ONLY a JSON object. No prose, no markdown fences."""


def _payload(app: Applicant, rubric: Rubric) -> str:
    arts = "\n".join(
        f"- [{'LIVE' if a.get('ok') else 'DEAD'}] ({a.get('modality') or '-'}) {a['url']} — "
        f"{a.get('title','')} :: {(a.get('body') or '')[:600]}"
        for a in app.artifacts[:8]) or "- none supplied"
    spans = "\n".join(
        f"- \"{s['quote']}\"{' [NEGATED]' if s['negated'] else ''}"
        f"{' [THIRD PARTY]' if s['third_party'] else ''}: ...{s['context']}..."
        for s in app.evidence_spans[:12]) or "- none found"
    gh = app.signals.get("github") or {}
    gh_line = (f"repos={gh.get('original_repos')} stars={gh.get('stars_total')} "
               f"langs={','.join(gh.get('languages', [])[:8])} "
               f"last_push_days_ago={gh.get('commit_recency_days')}") if gh.get("ok") else "none"
    schema = {**{k: {"score": 0, "cite": ""} for k in rubric.direction_keys},
              **{k: {"score": 0, "cite": ""} for k in rubric.quality_keys}}
    return (f"{rubric.prompt_block()}\n\n"
            f"## APPLICANT {app.id}\nCity: {app.city}\nGitHub: {gh_line}\n\n"
            f"### Artifacts\n{arts}\n\n"
            f"### Quantitative claims found in the text (flags are hints, verify "
            f"them yourself against the sentence)\n{spans}\n\n"
            f"### Application text\n{app.text[:6000]}\n\n"
            f"Return JSON exactly matching this schema:\n{json.dumps(schema)}")


def score_with_model(apps: list[Applicant], rubric: Rubric,
                     model: str = "claude-sonnet-4-6",
                     api_key: str | None = None) -> list[Applicant]:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        for a in apps:
            a.notes.append("tier1 skipped: no ANTHROPIC_API_KEY, kept tier0 scores")
        return apps

    import anthropic
    client = anthropic.Anthropic(api_key=key)

    for app in apps:
        try:
            msg = client.messages.create(
                model=model, max_tokens=2000, system=SYSTEM,
                messages=[{"role": "user", "content": _payload(app, rubric)}])
            txt = "".join(b.text for b in msg.content if b.type == "text")
            data = json.loads(re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M))
            app.directions = {k: float(data.get(k, {}).get("score", 0))
                              for k in rubric.direction_keys}
            # Tier 0's artifact-derived verifiability is more reliable than a
            # model's reading of it, so it wins; the rest come from the model.
            keep = app.quality.get("evidence_verifiability")
            app.quality = {k: float(data.get(k, {}).get("score", 0))
                           for k in rubric.quality_keys}
            if keep is not None:
                app.quality["evidence_verifiability"] = keep
            app.signals["citations"] = {k: v.get("cite", "") for k, v in data.items()
                                        if isinstance(v, dict)}
            app.score_source = "llm"
        except Exception as e:
            app.notes.append(f"tier1 failed, kept tier0 scores: {str(e)[:100]}")
    return apps


REVIEWED_TRUTHY = {"y", "yes", "1", "true", "x", "confirmed", "reviewed", "done"}


def write_review_sheet(apps: list[Applicant], rubric: Rubric, path: str | Path) -> Path:
    keys = rubric.direction_keys + rubric.quality_keys
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "city", "source", "reviewed", "links"] + keys +
                   [f"cite__{k}" for k in keys])
        for a in apps:
            cites = a.signals.get("citations", {})
            w.writerow(
                [a.id, a.name, a.city, a.score_source,
                 "yes" if a.score_source == "human" else "",
                 " | ".join(x["url"] for x in a.verified_artifacts[:4])] +
                ["" if a.directions.get(k, a.quality.get(k)) is None
             else a.directions.get(k, a.quality.get(k)) for k in keys] +
                [(cites.get(k, {}) or {}).get("cite", "") if isinstance(cites.get(k), dict)
                 else cites.get(k, "") for k in keys])
    return path


def read_review_sheet(apps: list[Applicant], rubric: Rubric, path: str | Path, *,
                      store=None, reviewer_id: str = "reviewer") -> list[Applicant]:
    """Read a completed sheet back. `store`, if given, is an
    `exposure_select.store.Store` that receives one audit event per scored
    cell in every confirmed row — `record_score_change` sorts each into
    score / confirm / override, the same three-way split the web path
    produces (invariant 10)."""
    by_id = {a.id: a for a in apps}
    # Route each column by which INSTRUMENT it belongs to, from the rubric.
    # Deciding by "is this key already in app.directions" silently sent every
    # direction score into quality, because Tier 0 leaves directions empty.
    dest = {k: "directions" for k in rubric.direction_keys}
    dest.update({k: "quality" for k in rubric.quality_keys})

    for row in csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines()):
        app = by_id.get((row.get("id") or "").strip())
        if not app:
            continue
        reviewed_flag = (row.get("reviewed") or "").strip().lower() in REVIEWED_TRUTHY
        changed, seen = [], []
        for k, where in dest.items():
            raw = (row.get(k) or "").strip()
            if not raw:
                continue
            try:
                new_v = float(raw)
            except ValueError:
                app.notes.append(f"review sheet: could not read {k}={raw!r}")
                continue
            target = app.directions if where == "directions" else app.quality
            prev = target.get(k)
            seen.append((k, prev, new_v))
            if prev is None or abs(new_v - prev) > 1e-9:
                changed.append((k, prev, new_v))
            target[k] = new_v

        # Confirmation is an explicit review EVENT, not a disagreement. Moving
        # a score is unambiguous evidence someone looked (`changed`); agreeing
        # with every proposed value has to be signalled some other way, since
        # an untouched cell and a deliberately-reconfirmed one are otherwise
        # byte-identical — that is what `reviewed` is for. Neither condition
        # is satisfied by merely generating or re-opening the sheet.
        confirmed = reviewed_flag or bool(changed)
        if confirmed:
            app.score_source = "human"
            if changed:
                app.signals["overrides"] = [{"item": k, "from": o, "to": n}
                                            for k, o, n in changed]
            if store is not None:
                for k, prev, new_v in seen:
                    # `prev` is what write_review_sheet prefilled — the
                    # proposal the reviewer saw — so it doubles as `proposed`.
                    store.record_score_change(app.id, k, prev, prev, new_v, reviewer_id)
    return apps


def disagreement_report(apps: list[Applicant]) -> dict[str, dict]:
    """Per rubric item: how often and how far the human moved the model.
    High-disagreement items have badly written anchors — fix those first."""
    agg: dict[str, list[float]] = {}
    for a in apps:
        for ov in a.signals.get("overrides", []):
            if ov["from"] is not None:
                agg.setdefault(ov["item"], []).append(abs(ov["to"] - ov["from"]))
    n = sum(1 for a in apps if a.score_source == "human") or 1
    return {k: {"override_rate_pct": round(100 * len(v) / n, 1),
                "mean_abs_delta": round(sum(v) / len(v), 2)}
            for k, v in sorted(agg.items(), key=lambda kv: -len(kv[1]))}
