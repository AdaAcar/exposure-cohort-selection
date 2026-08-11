"""Rubric loading, quality aggregation, and the scored-applicant model."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MAX_SCORE = 4.0


@dataclass
class Rubric:
    directions: dict
    quality: dict
    policy: dict
    direction_scale: dict
    triage: dict = field(default_factory=dict)
    decision_stability: dict = field(default_factory=dict)
    specification_sensitivity: dict = field(default_factory=dict)
    research: dict = field(default_factory=dict)
    robustness: dict = field(default_factory=dict)   # legacy, see _migrate_robustness
    # Computed reviewer-noise calibration (reliability.calibrate_noise_model),
    # NOT loaded from rubric.yaml — load_rubric never sets this, so a fresh
    # rubric is always the asserted noise model. It is a versioned artefact a
    # caller (Pipeline.calibrate) attaches explicitly once dual-review data
    # exist; see decision_stability's module docs for why it stays separate
    # from the operator's rubric.yaml.
    calibration: dict = field(default_factory=dict)

    @property
    def direction_keys(self) -> list[str]:
        return list(self.directions.keys())

    @property
    def quality_keys(self) -> list[str]:
        return list(self.quality.keys())

    def quality_scalar(self, scores: dict) -> float:
        """Weighted geometric mean by default.

        An arithmetic mean is fully compensatory: strong velocity and
        reciprocity buy off weak verifiability, which contradicts the premise
        that unverified evidence undermines everything else. The geometric
        mean makes a near-zero in any single item hard to compensate away —
        the same reasoning that moved the UN Human Development Index off an
        arithmetic mean in 2010. `eps` keeps a scored 0 finite rather than
        annihilating the applicant outright; the gates handle true zeros.
        """
        w = self.policy["quality_weights"]
        total = sum(w.values()) or 1.0
        if self.policy.get("quality_aggregation", "geometric") == "arithmetic":
            return sum(w[k] * float(scores.get(k, 0) or 0) for k in w) / total

        eps = 0.25
        acc = 0.0
        for k, wk in w.items():
            v = float(scores.get(k, 0) or 0)
            acc += (wk / total) * np.log((v + eps) / (MAX_SCORE + eps))
        return float(MAX_SCORE * np.exp(acc))

    def unscored(self, scores: dict) -> list[str]:
        return [k for k in self.quality_keys if scores.get(k) is None]

    def passes_gates(self, scores: dict, human_confirmed: bool = True) -> tuple[bool, str]:
        """Stage B qualification. Note what is NOT here: evidence accessibility.
        Whether someone's work is publicly inspectable is a fact about their
        employer, and gating on it excludes every applicant under an NDA."""
        g = self.policy["gates"]
        if self.unscored(scores):
            return False, "unscored: " + ", ".join(self.unscored(scores))
        if (scores.get("claim_credibility") or 0) < g["min_claim_credibility"]:
            return False, "claim credibility below floor"
        if (scores.get("agency") or 0) < g["min_agency"]:
            return False, "builder agency below floor"
        if self.quality_scalar(scores) < g["min_quality"]:
            return False, "quality below floor"
        if g.get("require_human_confirmation") and not human_confirmed:
            return False, "not yet human-confirmed"
        return True, ""

    def prompt_block(self) -> str:
        out = ["## DIRECTION ITEMS",
               "These measure how a person's capability is ALLOCATED, not how much",
               "they have achieved. Never let scale, revenue, funding or prestige",
               "raise a direction score — that is what the quality items are for.",
               "", "Scale, identical for every direction item:"]
        for lvl in sorted(self.direction_scale):
            out.append(f"  {lvl} = {self.direction_scale[lvl]}")
        for key, spec in self.directions.items():
            out.append(f"\n### {key} — {spec['label']}")
            out.append(f"Question: {spec['question']}")
            out.append(f"Looks like: {spec['looks_like']}")
        out.append("\n## QUALITY ITEMS\nAchievement belongs here and nowhere else.")
        for key, spec in self.quality.items():
            out.append(f"\n### {key} — {spec['label']}")
            out.append(f"Question: {spec['question']}")
            for lvl in sorted(spec["anchors"]):
                out.append(f"  {lvl} = {spec['anchors'][lvl]}")
        return "\n".join(out)


import numpy as np  # noqa: E402  (used inside Rubric.quality_scalar)


def _migrate_robustness(legacy: dict) -> dict:
    """Translate the pre-split `robustness:` block into `decision_stability:`.

    The old block configured one analysis that mixed measurement uncertainty
    with model-family ablations. Only the keys that still mean something after
    the split carry over; `bandwidth_multipliers` and `codings` do not, because
    those axes are now a NAMED, deterministic specification registry rather
    than something sampled per run (see sensitivity.SPECIFICATIONS).

    Supported for one release so an operator's edited threshold is not lost in
    silence. Warned about, because the numbers it produces are not comparable
    with the numbers the old block produced.
    """
    mapping = {"n_runs": "n_draws", "score_jitter": "direction_score_sd",
               "robust_admit": "stable_admit", "near_miss_floor": "contested_floor"}
    out = {mapping[k]: v for k, v in legacy.items() if k in mapping}
    dropped = [k for k in legacy if k not in mapping]
    warnings.warn(
        "rubric.yaml still uses the pre-split `robustness:` block. Carrying "
        f"{sorted(out)} over to `decision_stability:`"
        + (f"; ignoring {sorted(dropped)}, which the specification registry now "
           "owns" if dropped else "")
        + ". Split it into `decision_stability:` and `specification_sensitivity:` "
          "— support for the old key will be removed in the next release.",
        DeprecationWarning, stacklevel=3)
    return out


def load_rubric(path: str | Path = "rubric.yaml") -> Rubric:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    legacy = data.get("robustness", {}) or {}
    stability = data.get("decision_stability", {}) or {}
    if legacy and not stability:
        stability = _migrate_robustness(legacy)
    return Rubric(data["directions"], data["quality"], data["policy"],
                  data.get("direction_scale", {}), data.get("triage", {}),
                  stability, data.get("specification_sensitivity", {}) or {},
                  data.get("research", {}), legacy)


@dataclass
class Applicant:
    id: str
    name: str = ""
    city: str = ""
    github: str = ""
    website: str = ""
    linkedin: str = ""
    product_urls: list[str] = field(default_factory=list)
    text: str = ""
    raw: dict = field(default_factory=dict)

    signals: dict = field(default_factory=dict)
    artifacts: list[dict] = field(default_factory=list)
    evidence_spans: list[dict] = field(default_factory=list)
    evidence: list = field(default_factory=list)      # EvidenceSpan: text + provenance
    attachments: list[dict] = field(default_factory=list)  # uploaded document summaries
    claims: list = field(default_factory=list)
    stage: str = "intake"            # intake | triage | qualification | qualified | cohort
    triage_state: str = ""
    directions: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    score_source: str = "none"       # auto | llm | human
    notes: list[str] = field(default_factory=list)
    flagged: bool = False            # reviewer marked: uncertain / needs deeper review

    @property
    def verified_artifacts(self) -> list[dict]:
        return [a for a in self.artifacts if a.get("ok")]

    @property
    def modalities(self) -> set[str]:
        return {a["modality"] for a in self.verified_artifacts if a.get("modality")}
