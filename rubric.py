"""Rubric loading, quality aggregation, and the scored-applicant model."""

from __future__ import annotations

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

    def passes_gates(self, scores: dict, has_verified_artifact: bool) -> tuple[bool, str]:
        g = self.policy["gates"]
        if (scores.get("evidence_verifiability") or 0) < g["min_evidence_verifiability"]:
            return False, "evidence below floor"
        if g.get("require_any_verified_artifact") and not has_verified_artifact:
            return False, "no verified artifact"
        if self.unscored(scores):
            return True, ""          # quality gate deferred until fully scored
        if self.quality_scalar(scores) < g["min_quality"]:
            return False, "quality below floor"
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


def load_rubric(path: str | Path = "rubric.yaml") -> Rubric:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Rubric(data["directions"], data["quality"], data["policy"],
                  data.get("direction_scale", {}))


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
    directions: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    score_source: str = "none"       # auto | llm | human
    notes: list[str] = field(default_factory=list)

    @property
    def verified_artifacts(self) -> list[dict]:
        return [a for a in self.artifacts if a.get("ok")]

    @property
    def modalities(self) -> set[str]:
        return {a["modality"] for a in self.verified_artifacts if a.get("modality")}
