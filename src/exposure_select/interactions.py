"""Member interaction outcomes — schema only.

WHY THIS EXISTS AND WHY IT DOES NOTHING
---------------------------------------
The defensible long-run asset here is not an applicant filter. It is a
longitudinal record of who was introduced to whom and what came of it. That
record has to start being collected before it can ever be used, and it cannot be
reconstructed later from memory.

But it must not touch selection yet, and this module deliberately exposes no
path by which it could. Historical pairings are confounded by the organiser's
own beliefs about who would get on: they introduced people they expected to
click, so any metric learned from that data recovers their priors and calls it
complementarity. `randomisation_plan` in metric.py is the fix, and it needs to
run for a cycle first.

Outcomes are stored RAW and separately. Collapsing them into a single
"productive interaction" score at write time bakes in a weighting nobody has
justified and destroys the ability to change it later. A hire and a customer
referral are not the same event and should not be added together on the way in.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

OUTCOME_FIELDS = [
    "introduction_offered", "introduction_accepted", "meeting_occurred",
    "response_latency_hours", "mutual_usefulness_a", "mutual_usefulness_b",
    "second_interaction", "repeated_contact", "collaboration_started",
    "hire", "investment", "customer_referral", "project_shipped",
    "revenue_outcome",
]


@dataclass
class Interaction:
    member_a: str
    member_b: str
    batch: str = ""
    assigned_by: str = "curated"          # curated | randomised | self_initiated
    outcomes: dict = field(default_factory=dict)
    recorded_at: float = field(default_factory=time.time)
    interaction_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["outcomes"] = {k: self.outcomes.get(k) for k in OUTCOME_FIELDS}
        return d


class InteractionLog:
    """Append-only. `assigned_by` is the field that matters most: without it
    you cannot tell later which pairings were randomised, and the whole causal
    argument collapses."""

    USED_IN_SELECTION = False            # asserted by a test, not just documented

    def __init__(self, root):
        self.path = Path(root) / "interactions.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, interaction: Interaction) -> Interaction:
        unknown = set(interaction.outcomes) - set(OUTCOME_FIELDS)
        if unknown:
            raise ValueError(f"unknown outcome fields: {sorted(unknown)}")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(interaction.to_dict(), default=str) + "\n")
        return interaction

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(
            encoding="utf-8").splitlines() if l.strip()]

    def readiness(self) -> dict:
        rows = self.all()
        rand = [r for r in rows if r.get("assigned_by") == "randomised"]
        with_outcome = [r for r in rows
                        if any(v is not None for v in (r.get("outcomes") or {}).values())]
        ready = len(rand) >= 150 and len(with_outcome) >= 300
        return {
            "n_interactions": len(rows), "n_randomised": len(rand),
            "n_with_outcomes": len(with_outcome),
            "ready_to_learn_a_metric": ready,
            "blocker": ("" if ready else
                        "Needs roughly 300 recorded outcomes including 150 randomised "
                        "pairings. Until then any learned metric recovers the "
                        "organiser's priors, not complementarity."),
        }
