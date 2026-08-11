"""Versioning and audit.

Two rules:

1. **Nothing is overwritten.** Every score change appends a record. A rubric
   that changes from [0,1,2,3,4] to [0,0.8,1.7,2.9,4] silently invalidates
   every comparison against decisions made under the old one — unless you can
   tell which was which. This is the file that lets you tell.

2. **Disagreement is data, not a lost edit.** "Proposed 3, reviewer changed to
   2 because project ownership was unclear, second reviewer restored 3" is the
   raw material for both rubric calibration and reliability estimates. Storing
   only the final 3 throws that away.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1


@dataclass
class Versions:
    rubric_version: int = 2
    model_version: str = "none"
    evidence_version: str = "v1-multi-source"
    geometry_version: str = "v4"
    triage_version: str = "v1"
    # "none" until Pipeline.calibrate() succeeds; then a timestamp, so a
    # cohort computed under one calibration is distinguishable in the audit
    # log from one computed under an earlier or later one, or under none.
    calibration_version: str = "none"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AuditEvent:
    applicant_id: str
    action: str                      # propose | override | confirm | lock | exclude | stage
    item: str = ""
    previous: object = None
    proposed: object = None
    final: object = None
    reason: str = ""
    reviewer_id: str = "unknown"
    versions: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.timestamp))
        return d


class Store:
    """Append-only JSONL audit log plus a snapshot of current state."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.root / "audit.jsonl"
        self.state_path = self.root / "state.json"
        self.versions = Versions()

    def record(self, event: AuditEvent) -> AuditEvent:
        event.versions = event.versions or self.versions.to_dict()
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict(), default=str) + "\n")
        return event

    def record_score_change(self, applicant_id, item, previous, proposed, final,
                            reviewer_id="unknown", reason=""):
        # An override is a reviewer disagreeing with the PROPOSAL. Comparing
        # against `previous` marks the very first score as an override, which
        # inflates the rate and hides the signal it exists to carry.
        # Three distinct things, and conflating them makes the override rate
        # meaningless: confirming a proposal, overriding one, and scoring an
        # item the machine deliberately refused to propose (agency, reciprocity).
        if proposed is None:
            action = "score"
        else:
            action = "confirm" if abs(float(proposed) - float(final)) < 1e-9 else "override"
        return self.record(AuditEvent(applicant_id, action, item, previous, proposed,
                                      final, reason, reviewer_id))

    def history(self, applicant_id: str | None = None) -> list[dict]:
        if not self.audit_path.exists():
            return []
        rows = [json.loads(l) for l in self.audit_path.read_text(
            encoding="utf-8").splitlines() if l.strip()]
        return [r for r in rows if applicant_id is None
                or r["applicant_id"] == applicant_id]

    def override_rate(self) -> dict:
        # "score" events are excluded: there was no proposal to override.
        rows = [r for r in self.history() if r["action"] in ("confirm", "override")]
        if not rows:
            return {"n": 0, "override_rate": None}
        ov = [r for r in rows if r["action"] == "override"]
        by_item: dict = {}
        for r in rows:
            d = by_item.setdefault(r["item"], {"n": 0, "overrides": 0, "abs_delta": []})
            d["n"] += 1
            if r["action"] == "override":
                d["overrides"] += 1
                try:
                    d["abs_delta"].append(abs(float(r["final"]) - float(r["proposed"])))
                except (TypeError, ValueError):
                    pass
        return {
            "n": len(rows), "override_rate": round(len(ov) / len(rows), 3),
            "by_item": {k: {"override_rate": round(v["overrides"] / v["n"], 3),
                            "mean_abs_delta": round(sum(v["abs_delta"]) / len(v["abs_delta"]), 2)
                            if v["abs_delta"] else None, "n": v["n"]}
                        for k, v in sorted(by_item.items(),
                                           key=lambda kv: -kv[1]["overrides"])},
            "note": ("Items with the highest override rate have the worst anchors. "
                     "Fix those before touching anything else."),
        }

    def snapshot(self, payload: dict) -> Path:
        payload = {"schema_version": SCHEMA_VERSION,
                   "versions": self.versions.to_dict(),
                   "saved_at": time.time(), **payload}
        self.state_path.write_text(json.dumps(payload, indent=2, default=str),
                                   encoding="utf-8")
        return self.state_path

    def load(self) -> dict:
        if not self.state_path.exists():
            return {}
        return json.loads(self.state_path.read_text(encoding="utf-8"))
