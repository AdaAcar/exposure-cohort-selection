"""Local web interface for the Exposure Batch Review Copilot.

    python serve.py            then open http://127.0.0.1:8000

Standard library only — no Flask, no npm, no build step. The people who run
this are reviewers, and every extra dependency is another way for it to fail to
start on their machine.

Binds to 127.0.0.1 by design: applicant data never leaves the machine, and
there is nothing to authenticate against. Do not expose it publicly.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _bootstrap import ensure_importable  # noqa: E402

ensure_importable(HERE)

from exposure_select.evidence import DOCUMENT_TYPES, suggest_mappings  # noqa: E402
from exposure_select.ingest import applicant_index  # noqa: E402
from exposure_select.interactions import Interaction, InteractionLog  # noqa: E402
from exposure_select.pipeline import Pipeline, queues, scaling_projection  # noqa: E402
from exposure_select.reliability import reliability_report  # noqa: E402
from exposure_select.rubric import load_rubric  # noqa: E402
from exposure_select.triage import recall_check  # noqa: E402

STATE: dict = {"pipe": None, "rubric": None, "stage_c": None,
               "human_cohort": [], "locked": [], "excluded": []}
LOCK = threading.Lock()


def _rubric():
    if STATE["rubric"] is None:
        STATE["rubric"] = load_rubric(HERE / "rubric.yaml")
    return STATE["rubric"]


def _pipe() -> Pipeline:
    p = STATE["pipe"]
    if p is None:
        raise ValueError("load applications first")
    return p


# ---------------------------------------------------------------------------

def api_config(_):
    r = _rubric()
    return {
        "directions": [{"key": k, "label": v["label"], "question": v["question"],
                        "looks_like": v["looks_like"]} for k, v in r.directions.items()],
        "direction_scale": {str(k): v for k, v in r.direction_scale.items()},
        "quality": [{"key": k, "label": v["label"], "question": v["question"],
                     "anchors": {str(a): b for a, b in v["anchors"].items()}}
                    for k, v in r.quality.items()],
        "batch_size": r.policy.get("batch_size", 25),
        "gates": r.policy.get("gates", {}),
        "triage": {k: r.triage.get(k) for k in ("t_high", "t_low",
                                                "review_budget_min",
                                                "review_budget_coef",
                                                "review_budget_exponent")},
        "scaling": scaling_projection(r.triage, sizes=(150, 500, 1500, 5000, 15000)),
        "queues": list(queues([]).keys()),
        "document_types": list(DOCUMENT_TYPES),
        "research_enabled": bool((r.research or {}).get("enabled")),
    }


def api_document_mapping(payload):
    """Read-only preview for the document-mapping step: given the CSV a
    reviewer is about to load and the filenames of the PDFs they picked,
    suggest which applicant and document type each one looks like — without
    ingesting anything. The reviewer confirms or overrides both in the UI
    before /api/load ever sees these files."""
    index = applicant_index(payload.get("csv") or "")
    pairs = [(a["id"], a["name"]) for a in index]
    return {"applicants": index,
            "suggestions": suggest_mappings(pairs, payload.get("filenames") or [])}


def api_load(payload):
    r = _rubric()
    p = Pipeline(r, out_dir=str(HERE / "out"), offline=bool(payload.get("offline")))
    with LOCK:
        STATE.update(pipe=p, stage_c=None, human_cohort=[], locked=[], excluded=[])
    load_result = p.load(payload["csv"], is_text=True, documents=payload.get("documents"))
    funnel = p.stage_a()
    prop = p.stage_b_propose()
    return {"funnel": funnel, "stage_b": {k: v for k, v in prop.items()
                                          if k != "dual_review"},
            "dual_review": prop["dual_review"],
            "modality_balance": p.balance,
            "modality_biased": [m for m, b in p.balance.items() if b["biased"]],
            "documents": load_result["documents"],
            "dashboard": p.dashboard(), "table": p.table(),
            "queues": {k: len(v) for k, v in queues(p.table()).items()},
            "timings": p.timings}


def api_applicant(payload):
    p = _pipe()
    a = next((x for x in p.apps if x.id == payload["id"]), None)
    if a is None:
        raise ValueError("no such applicant")
    return {"id": a.id, "name": a.name, "city": a.city, "stage": a.stage,
            "triage": a.signals.get("triage"),
            "research_pack": a.signals.get("research_pack"),
            "proposals": a.signals.get("proposals", []),
            "directions": {k: a.directions.get(k) for k in _rubric().direction_keys},
            "quality": {k: a.quality.get(k) for k in _rubric().quality_keys},
            "text": (a.text or "")[:6000],
            "flagged": a.flagged,
            "qualification": p.applicant_status(a),
            "history": p.store.history(a.id)[-25:]}


def api_score(payload):
    p = _pipe()
    out = p.apply_scores(payload["rows"], payload.get("reviewer_id", "reviewer"))
    qual = p.stage_b_qualify()
    by_id = {a.id: a for a in p.apps}
    applicant_status = {row["id"]: p.applicant_status(by_id[row["id"]])
                        for row in payload["rows"] if row.get("id") in by_id}
    return {**out, **qual, "applicant_status": applicant_status, "table": p.table(),
            "queues": {k: len(v) for k, v in queues(p.table()).items()},
            "dashboard": p.dashboard()}


def api_flag(payload):
    p = _pipe()
    a = next((x for x in p.apps if x.id == payload["id"]), None)
    if a is None:
        raise ValueError("no such applicant")
    out = p.set_flag(a, bool(payload.get("flagged")),
                     payload.get("reviewer_id", "reviewer"), payload.get("reason", ""))
    return {**out, "table": p.table(),
            "queues": {k: len(v) for k, v in queues(p.table()).items()}}


def api_queue(payload):
    p = _pipe()
    rows = p.table()
    ids = queues(rows).get(payload["queue"], [])
    index = {r["id"]: r for r in rows}
    return {"queue": payload["queue"], "n": len(ids),
            "rows": [index[i] for i in ids[:400]]}


def api_compose(payload):
    p = _pipe()
    with LOCK:
        STATE["locked"] = payload.get("locked", STATE["locked"])
        STATE["excluded"] = payload.get("excluded", STATE["excluded"])
        STATE["human_cohort"] = payload.get("human_cohort", STATE["human_cohort"])
    # n_draws is the number of NOISE draws for decision stability. It has no
    # effect on specification sensitivity, which is deterministic and runs a
    # fixed number of named specifications, nor on the recommendation itself.
    res = p.stage_c(k=int(payload.get("k") or _rubric().policy.get("batch_size", 25)),
                    locked=STATE["locked"], excluded=STATE["excluded"],
                    human=STATE["human_cohort"] or None,
                    n_draws=payload.get("n_draws"))
    STATE["stage_c"] = res
    res["dashboard"] = p.dashboard()
    return res


def api_dashboard(_):
    p = _pipe()
    return {"dashboard": p.dashboard(), "table": p.table(),
            "queues": {k: len(v) for k, v in queues(p.table()).items()},
            "funnel": p.funnel}


def api_recall(payload):
    p = _pipe()
    return recall_check(p.triage, set(payload.get("known_good", [])))


def api_reliability(payload):
    p = _pipe()
    paths = []
    for i, content in enumerate(payload["sheets"]):
        f = Path(p.out) / f"_rater{i + 1}.csv"
        f.write_text(content, encoding="utf-8")
        paths.append(str(f))
    if len(paths) < 2:
        raise ValueError("upload at least two completed review sheets")
    return reliability_report(paths, _rubric())


def api_calibrate(payload):
    """Estimate the Stage-C decision-stability noise model from independent
    dual-review sheets. `attested_independent` defaults False and must be set
    explicitly by the caller — the UI's attestation checkbox is default-off
    for the same reason: blindness of the second rating cannot be inferred
    from the sheets themselves, so it is never assumed on the operator's
    behalf. Falls back explicitly to `provenance: "asserted"` with a named
    reason when the sufficiency gates are not met; never raises on
    insufficient or malformed input."""
    p = _pipe()
    paths = []
    for i, content in enumerate(payload["sheets"]):
        f = Path(p.out) / f"_calibration_rater{i + 1}.csv"
        f.write_text(content, encoding="utf-8")
        paths.append(str(f))
    return p.calibrate(paths,
                       attested_independent=bool(payload.get("attested_independent")),
                       sampling=payload.get("sampling", "unknown"))


def api_interaction(payload):
    log = InteractionLog(_pipe().out)
    log.record(Interaction(payload["member_a"], payload["member_b"],
                           batch=payload.get("batch", ""),
                           assigned_by=payload.get("assigned_by", "curated"),
                           outcomes=payload.get("outcomes", {})))
    return {**log.readiness(),
            "used_in_selection": InteractionLog.USED_IN_SELECTION}


def api_audit(payload):
    p = _pipe()
    return {"events": p.store.history(payload.get("id"))[-200:],
            "override": p.store.override_rate(),
            "versions": p.store.versions.to_dict()}


ROUTES = {
    "/api/config": api_config, "/api/load": api_load, "/api/applicant": api_applicant,
    "/api/score": api_score, "/api/queue": api_queue, "/api/compose": api_compose,
    "/api/dashboard": api_dashboard, "/api/recall": api_recall,
    "/api/reliability": api_reliability, "/api/interaction": api_interaction,
    "/api/audit": api_audit, "/api/flag": api_flag,
    "/api/document_mapping": api_document_mapping,
    "/api/calibrate": api_calibrate,
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, (HERE / "web" / "index.html").read_bytes(),
                              "text/html; charset=utf-8")
        if path.startswith("/download/") and STATE["pipe"]:
            f = Path(STATE["pipe"].out) / Path(path[len("/download/"):]).name
            if f.is_file():
                ctype = {"html": "text/html", "json": "application/json",
                         "jsonl": "application/json"}.get(f.suffix.lstrip("."), "text/csv")
                return self._send(200, f.read_bytes(), f"{ctype}; charset=utf-8")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        fn = ROUTES.get(self.path.split("?")[0])
        if fn is None:
            return self._send(404, b'{"error":"no such endpoint"}', "application/json")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            self._send(200, json.dumps(fn(payload), default=str).encode(),
                       "application/json")
        except Exception as exc:
            buf = io.StringIO()
            traceback.print_exc(file=buf)
            print(buf.getvalue(), file=sys.stderr)
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")


def main(port: int = 8000, open_browser: bool = True) -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Exposure Batch Review Copilot — {url}\n"
          f"Data stays on this machine. Ctrl-C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8000))
