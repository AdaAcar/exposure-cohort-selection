"""Local web interface.

    python serve.py            then open http://127.0.0.1:8000

Standard library only — no Flask, no build step, no npm. The people who need
to run this are reviewers, not engineers, and every extra dependency is another
way for it to not start on their machine.

It binds to 127.0.0.1 by design: applicant data never leaves the machine, and
there is no authentication because there is nothing to authenticate against.
Do not put this on a public interface.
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

import numpy as np  # noqa: E402

from exposure_select.ablation import (  # noqa: E402
    analyse_blind_preferences, blind_comparison_sheet, soft_norm_ablation)
from exposure_select.enrich import enrich  # noqa: E402
from exposure_select.ingest import load_applications  # noqa: E402
from exposure_select.measurement import (  # noqa: E402
    coding_sensitivity, coordinate_contributions)
from exposure_select.reliability import reliability_report  # noqa: E402
from exposure_select.report import build_report  # noqa: E402
from exposure_select.rubric import load_rubric  # noqa: E402
from exposure_select.rubric_score import (  # noqa: E402
    disagreement_report, score_with_model, write_review_sheet)
from exposure_select.select import faultline_strength, select_batch  # noqa: E402
from exposure_select.tier0 import modality_balance_report, run_tier0  # noqa: E402

STATE: dict = {"applicants": [], "rejected": [], "balance": {}, "rubric": None,
               "out": HERE / "out"}
LOCK = threading.Lock()


# ---------------------------------------------------------------------------

def _rubric():
    if STATE["rubric"] is None:
        STATE["rubric"] = load_rubric(HERE / "rubric.yaml")
    return STATE["rubric"]


def _applicant_payload(a, rubric):
    return {
        "id": a.id, "name": a.name, "city": a.city,
        "directions": {k: a.directions.get(k) for k in rubric.direction_keys},
        "quality": {k: a.quality.get(k) for k in rubric.quality_keys},
        "evidence": [{"url": x["url"], "modality": x.get("modality"),
                      "title": (x.get("title") or "")[:90]}
                     for x in a.verified_artifacts[:6]],
        "dead_links": sum(1 for x in a.artifacts if not x.get("ok")),
        "spans": [{"quote": s["quote"], "context": s["context"][:220],
                   "negated": s["negated"], "third_party": s["third_party"]}
                  for s in a.evidence_spans[:8]],
        "source": a.score_source,
        "text": (a.text or "")[:4000],
    }


def _vectors(apps, rubric):
    X = np.array([[float(a.directions.get(k) or 0.0) for k in rubric.direction_keys]
                  for a in apps], dtype=float)
    q = np.array([rubric.quality_scalar(a.quality) for a in apps], dtype=float)
    return X, q


def _scored(rubric):
    return [a for a in STATE["applicants"]
            if a.directions and any(v for v in a.directions.values() if v)]


def _qualified(rubric):
    return [a for a in _scored(rubric)
            if rubric.passes_gates(a.quality, bool(a.verified_artifacts))[0]]


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def api_rubric(_):
    r = _rubric()
    return {
        "directions": [{"key": k, "label": v["label"], "question": v["question"],
                        "looks_like": v["looks_like"]} for k, v in r.directions.items()],
        "direction_scale": {str(k): v for k, v in r.direction_scale.items()},
        "quality": [{"key": k, "label": v["label"], "question": v["question"],
                     "anchors": {str(a): b for a, b in v["anchors"].items()}}
                    for k, v in r.quality.items()],
        "batch_size": r.policy.get("batch_size", 25),
        "coding": r.policy.get("coding", "linear"),
    }


def api_upload(payload):
    r = _rubric()
    tmp = STATE["out"] / "_upload.csv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(payload["csv"], encoding="utf-8")

    apps = load_applications(tmp)
    if not apps:
        raise ValueError("no rows found — is the first line a header?")
    apps = enrich(apps, cache_path=str(STATE["out"] / ".enrich_cache.json"),
                  offline=bool(payload.get("offline")))
    kept, rejected = run_tier0(apps, r)

    with LOCK:
        STATE["applicants"] = kept
        STATE["rejected"] = rejected
        STATE["balance"] = modality_balance_report(apps, kept)

    return {
        "n_uploaded": len(apps), "n_passed": len(kept), "n_rejected": len(rejected),
        "rejected": [{"id": a.id, "name": a.name, "why": a.notes[-1] if a.notes else ""}
                     for a in rejected],
        "flagged_claims": sum(a.signals.get("flagged_spans", 0) for a in apps),
        "balance": STATE["balance"],
        "biased": [m for m, b in STATE["balance"].items() if b["biased"]],
        "applicants": [_applicant_payload(a, r) for a in kept],
    }


def api_llm_score(payload):
    r = _rubric()
    key = (payload.get("api_key") or "").strip() or None
    apps = STATE["applicants"]
    if not apps:
        raise ValueError("upload applications first")
    score_with_model(apps, r, api_key=key)
    done = sum(1 for a in apps if a.score_source == "llm")
    return {"scored": done, "total": len(apps),
            "applicants": [_applicant_payload(a, r) for a in apps],
            "notes": [n for a in apps for n in a.notes if "tier1" in n][:3]}


def api_save_scores(payload):
    r = _rubric()
    by_id = {a.id: a for a in STATE["applicants"]}
    changed = 0
    for row in payload["scores"]:
        a = by_id.get(row["id"])
        if not a:
            continue
        for k, v in (row.get("directions") or {}).items():
            if k in r.directions and v not in (None, ""):
                a.directions[k] = float(v)
                changed += 1
        for k, v in (row.get("quality") or {}).items():
            if k in r.quality and v not in (None, ""):
                a.quality[k] = float(v)
        a.score_source = "human"
    return {"updated": changed, "scored_applicants": len(_scored(r))}


def api_select(payload):
    r = _rubric()
    k = int(payload.get("batch_size") or r.policy.get("batch_size", 25))
    pool = _qualified(r)
    if len(pool) < 2:
        raise ValueError(f"only {len(pool)} applicants are fully scored and past the "
                         f"gates — score more before composing a batch")

    X, q = _vectors(pool, r)
    group = np.array([r.direction_keys[int(np.argmax(row))] if row.max() > 0 else "none"
                      for row in X])
    sel, trace, meta = select_batch(
        X, q, k=min(k, len(pool)), sigma=r.policy.get("sigma"),
        shrinkage_alpha=r.policy.get("shrinkage_alpha"),
        soft_norm_c=r.policy.get("soft_norm_c"),
        include_intensity=r.policy.get("include_intensity", True),
        zero_scheme=r.policy.get("zero_replacement", "multiplicative"),
        zero_frac=r.policy.get("zero_frac", 0.5),
        coding=payload.get("coding") or r.policy.get("coding", "linear"),
        soft_normalise=bool(payload.get("soft_normalise", True)),
        group=group, quota=r.policy.get("quotas") or None)

    sel_apps = [pool[i] for i in sel]
    for t in trace:
        t["index_id"] = pool[t["index"]].id
    atyp, inten = meta.pop("atypicality"), meta.pop("intensity")
    topk = [pool[i] for i in np.argsort(-q)[:len(sel)]]
    fault = faultline_strength(X, sel)

    STATE["out"].mkdir(parents=True, exist_ok=True)
    build_report(sel_apps, trace, {**meta, "n_pool": len(pool)}, r, STATE["balance"],
                 disagreement_report(STATE["applicants"]), topk,
                 len(STATE["rejected"]), fault, STATE["out"] / "report.html")
    write_review_sheet(STATE["applicants"], r, STATE["out"] / "review.csv")

    picks = []
    for rank, (i, a) in enumerate(zip(sel, sel_apps), start=1):
        t = next((x for x in trace if x["index_id"] == a.id), {})
        tops = sorted(((kk, float(vv or 0)) for kk, vv in a.directions.items()),
                      key=lambda kv: -kv[1])[:3]
        picks.append({
            "rank": rank, "id": a.id, "name": a.name or a.id, "city": a.city,
            "q": round(float(q[i]), 3), "atypicality": round(float(atyp[i]), 2),
            "intensity": round(float(inten[i]), 2),
            "top_directions": [{"key": kk, "score": vv} for kk, vv in tops if vv > 0],
            "quality_term": round(t.get("quality_term", 0), 3),
            "novelty_term": round(t.get("novelty_term", 0), 3),
            "reason": ("strength" if t.get("novelty_term", 0) > -0.25
                       else f"covers {tops[0][0]}" if tops else "coverage"),
            "evidence": [x["url"] for x in a.verified_artifacts[:3]],
        })

    coverage = {kk: max((float(a.directions.get(kk) or 0) for a in sel_apps), default=0)
                for kk in r.direction_keys}
    return {
        "picks": picks, "n_pool": len(pool), "meta": meta, "faultline": fault,
        "coverage": coverage,
        "differs_from_topk": len(set(a.id for a in topk) - set(a.id for a in sel_apps)),
        "swapped_out": [{"name": a.name or a.id, "q": round(r.quality_scalar(a.quality), 3)}
                        for a in topk if a.id not in {x.id for x in sel_apps}],
    }


def api_sensitivity(payload):
    r = _rubric()
    pool = _qualified(r)
    if len(pool) < 5:
        raise ValueError("score more applicants first")
    X, q = _vectors(pool, r)
    k = int(payload.get("batch_size") or r.policy.get("batch_size", 25))
    k = min(k, len(pool))
    res = coding_sensitivity(X, [a.quality for a in pool], r, k=k)
    contrib = coordinate_contributions(X, q=q, k=k)
    res["selected_by_coding"] = {n: [pool[i].name or pool[i].id for i in v]
                                 for n, v in res["selected_by_coding"].items()}
    res["stable_core_names"] = [pool[i].name or pool[i].id for i in res["stable_core"]]
    res["intensity_picks_changed"] = contrib["picks_changed_by_intensity"]
    res["intensity_r2_on_ilr_block"] = contrib["intensity_r2_on_ilr_block"]
    res["k"] = k
    return res


def api_ablation(payload):
    r = _rubric()
    pool = _qualified(r)
    if len(pool) < 5:
        raise ValueError("score more applicants first")
    X, q = _vectors(pool, r)
    k = min(int(payload.get("batch_size") or r.policy.get("batch_size", 25)), len(pool))
    res = soft_norm_ablation(X, q, k=k)
    reviewers = [x.strip() for x in (payload.get("reviewers") or "").split(",") if x.strip()]
    if reviewers:
        out = blind_comparison_sheet(
            {"soft_normalised": res["soft_normalised"]["selected"],
             "raw_whitened": res["raw_whitened"]["selected"]},
            pool, r, STATE["out"], reviewers)
        res["blind"] = {"sheets": [Path(p).name for p in out["sheets"]],
                        "instructions": out["instructions"]}
    for v in ("soft_normalised", "raw_whitened"):
        res[v]["names"] = [pool[i].name or pool[i].id for i in res[v]["selected"]]
        res[v].pop("selected")
    res["k"] = k
    return res


def api_blind_result(payload):
    return analyse_blind_preferences(payload["responses"], STATE["out"] / "blind_key.json")


def api_reliability(payload):
    r = _rubric()
    paths = []
    for i, content in enumerate(payload["sheets"]):
        p = STATE["out"] / f"_rater{i + 1}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        paths.append(str(p))
    if len(paths) < 2:
        raise ValueError("upload at least two completed review sheets")
    return reliability_report(paths, r)


def api_export(_):
    r = _rubric()
    STATE["out"].mkdir(parents=True, exist_ok=True)
    write_review_sheet(STATE["applicants"], r, STATE["out"] / "review.csv")
    return {"files": [p.name for p in sorted(STATE["out"].glob("*"))
                      if p.is_file() and not p.name.startswith(("_", "."))]}


ROUTES = {
    "/api/rubric": api_rubric, "/api/upload": api_upload, "/api/llm": api_llm_score,
    "/api/scores": api_save_scores, "/api/select": api_select,
    "/api/sensitivity": api_sensitivity, "/api/ablation": api_ablation,
    "/api/blind": api_blind_result, "/api/reliability": api_reliability,
    "/api/export": api_export,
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
            html = (HERE / "web" / "index.html").read_bytes()
            return self._send(200, html, "text/html; charset=utf-8")
        if path.startswith("/download/"):
            f = STATE["out"] / Path(path[len("/download/"):]).name
            if f.is_file():
                ctype = ("text/html" if f.suffix == ".html" else
                         "application/json" if f.suffix == ".json" else "text/csv")
                return self._send(200, f.read_bytes(), f"{ctype}; charset=utf-8")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = self.path.split("?")[0]
        fn = ROUTES.get(path)
        if fn is None:
            return self._send(404, b'{"error":"no such endpoint"}', "application/json")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            body = json.dumps(fn(payload), default=str).encode()
            self._send(200, body, "application/json")
        except Exception as exc:                      # surface the real message
            buf = io.StringIO()
            traceback.print_exc(file=buf)
            print(buf.getvalue(), file=sys.stderr)
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")


def main(port: int = 8000, open_browser: bool = True) -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"exposure-select running at {url}\nData stays on this machine. Ctrl-C to stop.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8000))
