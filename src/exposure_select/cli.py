"""Command line interface.

    exposure-select run applications.csv --stop-after-tier1 -o out/
    #  fill out/review.csv
    exposure-select run applications.csv --review out/review.csv -o out/

Stage boundaries are files on disk, so you can stop, edit the review sheet by
hand, and resume. Enrichment is cached by URL, so a re-run only fetches what
is new.

Tier 0 no longer invents direction scores (see tier0.py). That means a run
with neither a model nor a filled review sheet has no directions to compose a
batch from, and will stop after writing the sheet rather than fabricate them.

While the rubric sets `require_human_confirmation`, Tier 1 model scores are
proposals and nothing qualifies on them alone, so a run without a filled
review sheet stops at qualification rather than composing a batch nobody
reviewed.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .enrich import enrich
from .ingest import load_applications
from .report import build_report, write_json
from .rubric import load_rubric
from .rubric_score import (disagreement_report, read_review_sheet, score_with_model,
                           write_review_sheet)
from .geometry import scale_invariance_distortion
from .select import faultline_strength, select_batch
from .store import Store
from .tier0 import modality_balance_report, run_tier0


def _vectors(apps, rubric):
    X = np.array([[float(a.directions.get(k) or 0.0) for k in rubric.direction_keys]
                  for a in apps])
    q = np.array([rubric.quality_scalar(a.quality) for a in apps])
    return X, q


def _load_scored(review_path, rubric):
    """Rebuild scored applicants from a completed review sheet alone."""
    from .rubric import Applicant
    from .rubric_score import read_review_sheet
    import csv as _csv
    rows = list(_csv.DictReader(
        Path(review_path).read_text(encoding="utf-8-sig").splitlines()))
    apps = [Applicant(id=(r.get("id") or "").strip(), name=r.get("name", ""),
                      city=r.get("city", "")) for r in rows if (r.get("id") or "").strip()]
    read_review_sheet(apps, rubric, review_path)
    return [a for a in apps if a.directions and any(a.directions.values())]


def _analysis(args) -> int:
    import json as _json

    from .ablation import blind_comparison_sheet, soft_norm_ablation
    from .measurement import coding_sensitivity, coordinate_contributions
    from .reliability import reliability_report

    rubric = load_rubric(args.rubric)

    if args.cmd == "reliability":
        rep = reliability_report(args.sheets, rubric)
        print(f"compared {rep['n_applicants_compared']} applicants across "
              f"{len(args.sheets)} sheets\n")
        print(f"{'item':<26}{'alpha':>8}{'ICC(2,1)':>10}{'ICC(2,k)':>10}")
        for item, v in rep["per_item"].items():
            print(f"{item:<26}{v['alpha']:>8.3f}{v['icc_2_1']:>10.3f}{v['icc_2_k']:>10.3f}")
        print(f"\nleniency spread between raters: {rep['leniency_spread']}")
        for sheet, h in rep["halo"].items():
            print(f"halo {Path(sheet).name}: PC1 {h['pc1_variance_share']} — {h['verdict']}")
        print(f"\n{rep['verdict']}")
        return 0

    apps = _load_scored(args.review, rubric)
    if not apps:
        print("no scored applicants in that sheet", file=sys.stderr)
        return 2
    X = np.array([[float(a.directions.get(k) or 0.0) for k in rubric.direction_keys]
                  for a in apps])
    q = np.array([rubric.quality_scalar(a.quality) for a in apps])
    k = args.batch_size or rubric.policy.get("batch_size", 25)

    if args.cmd == "sensitivity":
        res = coding_sensitivity(X, [a.quality for a in apps], rubric, k=k)
        print("cohort overlap vs the linear coding:")
        for name, v in res["overlap_vs_reference"].items():
            print(f"  {name:<12} {v:.3f}")
        print(f"\nworst case {res['min_overlap']:.3f} · "
              f"{res['stable_core_size']}/{k} picked under every coding")
        print(f"\n{res['verdict']}")
        contrib = coordinate_contributions(X, q=q, k=k)
        print(f"\nintensity coordinate: {contrib['picks_changed_by_intensity']} of {k} "
              f"picks change when it is dropped "
              f"(R^2 on the ilr block {contrib['intensity_r2_on_ilr_block']})")
        return 0

    res = soft_norm_ablation(X, q, k=k)
    print(f"{'':<22}{'soft':>10}{'raw':>10}")
    for field in ("mean_q", "mean_atypicality", "max_atypicality",
                  "extreme_retention", "faultline", "direction_coverage"):
        a, b = res["soft_normalised"][field], res["raw_whitened"][field]
        print(f"{field:<22}{a:>10}{b:>10}")
    print(f"\noverlap {res['overlap']} · {res['picks_differing']} of {k} picks differ")
    print(res["note"])

    reviewers = [r.strip() for r in args.reviewers.split(",") if r.strip()]
    if reviewers:
        out = blind_comparison_sheet(
            {"soft_normalised": res["soft_normalised"]["selected"],
             "raw_whitened": res["raw_whitened"]["selected"]},
            apps, rubric, args.out, reviewers)
        print("\n" + out["instructions"])
        for s_ in out["sheets"]:
            print("  " + s_)
        print("  key (do not open early): " + out["key"])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "ablation.json").write_text(_json.dumps(res, indent=2, default=str))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="exposure-select")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline")
    r.add_argument("applications")
    r.add_argument("-o", "--out", default="out")
    r.add_argument("-k", "--batch-size", type=int, default=None)
    r.add_argument("--rubric", default="rubric.yaml")
    r.add_argument("--review", default=None, help="completed review sheet to read back")
    r.add_argument("--stop-after-tier1", action="store_true")
    r.add_argument("--offline", action="store_true", help="skip all network fetching")
    r.add_argument("--no-llm", action="store_true", help="skip Tier 1 model scoring")
    r.add_argument("--model", default="claude-sonnet-4-6")

    sub.add_parser("init", help="print a template applications CSV header")

    sen = sub.add_parser("sensitivity",
                         help="does the cohort survive a different anchor coding?")
    sen.add_argument("review", help="completed review sheet")
    sen.add_argument("--rubric", default="rubric.yaml")
    sen.add_argument("-k", "--batch-size", type=int, default=None)

    rel = sub.add_parser("reliability",
                         help="inter-rater agreement from two or more review sheets")
    rel.add_argument("sheets", nargs="+")
    rel.add_argument("--rubric", default="rubric.yaml")

    abl = sub.add_parser("ablation",
                         help="soft-normalised vs raw whitened, plus blind sheets")
    abl.add_argument("review")
    abl.add_argument("--rubric", default="rubric.yaml")
    abl.add_argument("-k", "--batch-size", type=int, default=None)
    abl.add_argument("-o", "--out", default="out")
    abl.add_argument("--reviewers", default="", help="comma-separated names")

    args = p.parse_args(argv)

    if args.cmd in ("sensitivity", "reliability", "ablation"):
        return _analysis(args)

    if args.cmd == "init":
        print("id,name,city,github,website,linkedin,product_urls,"
              "what_are_you_building,what_have_you_shipped,traction,"
              "what_will_you_give_the_group")
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = Store(out)
    rubric = load_rubric(args.rubric)
    k = args.batch_size or rubric.policy.get("batch_size", 25)

    apps = load_applications(args.applications)
    if not apps:
        print("no rows found", file=sys.stderr)
        return 1
    print(f"loaded {len(apps)} applications")

    apps = enrich(apps, github_token=os.environ.get("GITHUB_TOKEN"),
                  cache_path=str(out / ".enrich_cache.json"), offline=args.offline)
    print(f"enriched — {sum(a.signals.get('n_links_live', 0) for a in apps)} live artifacts")

    shortlist, rejected = run_tier0(apps, rubric)
    balance = modality_balance_report(apps, shortlist)
    flagged = sum(a.signals.get("flagged_spans", 0) for a in apps)
    print(f"tier 0 — {len(shortlist)} passed the evidence gate, {len(rejected)} filtered; "
          f"{flagged} quantitative claims flagged as negated or third-party")
    if any(b["biased"] for b in balance.values()):
        bad = [m for m, b in balance.items() if b["biased"]]
        print(f"  WARNING: gate may be modality-biased on {', '.join(bad)}")

    if not args.no_llm:
        shortlist = score_with_model(shortlist, rubric, model=args.model)
        print(f"tier 1 — {sum(1 for a in shortlist if a.score_source=='llm')} scored by model")

    if args.review:
        shortlist = read_review_sheet(shortlist, rubric, args.review, store=store)
        n_human = sum(1 for a in shortlist if a.score_source == "human")
        print(f"tier 2 — {n_human} human-confirmed"
              + ("  (no overrides found — check the sheet's id column)" if not n_human else ""))
        write_review_sheet(shortlist, rubric, out / "review_applied.csv")
    else:
        sheet = write_review_sheet(shortlist, rubric, out / "review.csv")
        if args.stop_after_tier1:
            print(f"\nreview sheet: {sheet}\nFill it in, then re-run with --review {sheet}")
            return 0

    scored = [a for a in shortlist if a.directions and any(v for v in a.directions.values())]
    if not scored:
        sheet = write_review_sheet(shortlist, rubric, out / "review.csv")
        print(f"\nNo direction scores available — Tier 0 does not produce them by design.\n"
              f"Fill {sheet} (or set ANTHROPIC_API_KEY and drop --no-llm), then re-run\n"
              f"with --review {sheet}.", file=sys.stderr)
        return 2

    # `human_confirmed` means a person confirmed THESE scores, which is exactly
    # `score_source == "human"` (what qualify.qualified_set checks on the web
    # path). It is not "the applicant has live links" — live links say nothing
    # about whether anybody read the application.
    qualified, deferred = [], []
    for a in scored:
        ok, why = rubric.passes_gates(a.quality, a.score_source == "human")
        if ok:
            qualified.append(a)
        else:
            deferred.append((a, why))

    if not qualified:
        counts = Counter(why for _, why in deferred)
        print("\nNothing qualified — composition runs only inside the qualified "
              "set, so there is nothing to compose.", file=sys.stderr)
        for why, n in counts.most_common():
            print(f"  {n} × {why}", file=sys.stderr)
        if counts.get("not yet human-confirmed"):
            sheet = (Path(args.review) if args.review
                     else write_review_sheet(shortlist, rubric, out / "review.csv"))
            print(f"\nModel scores are proposals, not confirmations, and the rubric "
                  f"sets\nrequire_human_confirmation: true. Fill {sheet} and re-run "
                  f"with\n--review {sheet}.", file=sys.stderr)
        return 2

    if len(qualified) <= k:
        print(f"  note: only {len(qualified)} qualified for {k} places — "
              f"composition has nothing to choose between.")

    X, q = _vectors(qualified, rubric)
    group = np.array([rubric.direction_keys[int(np.argmax(row))] if row.max() > 0 else "none"
                      for row in X])
    sel, trace, meta = select_batch(
        X, q, k=k, sigma=rubric.policy.get("sigma"),
        shrinkage_alpha=rubric.policy.get("shrinkage_alpha"),
        soft_norm_c=rubric.policy.get("soft_norm_c"),
        include_intensity=rubric.policy.get("include_intensity", True),
        zero_scheme=rubric.policy.get("zero_replacement", "multiplicative"),
        zero_frac=rubric.policy.get("zero_frac", 0.5),
        coding=rubric.policy.get("coding", "linear"),
        group=group, quota=rubric.policy.get("quotas") or None)

    sel_apps = [qualified[i] for i in sel]
    for t in trace:
        t["index_id"] = qualified[t["index"]].id
    topk = [qualified[i] for i in np.argsort(-q)[:k]]
    fault = faultline_strength(X, sel)
    atyp = meta.pop("atypicality")
    inten = meta.pop("intensity")
    distortion = scale_invariance_distortion(
        X, scheme=rubric.policy.get("zero_replacement", "multiplicative"),
        zero_frac=rubric.policy.get("zero_frac", 0.5))
    meta["scale_invariance_distortion"] = distortion

    build_report(sel_apps, trace, meta, rubric, balance, disagreement_report(shortlist),
                 topk, len(rejected), fault, out / "report.html")
    write_json({"selected": [{"id": a.id, "name": a.name,
                              "q": round(rubric.quality_scalar(a.quality), 3),
                              "directions": a.directions,
                              "atypicality": round(float(atyp[i]), 3),
                              "intensity": round(float(inten[i]), 3),
                              "evidence": [x["url"] for x in a.verified_artifacts]}
                             for i, a in zip(sel, sel_apps)],
                "trace": trace, "meta": meta, "faultline": fault,
                "modality_balance": balance}, out / "selection.json")

    print(f"\nselected {len(sel_apps)} of {len(qualified)} qualified")
    print(f"  {meta['n_coords']} coords · shrinkage alpha {meta['shrinkage_alpha']:.3f} · "
          f"sigma {meta['sigma']:.3f} · faultline {fault['fg']:.2f} "
          f"({fault['interpretation'].split('—')[0].strip()})")
    if distortion["median"] > 1e-9:
        print(f"  WARNING: direction scores are not scale-invariant "
              f"(median distortion {distortion['median']:.3f} = "
              f"{distortion['relative_to_typical_spread']:.0%} of typical spread). "
              f"Set zero_replacement: multiplicative.")
    print(f"  differs from ranking by quality alone on "
          f"{len(set(a.id for a in topk) - set(a.id for a in sel_apps))} picks")
    print(f"\n  {out/'report.html'}\n  {out/'selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
