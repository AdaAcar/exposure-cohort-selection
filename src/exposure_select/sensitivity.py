"""Stage C — specification sensitivity.

    "How sensitive is the recommendation to alternative defensible modelling
     choices?"

This is the other half of what used to be one number. Its companion,
`robust.decision_stability`, asks how much the answer moves when the *inputs*
are noisy while the model is held fixed. This asks how much the answer moves
when the *model* changes while the inputs are held fixed. They are different
questions and the old code averaged them together.

WHY THIS IS NOT A PROBABILITY
-----------------------------
The old `robust_selection` drew a coding uniformly from four, switched the
intensity coordinate on with probability 0.75, and switched soft normalisation
on with probability 0.75. Averaging over those draws produces a number shaped
like a probability, and it is not one: it is an expectation under a prior over
model families that nobody chose, that appears in no rubric, and that has no
defence. 0.75 was not elicited from anyone. Reporting `P(in) = 0.42` when 0.42
is partly "the reviewers might have scored differently" and partly "we might
have used a different log-ratio coding" gives a reviewer no way to act: the
first is a reason to look harder at the applicant, the second is a reason to
look harder at the model.

So specification sensitivity is deterministic and enumerated. There are twelve
named specifications, each defensible, each run exactly once, and the output is
a COUNT:

    selected under 8 of 12 specifications

with the eight named. A count out of a stated denominator makes the reader
supply their own weighting, which is the honest division of labour — the tool
does not know how much to believe the threshold coding relative to the linear
one, and neither does anybody else.

EACH SPECIFICATION COMPUTES ITS OWN BANDWIDTH
---------------------------------------------
Non-negotiable, and the reason the old ablation arm was measuring nothing. The
median-heuristic bandwidth is a property of the coordinates, and every entry
below changes the coordinates. See geometry.median_bandwidth.

WHAT IS DELIBERATELY ABSENT
---------------------------
`zero_scheme="additive"`. It is not a defensible alternative: it breaks the
exact scale invariance that separates direction from quality (PROJECT.md §5.7),
and geometry.to_composition keeps it only so the distortion can be measured.
Listing it here would present a known defect as a modelling opinion.
"""

from __future__ import annotations

import numpy as np

from .measurement import apply_coding, jaccard
from .select import select_batch

# The reference specification IS select_batch's defaults, which is what
# pipeline.stage_c calls to produce the recommendation. If these ever diverge,
# the "reference" row below stops reproducing the recommended cohort and
# test_reference_specification_reproduces_the_recommendation fails, which is
# exactly the alarm that should ring.
REFERENCE_SPECIFICATION = {
    "coding": "linear",
    "include_intensity": True,
    "soft_normalise": True,
    "shrinkage": "analytic",
    "kernel": "rbf_median_heuristic",
    "zero_scheme": "multiplicative",
}

SPECIFICATIONS: list[dict] = [
    {"name": "reference", "axis": "reference", "changes": {},
     "rationale": "The specification the recommendation is computed under."},

    {"name": "coding:convex", "axis": "coding", "changes": {"coding": "convex"},
     "rationale": "Accelerating anchors: 'the defining thing' is much more than "
                  "four peripherals."},
    {"name": "coding:concave", "axis": "coding", "changes": {"coding": "concave"},
     "rationale": "Compressive anchors: anything present at all is already "
                  "substantial."},
    {"name": "coding:wide_zero", "axis": "coding", "changes": {"coding": "wide_zero"},
     "rationale": "A large gap between absent and present, near-equal steps above."},
    {"name": "coding:threshold", "axis": "coding", "changes": {"coding": "threshold"},
     "rationale": "Near-dichotomous: mostly 'do they do this at all'."},

    {"name": "intensity:off", "axis": "intensity",
     "changes": {"include_intensity": False},
     "rationale": "Treat the direction profile as a pure composition and let "
                  "closure discard total magnitude entirely."},

    {"name": "soft_norm:off", "axis": "soft_norm",
     "changes": {"soft_normalise": False},
     "rationale": "Raw whitened geometry. Exposure wants outliers, and soft "
                  "normalisation compresses exactly the applicants it wants."},

    {"name": "kernel:wide", "axis": "kernel", "changes": {"sigma_scale": 1.5},
     "rationale": "A wider kernel calls more applicants similar, so the "
                  "objective pays more for coverage."},
    {"name": "kernel:narrow", "axis": "kernel", "changes": {"sigma_scale": 0.6},
     "rationale": "A narrower kernel makes near-duplicates distinguishable, so "
                  "the objective pays less for coverage."},

    {"name": "shrinkage:none", "axis": "shrinkage", "changes": {"shrinkage_alpha": 0.0},
     "rationale": "Raw sample covariance. Defensible if you believe ~n rows "
                  "estimate the correlations well."},
    {"name": "shrinkage:full", "axis": "shrinkage", "changes": {"shrinkage_alpha": 1.0},
     "rationale": "Diagonal target: shrink every correlation away, on the view "
                  "that the off-diagonal structure is halo."},

    {"name": "lean:no_intensity_no_soft_norm", "axis": "combined",
     "changes": {"include_intensity": False, "soft_normalise": False},
     "rationale": "The leanest defensible geometry — both optional steps off at "
                  "once, since one-at-a-time changes can cancel."},
]

DEGENERATE_KERNEL = 0.01


def _cfg(rubric) -> dict:
    return getattr(rubric, "specification_sensitivity", {}) or {}


def _recode_quality(quality_items, rubric, coding) -> np.ndarray | None:
    """Recompute the quality scalar under an alternative ordinal coding.

    The geometric mean in `rubric.quality_scalar` assumes the anchors are
    cardinal in exactly the way the log-ratio geometry does. Changing the coding
    for the direction scores and leaving q on the reference coding is not a
    coherent specification — it is half of one, and it understates how much the
    coding matters. `measurement.coding_sensitivity` has always recoded both;
    the old robustness path recoded only X, and the two disagreed.
    """
    if quality_items is None:
        return None
    return np.array([
        rubric.quality_scalar({
            k: (float(apply_coding(np.array([[v]]), coding)[0, 0])
                if v is not None else None)
            for k, v in items.items()})
        for items in quality_items], dtype=float)


def specification_sensitivity(X, q, rubric, k: int = 25,
                              preselected=None, excluded=None,
                              quality_items: list[dict] | None = None,
                              reference_cohort: list[int] | None = None,
                              base_kwargs: dict | None = None) -> dict:
    """Run every named specification once and report who moves.

    quality_items: the per-applicant quality score dicts, so that a change of
    ordinal coding can be applied consistently to X and to q. Optional — when
    omitted, q is held at the reference coding and `quality_recoded` is False,
    which understates the coding axis and says so.

    Locks and exclusions are honoured under every specification. A reviewer's
    decision is not a modelling choice.
    """
    X = np.asarray(X, float)
    q = np.asarray(q, float)
    n = len(q)
    k = min(k, n)
    cfg = _cfg(rubric)
    base = dict(base_kwargs or {})

    scales = {"kernel:wide": float(cfg.get("kernel_wide", 1.5)),
              "kernel:narrow": float(cfg.get("kernel_narrow", 0.6))}

    cohorts: dict[str, list[int]] = {}
    degenerate: dict[str, str] = {}
    diagnostics: dict[str, dict] = {}

    for spec in SPECIFICATIONS:
        kw = dict(base)
        kw.update(spec["changes"])
        if spec["name"] in scales:
            kw["sigma_scale"] = scales[spec["name"]]
        coding = kw.get("coding", "linear")

        # Reference coding is the identity on q, so short-circuit rather than
        # round-trip it: the recommendation must be reproduced exactly, and
        # "exactly" should be true by construction, not by floating-point luck.
        q_spec = q
        if quality_items is not None and coding != REFERENCE_SPECIFICATION["coding"]:
            q_spec = _recode_quality(quality_items, rubric, coding)

        sel, _, meta = select_batch(X, q_spec, k=k, preselected=preselected,
                                    excluded=excluded, **kw)
        cohorts[spec["name"]] = sorted(int(i) for i in sel)
        diagnostics[spec["name"]] = {
            "sigma": round(float(meta["sigma"]), 4),
            "mean_offdiag_kernel": round(float(meta["mean_offdiag_kernel"]), 4),
            "n_coords": meta["n_coords"],
            "shrinkage_alpha": round(float(meta["shrinkage_alpha"]), 4),
            "logdet": round(float(meta["logdet"]), 3),
        }
        if meta["mean_offdiag_kernel"] < DEGENERATE_KERNEL:
            degenerate[spec["name"]] = (
                f"kernel is effectively the identity (mean off-diagonal "
                f"{meta['mean_offdiag_kernel']:.4f}) — under this specification the "
                f"objective has degenerated to ranking by quality, so its cohort is "
                f"not evidence about composition")

    reference = sorted(int(i) for i in (reference_cohort
                                        if reference_cohort is not None
                                        else cohorts["reference"]))
    ref_set = set(reference)
    m = len(SPECIFICATIONS)

    counts = np.zeros(n, dtype=int)
    selected_under: dict[int, list[str]] = {}
    for name, sel in cohorts.items():
        for i in sel:
            counts[i] += 1
            selected_under.setdefault(i, []).append(name)

    entries = {name: sorted(set(sel) - ref_set) for name, sel in cohorts.items()}
    exits = {name: sorted(ref_set - set(sel)) for name, sel in cohorts.items()}
    overlap = {name: round(jaccard(sel, reference), 3) for name, sel in cohorts.items()}

    by_axis: dict[str, list[float]] = {}
    for spec in SPECIFICATIONS:
        if spec["axis"] == "reference":
            continue
        by_axis.setdefault(spec["axis"], []).append(overlap[spec["name"]])
    axis_influence = sorted(
        ({"axis": a, "min_overlap_with_reference": round(min(v), 3),
          "mean_overlap_with_reference": round(float(np.mean(v)), 3),
          "n_specifications": len(v)} for a, v in by_axis.items()),
        key=lambda r: r["min_overlap_with_reference"])

    core = sorted(int(i) for i in np.flatnonzero(counts == m))
    contested = sorted(int(i) for i in np.flatnonzero((counts > 0) & (counts < m)))
    never = sorted(int(i) for i in np.flatnonzero(counts == 0))

    worst = min(overlap.values())
    verdict = (
        f"{len(core)} of {k} seats are held under all {m} specifications. "
        + ("No defensible specification moves the cohort much — the modelling "
           "choices are not doing the work here."
           if worst >= 0.8 else
           f"The most influential axis is {axis_influence[0]['axis']}, which at worst "
           f"leaves {worst:.2f} overlap with the recommendation. Read the entries and "
           f"exits for that axis before treating the recommended cohort as settled."))

    return {
        "analysis": "specification_sensitivity",
        "version": "v1",
        "question": ("How sensitive is the recommendation to alternative "
                     "defensible modelling choices?"),
        "is_probability": False,
        "reference_specification": dict(REFERENCE_SPECIFICATION),
        "reference": "reference",
        "reference_cohort": reference,
        "n_specifications": m,
        "specifications": [{"name": s["name"], "axis": s["axis"],
                            "changes": {kk: vv for kk, vv in s["changes"].items()},
                            "rationale": s["rationale"]} for s in SPECIFICATIONS],
        "cohorts": cohorts,
        "diagnostics": diagnostics,
        "selected_in": {int(i): int(c) for i, c in enumerate(counts)},
        "selected_under": {int(i): v for i, v in sorted(selected_under.items())},
        "specification_core": core,
        "specification_contested": contested,
        "never_selected": never,
        "entries": entries,
        "exits": exits,
        "overlap_with_reference": overlap,
        "axis_influence": axis_influence,
        "degenerate": degenerate,
        "quality_recoded": quality_items is not None,
        "quality_recoding_note": (
            "A change of ordinal coding is applied to the direction scores and to "
            "the quality scalar together." if quality_items is not None else
            "Quality items were not supplied, so q stayed on the reference coding "
            "while the direction geometry was recoded. This UNDERSTATES the coding "
            "axis — the geometric mean assumes the same cardinality the log-ratios "
            "do."),
        "verdict": verdict,
        "framing": (
            f"A count out of {m} named specifications, not a probability. There is "
            f"no defensible prior over model families to average with, so none is "
            f"applied: the specifications are listed and you weigh them."),
    }
