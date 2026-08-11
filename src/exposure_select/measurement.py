"""Measurement-theoretic honesty for an ordinal rubric.

THE PROBLEM
-----------
The direction items are behaviourally anchored ordered categories:

    0 not part of how they work · 1 peripheral · 2 a real part ·
    3 a primary mode · 4 the defining thing

The compositional geometry reads them far more strongly than that. ilr operates
on log(x_a / x_b), so coding the anchors 0,1,2,3,4 asserts that "defining" is
exactly twice "a real part" in the same multiplicative sense that "a real part"
is twice "peripheral". The intensity coordinate log(sum_j x_ij) assumes the
same, and so does the weighted geometric mean used for q. Nothing in the
anchors establishes any of it.

This is a stronger assumption than the usual "parametric statistics on Likert
data" debate, which is largely settled in favour of robustness (Lord 1953;
Norman 2010; Carifio & Perla 2008, against Jamieson 2004). Those results
concern means and correlations under interval-like coding. Log-ratios need
more: a meaningful ratio scale with a true zero. Behavioural anchoring (Smith &
Kendall 1963) was designed to push rating scales toward interval properties and
helps, but the evidence that it achieves them is mixed (Jacobs, Kafry & Zedeck
1980), and interval is still weaker than ratio.

WHAT TO DO ABOUT IT
-------------------
Three options, in ascending cost:

1. Treat the coding as a working cardinal approximation, state it plainly, and
   MEASURE how much it matters. `coding_sensitivity` re-runs the whole
   selection under alternative monotone codings and reports how much the chosen
   cohort actually changes. If overlap is high, the cardinalisation is not doing
   the work and the assumption is operationally harmless. If it is low, you have
   learned that your cohort is an artifact of an arbitrary choice — which is
   worth knowing before anyone is admitted.

2. Calibrate the anchors empirically instead of assuming them. `calibrate_anchors`
   estimates cardinal spacing from reviewers' own paired comparisons of the
   anchor labels, in the tradition of Thurstone's (1927) law of comparative
   judgement and the magnitude-estimation work on verbal quantifiers (Cliff 1959;
   Bass, Cascio & O'Connor 1974). Cheap: it needs an hour from two or three
   reviewers, not new applicant data.

3. Replace single items with several indicators per dimension and estimate a
   latent continuous theta with a graded response model (Samejima 1969). This is
   the correct long-run answer and it is overkill for a first cohort.

Ship 1, offer 2, document 3. What is NOT acceptable is the v3 documentation,
which called the composition "structurally correct" without noticing that the
structure rested on an unexamined cardinalisation.
"""

from __future__ import annotations

import numpy as np

# All monotone increasing, all mapping level 0 to 0. Global scale is irrelevant:
# closure removes it from the composition, and centring removes it from the
# log-intensity coordinate, so only the SHAPE of each coding matters.
CODINGS: dict[str, list[float]] = {
    "linear": [0, 1, 2, 3, 4],
    # "defining" is much more than four peripherals — accelerating anchors
    "convex": [0, 1, 3, 6, 10],
    # anything present at all is already substantial — compressive anchors
    "concave": [0, 1, 1.8, 2.7, 4.0],
    # a large gap between absent and present, near-equal steps above
    "wide_zero": [0, 2, 3, 4, 5],
    # near-dichotomous: mostly "do they do this at all"
    "threshold": [0, 1, 1.3, 1.6, 2.0],
}


def apply_coding(X: np.ndarray, coding: str | list[float] | None = "linear",
                 max_level: int = 4) -> np.ndarray:
    """Map rubric levels through a monotone coding.

    Non-integer inputs (an averaged or interpolated score) are handled by
    linear interpolation between the coded anchor values.
    """
    if coding is None:
        return np.asarray(X, dtype=float)
    values = CODINGS[coding] if isinstance(coding, str) else list(coding)
    if len(values) != max_level + 1:
        raise ValueError(f"coding needs {max_level + 1} values, got {len(values)}")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("coding must be strictly increasing")
    X = np.clip(np.asarray(X, dtype=float), 0, max_level)
    return np.interp(X, np.arange(max_level + 1), values)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def coding_sensitivity(X: np.ndarray, quality_scores: list[dict], rubric,
                       k: int = 25, codings: list[str] | None = None,
                       reference: str = "linear", **select_kw) -> dict:
    """How much does the chosen cohort depend on the cardinalisation?

    Re-runs selection end to end under each coding, recoding BOTH the direction
    scores and the quality items — the geometric mean used for q assumes
    cardinality just as the log-ratios do, and leaving it fixed would understate
    the sensitivity.

    Read `min_overlap`: that is the worst-case share of the cohort that survives
    a defensible change of coding.
    """
    from .select import select_batch

    codings = codings or list(CODINGS)
    runs = {}
    for name in codings:
        # The coding goes INTO select_batch rather than being applied to X
        # first. Pre-coding and then letting select_batch apply its default
        # `linear` on top runs the scores through apply_coding twice, and the
        # second pass clips to [0, 4] — which silently truncated every coding
        # whose values exceed 4 (`convex` tops out at 10, `wide_zero` at 5), so
        # the two most aggressive codings were being measured as something
        # milder than themselves. The quality items still need coding here,
        # because select_batch never sees them.
        qc = np.array([rubric.quality_scalar(
            {kk: float(apply_coding(np.array([[vv]]), name)[0, 0])
             if vv is not None else None for kk, vv in qs.items()})
            for qs in quality_scores])
        sel, _, meta = select_batch(X, qc, k=k, coding=name, **select_kw)
        runs[name] = {"selected": sel, "mean_q": float(np.mean(qc[sel])),
                      "logdet": meta["logdet"]}

    ref = runs[reference]["selected"]
    overlaps = {n: jaccard(ref, r["selected"]) for n, r in runs.items() if n != reference}
    core = set.intersection(*[set(r["selected"]) for r in runs.values()])
    worst = min(overlaps.values()) if overlaps else 1.0

    verdict = (
        "the cardinalisation is not doing the work — the cohort is robust to it"
        if worst >= 0.8 else
        "moderate dependence: report the coding you used and check the swaps by hand"
        if worst >= 0.6 else
        "the cohort depends materially on an arbitrary coding choice. Calibrate the "
        "anchors (calibrate_anchors) before treating any single run as the answer.")

    return {
        "overlap_vs_reference": {n: round(v, 3) for n, v in overlaps.items()},
        "min_overlap": round(worst, 3),
        "stable_core": sorted(core),
        "stable_core_size": len(core),
        "mean_q_by_coding": {n: round(r["mean_q"], 3) for n, r in runs.items()},
        "selected_by_coding": {n: r["selected"] for n, r in runs.items()},
        "verdict": verdict,
    }


def calibrate_anchors(comparisons: list[tuple[int, int, int]], n_levels: int = 5,
                      ridge: float = 1.0) -> dict:
    """Estimate cardinal anchor spacing from reviewers' paired comparisons.

    `comparisons` is a list of (level_a, level_b, winner) where `winner` is the
    level judged to represent the larger step up from "not part of how they
    work" — i.e. reviewers compare the ANCHOR LABELS, not applicants. A few
    dozen judgements from two or three reviewers is enough.

    Thurstone Case V: assume each anchor has a latent scale value s_l and the
    probability that a is judged greater than b is Phi(s_a - s_b). Fit by
    logistic regression on the level-indicator differences (Bradley-Terry, which
    is the logit twin of Thurstone's probit and is what a small sample supports).
    Returns a coding you can drop straight into `apply_coding`.
    """
    if not comparisons:
        raise ValueError("no comparisons supplied")
    rows, y = [], []
    for a, b, winner in comparisons:
        e = np.zeros(n_levels)
        e[a] += 1.0
        e[b] -= 1.0
        rows.append(e)
        y.append(1.0 if winner == a else 0.0)
    Xd, y = np.array(rows), np.array(y)

    s = np.zeros(n_levels)
    for _ in range(200):                       # IRLS with a ridge, level 0 pinned
        eta = Xd @ s
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(p * (1 - p), 1e-6)
        H = Xd.T @ (W[:, None] * Xd) + ridge * np.eye(n_levels)
        step = np.linalg.solve(H, Xd.T @ (y - p) - ridge * s)
        s += step
        if np.abs(step).max() < 1e-9:
            break
    s = s - s.min()

    # Latent scale values are interval-level; the geometry needs a positive
    # ratio scale anchored at zero, so shift so the lowest anchor sits at 0 and
    # rescale to the familiar 0-4 range for readability.
    coding = list(np.round(4.0 * s / max(s.max(), 1e-9), 3))
    monotone = all(b > a for a, b in zip(coding, coding[1:]))
    return {"coding": coding, "raw_scale_values": list(np.round(s, 4)),
            "monotone": monotone, "n_comparisons": len(comparisons),
            "note": ("Non-monotone: reviewers do not agree the anchors are ordered. "
                     "Rewrite the anchors before using this." if not monotone else
                     "Drop into rubric.yaml as `coding: [...]`.")}


def coordinate_contributions(X: np.ndarray, q: np.ndarray | None = None, k: int = 25,
                             **embed_kw) -> dict:
    """What the intensity coordinate actually contributes.

    Corrects a documentation error in v3, which claimed intensity "carries 1/8
    of the geometry". Two things are wrong with that.

    First, post-whitening variance share is ~1/d for EVERY coordinate more or
    less by construction — whitening exists to equalise variance — so it is a
    reassuring-looking number that measures nothing. It is reported here only
    so nobody mistakes it for evidence.

    Second, equal variance is not equal influence. The operationally meaningful
    quantity is what happens to the chosen cohort if the coordinate is removed,
    so that is measured directly by re-running selection without it.
    """
    from .geometry import embed
    from .select import select_batch

    X = np.asarray(X, float)
    emb = embed(X, include_intensity=True, **embed_kw)
    Zw = emb["whitened"]
    var = Zw.var(axis=0)
    share = var / max(var.sum(), 1e-12)
    idx = Zw.shape[1] - 1

    others = np.column_stack([np.ones(len(Zw)), np.delete(Zw, idx, axis=1)])
    coef, *_ = np.linalg.lstsq(others, Zw[:, idx], rcond=None)
    resid = Zw[:, idx] - others @ coef
    ss = float(((Zw[:, idx] - Zw[:, idx].mean()) ** 2).sum())

    out = {
        "n_coords": int(Zw.shape[1]),
        "post_whitening_variance_share": [round(float(v), 4) for v in share],
        "variance_share_is_uninformative": True,
        "intensity_r2_on_ilr_block": round(
            float(1 - (resid ** 2).sum() / ss) if ss > 0 else 0.0, 4),
        "shrinkage_alpha": emb["shrinkage_alpha"],
    }
    if q is not None:
        q = np.asarray(q, float)
        kw = {kk: vv for kk, vv in embed_kw.items() if kk in
              ("coding", "zero_scheme", "zero_frac", "alpha", "c")}
        with_i, _, _ = select_batch(X, q, k=k, include_intensity=True, **kw)
        without, _, _ = select_batch(X, q, k=k, include_intensity=False, **kw)
        out["cohort_overlap_with_vs_without_intensity"] = round(jaccard(with_i, without), 3)
        out["picks_changed_by_intensity"] = k - len(set(with_i) & set(without))
    out["note"] = (f"intensity is one of {Zw.shape[1]} pre-whitening coordinates. "
                   f"Its post-whitening variance share is not evidence of influence; "
                   f"use the drop-one-out overlap above.")
    return out
