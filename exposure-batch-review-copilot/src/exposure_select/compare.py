"""Comparing cohorts.

The single easiest way to show why cohort-level optimisation is worth having is
to put four cohorts side by side and let the numbers speak:

    quality_only     top k by individual quality
    composition      what the optimiser picks
    human            whatever the reviewer has selected by hand
    robust_consensus the k most frequently selected under perturbation

If the composition cohort is not visibly better on coverage and redundancy while
staying close on mean quality, the optimiser is not earning its place — and the
comparison should say so rather than being quietly dropped from the deck.
"""

from __future__ import annotations

import numpy as np

from .geometry import embed
from .measurement import jaccard
from .select import faultline_strength, select_batch


def metrics(X, q, S, rubric, inclusion: dict | None = None,
            base_kwargs: dict | None = None) -> dict:
    X, q = np.asarray(X, float), np.asarray(q, float)
    S = sorted(set(int(i) for i in S))
    if len(S) < 2:
        return {"n": len(S), "error": "cohort too small to characterise"}

    emb = embed(X, coding=(base_kwargs or {}).get("coding", "linear"))
    Z, atyp = emb["coords"], emb["atypicality"]
    cov = X[S].max(axis=0)

    # Redundancy: mean pairwise similarity inside the cohort, where 1 means
    # everyone occupies the same point. Directly the thing ranking gets wrong.
    d = np.sqrt(np.maximum(np.sum((Z[S][:, None, :] - Z[S][None, :, :]) ** 2, axis=-1), 0))
    off = d[~np.eye(len(S), dtype=bool)]
    scale = float(np.median(off)) or 1.0
    redundancy = float(np.mean(np.exp(-(off / scale) ** 2)))

    idx = {v: i for i, v in enumerate(S)}
    _, _, meta = select_batch(X[S], q[S], k=len(S),
                              preselected=[idx[v] for v in S], **(base_kwargs or {}))

    out = {
        "n": len(S),
        "mean_quality": round(float(q[S].mean()), 3),
        "min_quality": round(float(q[S].min()), 3),
        "directions_covered_at_3": int((cov >= 3).sum()),
        "directions_covered_at_2": int((cov >= 2).sum()),
        "weakest_direction": rubric.direction_keys[int(np.argmin(cov))],
        "redundancy": round(redundancy, 3),
        "logdet": round(meta["logdet"], 3),
        "mean_atypicality": round(float(atyp[S].mean()), 3),
        "faultline": faultline_strength(X, S)["fg"],
    }
    if inclusion:
        out["mean_inclusion_probability"] = round(
            float(np.mean([inclusion.get(i, 0.0) for i in S])), 3)
    return out


def compare_cohorts(X, q, rubric, cohorts: dict, inclusion: dict | None = None,
                    base_kwargs: dict | None = None) -> dict:
    rows = {name: metrics(X, q, S, rubric, inclusion, base_kwargs)
            for name, S in cohorts.items() if S}
    names = list(rows)
    overlap = {f"{a} vs {b}": round(jaccard(cohorts[a], cohorts[b]), 3)
               for i, a in enumerate(names) for b in names[i + 1:]}

    # Selection ratio is the missing variable. Composition can only differentiate
    # when there is something to leave out: measured on a skewed pool, coverage
    # gain goes from 0 at k/n = 0.7 to +3 directions at k/n = 0.12. Reporting
    # "the optimiser isn't earning its place" without it blames the method for
    # what is really a property of how selective the round is.
    k = max((r["n"] for r in rows.values()), default=0)
    ratio = k / max(len(np.asarray(q)), 1)
    verdict = ""
    if "quality_only" in rows and "composition" in rows:
        qo, co = rows["quality_only"], rows["composition"]
        dq = co["mean_quality"] - qo["mean_quality"]
        dc = co["directions_covered_at_3"] - qo["directions_covered_at_3"]
        dr = co["redundancy"] - qo["redundancy"]
        if dc <= 0 and dr >= -0.01:
            verdict = ("Composition is not adding anything measurable here"
                       + (f" — and at a selection ratio of {ratio:.2f} it has little "
                          f"room to: you are taking most of the qualified pool, so any "
                          f"25 cover about the same ground. Widen the pool or tighten "
                          f"the seats before judging the method."
                          if ratio > 0.45 else
                          ". At this selection ratio it should be able to. Check the "
                          "direction scores — if everyone looks alike on the rubric, "
                          "the rubric is not discriminating."))
        else:
            verdict = (f"Composition trades {abs(dq):.2f} of mean quality for "
                       f"{dc:+d} directions covered at 3+ and {dr:+.3f} redundancy, "
                       f"at a selection ratio of {ratio:.2f}.")
    return {"cohorts": rows, "overlap": overlap, "verdict": verdict,
            "selection_ratio": round(ratio, 3),
            "metric_notes": {
                "redundancy": "mean pairwise kernel similarity inside the cohort; "
                              "lower is more complementary",
                "logdet": "batch volume — the objective itself",
                "faultline": "share of variance on the strongest two-way split; "
                             "high means the batch may cleave into two cliques",
                "mean_inclusion_probability": "how robust this cohort is to the "
                                              "modelling assumptions",
                "selection_ratio": "seats divided by qualified pool. Composition can "
                                   "only differentiate when there is something to "
                                   "leave out; below ~0.4 is where it starts to matter."}}


def build_standard_cohorts(X, q, rubric, k: int, robust: dict,
                           human: list[int] | None = None,
                           base_kwargs: dict | None = None) -> dict:
    q = np.asarray(q, float)
    sel, _, _ = select_batch(X, q, k=k, **(base_kwargs or {}))
    return {
        "quality_only": sorted(np.argsort(-q)[:k].tolist()),
        "composition": sorted(sel),
        "robust_consensus": sorted(robust["consensus_cohort"]),
        **({"human": sorted(set(human))} if human else {}),
    }
