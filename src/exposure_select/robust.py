"""Stage C — cohort construction under uncertainty.

    K  --(composition)-->  25

The optimiser itself is unchanged. What changes is what gets reported.

A single deterministic list of 25 names implies a precision this pipeline does
not have. The inputs are ordinal reviewer judgements with measurable
disagreement, an anchor coding chosen from several defensible options, a
covariance estimated from ~50 rows, and a kernel bandwidth set by a heuristic.
Presenting one answer as *the* answer hides all of that.

So the selection is rerun many times with those assumptions perturbed, and the
output is an inclusion probability per applicant:

    P(i in S) = (1/B) sum_b 1{ i in S^(b) }

which sorts the pool into three groups that mean different things to a reviewer:

    robust admits            in almost every run — the argument is settled
    composition-sensitive    in some runs — genuinely competing for the last seats
    near misses              rarely in — but worth seeing, and worth an override

That framing is deliberately not a rank. A rank invites the question "why is 26
below 25", which has no meaningful answer when the gap is smaller than reviewer
disagreement. Inclusion probability answers the question that does have one:
how much of the uncertainty would have to break your way?
"""

from __future__ import annotations

import numpy as np

from .geometry import embed
from .measurement import jaccard
from .select import faultline_strength, select_batch


def _cfg(rubric):
    return getattr(rubric, "robustness", {}) or {}


def robust_selection(X, q, rubric, k: int = 25, n_runs: int | None = None,
                     preselected=None, excluded=None, seed: int = 0,
                     base_kwargs: dict | None = None) -> dict:
    """Rerun selection under perturbed assumptions; report inclusion probabilities.

    Perturbed: reviewer scores (within observed disagreement), anchor coding,
    RBF bandwidth, shrinkage intensity, intensity coordinate on/off, soft
    normalisation on/off. Locks and exclusions are honoured in every run — the
    reviewer's decisions are not something to be uncertain about.
    """
    cfg = _cfg(rubric)
    n_runs = int(n_runs or cfg.get("n_runs", 200))
    jitter = float(cfg.get("score_jitter", 0.5))
    mults = list(cfg.get("bandwidth_multipliers", [0.6, 0.8, 1.0, 1.25, 1.5]))
    codings = list(cfg.get("codings", ["linear", "convex", "concave", "wide_zero"]))
    base = dict(base_kwargs or {})
    rng = np.random.default_rng(seed)

    X = np.asarray(X, float)
    q = np.asarray(q, float)
    n = len(q)
    k = min(k, n)

    # Reference bandwidth from the unperturbed embedding, so the multipliers
    # mean the same thing across runs.
    emb = embed(X, coding=base.get("coding", "linear"))
    Z = emb["coords"]
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    sigma0 = float(np.sqrt(max(np.median(sq[~np.eye(n, dtype=bool)]), 1e-9) / 2.0))

    counts = np.zeros(n)
    by_setting: dict[str, list] = {}
    runs = []
    for b in range(n_runs):
        Xb = np.clip(X + rng.normal(0, jitter, X.shape), 0, 4)
        qb = np.clip(q * (1 + rng.normal(0, jitter / 8.0, q.shape)), 1e-3, None)
        coding = codings[b % len(codings)]
        mult = mults[(b // len(codings)) % len(mults)]
        kw = dict(base)
        kw.update(coding=coding, sigma=sigma0 * mult,
                  include_intensity=bool(rng.random() > 0.25),
                  soft_normalise=bool(rng.random() > 0.25),
                  shrinkage_alpha=(None if rng.random() > 0.3
                                   else float(rng.uniform(0.1, 0.9))))
        sel, _, meta = select_batch(Xb, qb, k=k, preselected=preselected,
                                    excluded=excluded, **kw)
        counts[sel] += 1
        runs.append(sel)
        by_setting.setdefault(f"bandwidth×{mult}", []).append(set(sel))
        by_setting.setdefault(f"coding:{coding}", []).append(set(sel))

    p = counts / n_runs
    hi = float(cfg.get("robust_admit", 0.85))
    lo = float(cfg.get("near_miss_floor", 0.10))

    # Consensus cohort: the k most frequently selected. This is what to show a
    # reviewer as "the answer" if they insist on one, because it is the cohort
    # least dependent on any single modelling choice.
    consensus = sorted(np.argsort(-p)[:k].tolist())

    narrow = _narrow_band_only(by_setting, mults)
    return {
        "inclusion_probability": {int(i): round(float(v), 3) for i, v in enumerate(p)},
        "robust_admits": sorted(int(i) for i in np.flatnonzero(p >= hi)),
        "composition_sensitive": sorted(int(i) for i in np.flatnonzero((p < hi) & (p >= lo))),
        "near_misses": sorted(int(i) for i in np.flatnonzero((p < lo) & (p > 0))),
        "never_selected": sorted(int(i) for i in np.flatnonzero(p == 0)),
        "consensus_cohort": consensus,
        "seats_contested": max(0, k - int((p >= hi).sum())),
        "n_runs": n_runs, "sigma_reference": round(sigma0, 4),
        "bandwidth_only_candidates": narrow,
        "stability": round(float(np.mean([jaccard(runs[0], r) for r in runs[1:]]))
                           if len(runs) > 1 else 1.0, 3),
        "framing": ("Not a rank. P(in) says how much of the modelling uncertainty "
                    "would have to break a candidate's way — a question that has an "
                    "answer, unlike 'why is 26 below 25'."),
    }


def _narrow_band_only(by_setting, mults) -> list[int]:
    """Candidates who only ever appear under one extreme bandwidth. Their case
    rests on a heuristic nobody chose deliberately, so they belong in the
    composition-sensitive conversation rather than in the cohort."""
    narrow_keys = [f"bandwidth×{m}" for m in (min(mults), max(mults))]
    wide_keys = [k for k in by_setting if k.startswith("bandwidth×") and k not in narrow_keys]
    if not wide_keys:
        return []
    narrow = set().union(*[s for kk in narrow_keys for s in by_setting.get(kk, [])] or [set()])
    wide = set().union(*[s for kk in wide_keys for s in by_setting.get(kk, [])] or [set()])
    return sorted(int(i) for i in (narrow - wide))


# ---------------------------------------------------------------------------
# Counterfactuals
# ---------------------------------------------------------------------------

def counterfactuals(X, q, rubric, selected: list[int], candidates: list[int],
                    k: int | None = None, base_kwargs: dict | None = None) -> list[dict]:
    """For each candidate: who would they displace, and what changes if they do.

    This is the part a reviewer actually argues with. "Candidate 41 replaces 17,
    costs 0.06 of batch volume, and is the only person covering capital access"
    is a sentence somebody can agree or disagree with. A rank is not.
    """
    X, q = np.asarray(X, float), np.asarray(q, float)
    base = dict(base_kwargs or {})
    k = k or len(selected)
    emb = embed(X, coding=base.get("coding", "linear"))
    Z = emb["coords"]
    atyp = emb["atypicality"]

    cur = _objective(X, q, selected, base)
    cov_now = _coverage(X, selected)
    fault_now = faultline_strength(X, selected)["fg"]
    dk = rubric.direction_keys

    out = []
    for c in candidates:
        if c in selected:
            continue
        d = np.linalg.norm(Z[selected] - Z[c], axis=1)
        substitutes = [int(selected[i]) for i in np.argsort(d)[:3]]
        best = None
        for drop in selected:
            trial = [i for i in selected if i != drop] + [c]
            val = _objective(X, q, trial, base)
            if best is None or val > best[1]:
                best = (int(drop), val, trial)
        drop, val, trial = best
        cov_new = _coverage(X, trial)
        gained = [dk[j] for j in range(len(dk)) if cov_new[j] >= 3 > cov_now[j]]
        lost = [dk[j] for j in range(len(dk)) if cov_now[j] >= 3 > cov_new[j]]
        tops = sorted(((dk[j], float(X[c, j])) for j in range(len(dk))),
                      key=lambda kv: -kv[1])[:3]

        out.append({
            "candidate": int(c), "quality": round(float(q[c]), 3),
            "atypicality": round(float(atyp[c]), 2),
            "top_directions": [{"key": a, "score": b} for a, b in tops if b > 0],
            "would_displace": drop,
            "closest_substitutes": substitutes,
            "delta_logdet": round(float(val - cur), 4),
            "coverage_gained": gained, "coverage_lost": lost,
            "delta_faultline": round(float(faultline_strength(X, trial)["fg"] - fault_now), 3),
            "explanation": _explain(val - cur, gained, lost, tops, drop),
        })
    return sorted(out, key=lambda r: -r["delta_logdet"])


def _objective(X, q, S, base) -> float:
    if len(S) < 2:
        return float("-inf")
    sub = sorted(set(S))
    idx = {v: i for i, v in enumerate(sub)}
    sel, _, meta = select_batch(X[sub], np.asarray(q)[sub], k=len(sub),
                               preselected=[idx[v] for v in sub], **base)
    return meta["logdet"]


def _coverage(X, S) -> np.ndarray:
    return np.asarray(X)[S].max(axis=0)


def _explain(dlog, gained, lost, tops, drop) -> str:
    parts = []
    if gained:
        parts.append(f"covers {', '.join(gained)} that the batch currently lacks")
    if lost:
        parts.append(f"but gives up coverage of {', '.join(lost)}")
    if not gained and not lost:
        parts.append(f"adds depth in {tops[0][0]} without changing coverage"
                     if tops else "adds no new coverage")
    parts.append("raises batch volume" if dlog > 0 else
                 f"costs {abs(dlog):.3f} of batch volume")
    return f"Swapping in for #{drop} " + ", ".join(parts) + "."


def classify(result: dict, ids: list[str]) -> dict:
    """Turn index-keyed results into something a UI can render directly."""
    p = result["inclusion_probability"]
    def rows(key):
        return [{"id": ids[i], "index": i, "p": p[i]} for i in result[key]]
    return {
        "robust_admits": sorted(rows("robust_admits"), key=lambda r: -r["p"]),
        "composition_sensitive": sorted(rows("composition_sensitive"), key=lambda r: -r["p"]),
        "near_misses": sorted(rows("near_misses"), key=lambda r: -r["p"]),
        "seats_contested": result["seats_contested"],
        "consensus_cohort": [ids[i] for i in result["consensus_cohort"]],
        "bandwidth_only": [ids[i] for i in result["bandwidth_only_candidates"]],
    }
