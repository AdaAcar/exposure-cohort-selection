"""Inter-rater reliability for the rubric.

Nothing downstream means anything if two reviewers scoring the same applicant
disagree. The geometry, the metric, the DPP — all of it inherits whatever noise
lives in the ratings, and none of it can tell you how much that is. Only
dual-rating can.

WHAT TO MEASURE, AND WHY THESE
------------------------------
* Krippendorff's alpha with the ORDINAL difference function. The right general
  coefficient here: it handles any number of raters, tolerates missing ratings,
  and — unlike a nominal coefficient — counts a 3-vs-4 disagreement as milder
  than 1-vs-4, which is what an ordered rubric deserves.
* ICC(2,1) and ICC(2,k), two-way random effects, absolute agreement
  (Shrout & Fleiss 1979). ICC(2,1) is the reliability of a single reviewer's
  score; ICC(2,k) is the reliability of averaging k reviewers, which is the
  number that tells you whether double-rating is worth the cost.
* Rater main effects. Systematic leniency shifts everyone and looks like
  agreement to some coefficients while corrupting cross-applicant comparison.
* Halo (Thorndike 1920). If one reviewer's scores across the eight direction
  items collapse onto a single factor, the instrument is measuring "how
  impressed was the reviewer", not direction, and the whole geometry is being
  built on one number wearing eight hats.

Conventional reading of alpha (Krippendorff 2004): >= 0.80 usable, 0.667-0.80
tentative, below that not usable for drawing conclusions. Those thresholds come
from content analysis and are worth treating as guidance rather than law, but
an item at 0.3 is not measuring anything either way.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------

def _ordinal_delta(levels: np.ndarray, marginals: np.ndarray) -> np.ndarray:
    """Krippendorff's ordinal difference: delta^2(c,k) = (sum of marginals from
    c to k, minus half the endpoint marginals)^2. Wider ordinal gaps and gaps
    spanning densely-used categories both count as larger disagreements."""
    n = len(levels)
    cum = np.cumsum(marginals)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            lo, hi = (a, b) if a <= b else (b, a)
            total = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
            D[a, b] = (total - (marginals[lo] + marginals[hi]) / 2.0) ** 2
    return D


def krippendorff_alpha(ratings: np.ndarray, levels: list | None = None) -> float:
    """ratings: (n_units, n_raters), NaN for missing. Ordinal difference metric.

    alpha = 1 - D_o/D_e with
        D_o = (1/n)      sum_c sum_k o_ck delta^2(c,k)
        D_e = (1/n(n-1)) sum_c sum_k n_c n_k delta^2(c,k)
    where o is the coincidence matrix: every ORDERED PAIR OF DISTINCT RATING
    POSITIONS within a unit contributes 1/(m_u - 1).
    """
    R = np.asarray(ratings, float)
    vals = R[~np.isnan(R)]
    if vals.size == 0:
        return float("nan")
    levels = np.array(sorted(set(vals.tolist())) if levels is None else levels, float)
    if len(levels) < 2:
        return 1.0
    index = {v: i for i, v in enumerate(levels.tolist())}
    L = len(levels)

    o = np.zeros((L, L))
    for row in R:
        obs = row[~np.isnan(row)]
        m = len(obs)
        if m < 2:
            continue
        codes = [index[v] for v in obs.tolist()]
        for i in range(m):                       # ordered pairs of POSITIONS
            for j in range(m):                   # (i is j was comparing floats)
                if i != j:
                    o[codes[i], codes[j]] += 1.0 / (m - 1)

    marg = o.sum(axis=1)
    n = float(marg.sum())
    if n < 2:
        return float("nan")
    D = _ordinal_delta(levels, marg)
    Do = float((o * D).sum()) / n
    De = float((np.outer(marg, marg) * D).sum()) / (n * (n - 1))
    if De <= 0:
        return 1.0 if Do == 0 else float("nan")
    return float(1.0 - Do / De)


def icc(ratings: np.ndarray) -> dict:
    """ICC(2,1) and ICC(2,k): two-way random effects, absolute agreement
    (Shrout & Fleiss 1979). Requires a complete matrix."""
    R = np.asarray(ratings, float)
    R = R[~np.isnan(R).any(axis=1)]
    n, k = R.shape
    if n < 2 or k < 2:
        return {"icc_2_1": float("nan"), "icc_2_k": float("nan"), "n": int(n), "k": int(k)}

    grand = R.mean()
    MSR = k * ((R.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    MSC = n * ((R.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = R - R.mean(axis=1, keepdims=True) - R.mean(axis=0, keepdims=True) + grand
    MSE = (resid ** 2).sum() / ((n - 1) * (k - 1))

    den1 = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    den_k = MSR + (MSC - MSE) / n
    return {"icc_2_1": float((MSR - MSE) / den1) if den1 else float("nan"),
            "icc_2_k": float((MSR - MSE) / den_k) if den_k else float("nan"),
            "n": int(n), "k": int(k)}


def halo_diagnostic(scores: np.ndarray) -> dict:
    """Share of variance on the first principal component across direction items.

    High share means the eight items are one factor — the reviewer's overall
    impression — and the direction geometry is then built on a single number.
    """
    S = np.asarray(scores, float)
    S = S[~np.isnan(S).any(axis=1)]
    if len(S) < 3:
        return {"pc1_variance_share": float("nan"), "verdict": "too few complete rows"}
    Sc = S - S.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Sc, compute_uv=False)
    share = float(sv[0] ** 2 / max((sv ** 2).sum(), 1e-12))
    return {"pc1_variance_share": round(share, 3),
            "mean_abs_interitem_r": round(float(np.abs(np.corrcoef(Sc, rowvar=False)[
                ~np.eye(S.shape[1], dtype=bool)]).mean()), 3),
            "verdict": ("healthy — items are measuring distinct things" if share < 0.45
                        else "watch — items are converging on one factor" if share < 0.60
                        else "halo: the rubric is measuring reviewer impression, not "
                             "direction. Rewrite anchors, or split items across reviewers "
                             "so no one person scores every item for one applicant.")}


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------

def dual_rating_assignment(ids: list[str], n_dual: int = 60, seed: int = 0) -> list[str]:
    """Pick applicants for independent second rating. Random, not the ones a
    reviewer found hard — reliability estimated on difficult cases only is a
    lower bound on a sample nobody can define."""
    rng = np.random.default_rng(seed)
    ids = list(ids)
    return sorted(rng.choice(ids, size=min(n_dual, len(ids)), replace=False).tolist())


def _read_sheet(path, items):
    rows = {}
    for row in csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines()):
        rid = (row.get("id") or "").strip()
        if not rid:
            continue
        rows[rid] = {i: (float(row[i]) if (row.get(i) or "").strip() else np.nan)
                     for i in items}
    return rows


def reliability_report(sheet_paths: list[str], rubric, levels=(0, 1, 2, 3, 4)) -> dict:
    """Compare two or more independently completed review sheets."""
    items = rubric.direction_keys + rubric.quality_keys
    sheets = [_read_sheet(p, items) for p in sheet_paths]
    shared = sorted(set.intersection(*[set(s) for s in sheets]))
    if not shared:
        raise ValueError("no applicant ids appear in all sheets")

    per_item = {}
    for it in items:
        R = np.array([[s[u][it] for s in sheets] for u in shared], float)
        per_item[it] = {"alpha": round(krippendorff_alpha(R, list(levels)), 3),
                        **{k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in icc(R).items()},
                        "mean_abs_diff": round(float(np.nanmean(
                            np.abs(R[:, 0] - R[:, 1]))), 3) if R.shape[1] == 2 else None}

    rater_means = {p: round(float(np.nanmean([[s[u][it] for it in items]
                                              for u in shared])), 3)
                   for p, s in zip(sheet_paths, sheets)}
    halo = {p: halo_diagnostic(np.array([[s[u][it] for it in rubric.direction_keys]
                                         for u in shared], float))
            for p, s in zip(sheet_paths, sheets)}

    alphas = {i: v["alpha"] for i, v in per_item.items()}
    weak = sorted([i for i, a in alphas.items() if a < 0.667], key=lambda i: alphas[i])
    return {
        "n_applicants_compared": len(shared),
        "per_item": per_item,
        "rater_mean_score": rater_means,
        "leniency_spread": round(max(rater_means.values()) - min(rater_means.values()), 3),
        "halo": halo,
        "items_below_usable_threshold": weak,
        "verdict": ("all items reach the conventional 0.667 tentative threshold"
                    if not weak else
                    "rewrite the anchors for these items before trusting any score "
                    "built on them: " + ", ".join(weak)),
    }
