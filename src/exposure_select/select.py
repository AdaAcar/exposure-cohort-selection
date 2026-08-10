"""Tier 3 — batch composition.

L = diag(q) K diag(q), with K an RBF kernel over the embedded direction
coordinates produced by `geometry.embed`. Maximising log det L_S over
|S| = k trades quality against coverage of the direction space.

The DPP formulation is unchanged from the first version and remains the right
choice. What changed is the geometry fed into it — see geometry.py for why
each step exists. Feeding a good objective a bad embedding was the actual
defect; the objective was never the problem.
"""

from __future__ import annotations

import numpy as np

from .geometry import embed, rbf_kernel


def greedy_map(L: np.ndarray, k: int, group: np.ndarray | None = None,
               quota: dict | None = None,
               preselected: list[int] | None = None,
               excluded: list[int] | None = None) -> tuple[list[int], list[dict]]:
    """Maximise log det L_S subject to |S| = k and optional partition-matroid
    quotas. O(k^2 n) by incremental Cholesky (Chen et al., 2018).

    The greedy gain decomposes exactly and additively:
        gain_i = 2*log(q_i) + log(residual_i)
    where residual_i is the share of applicant i not already explained by the
    current selection. Every pick therefore carries an honest reason and every
    near-miss a counterfactual.
    """
    n = L.shape[0]
    diag = np.diag(L).astype(float).copy()
    base = np.diag(L).astype(float).copy()
    cis = np.zeros((k, n))
    selected: list[int] = []
    trace: list[dict] = []
    taken: dict = {}
    banned = set(excluded or [])
    forced = [i for i in (preselected or []) if i not in banned]

    for step in range(min(k, n)):
        avail = np.ones(n, dtype=bool)
        avail[selected] = False
        for b in banned:
            avail[b] = False
        if group is not None and quota:
            for g, cap in quota.items():
                if taken.get(g, 0) >= cap:
                    avail &= group != g
        if not avail.any():
            break

        if step < len(forced):
            j = int(forced[step])                      # locked seat
            if diag[j] <= 1e-12:
                diag[j] = max(base[j] * 1e-9, 1e-12)   # keep the update well-posed
        else:
            scores = np.where(avail, diag, -np.inf)
            j = int(np.argmax(scores))
            if not np.isfinite(scores[j]) or diag[j] <= 1e-12:
                break

        residual = diag[j] / max(base[j], 1e-12)
        trace.append({"step": step, "index": j, "locked": step < len(forced),
                      "gain": float(np.log(max(diag[j], 1e-12))),
                      "quality_term": float(np.log(max(base[j], 1e-12))),
                      "novelty_term": float(np.log(max(residual, 1e-12))),
                      "residual": float(residual)})

        dj = np.sqrt(diag[j])
        ei = (L[j, :] - cis[:step, j] @ cis[:step, :]) / dj
        cis[step, :] = ei
        diag = np.maximum(diag - ei ** 2, 0.0)
        diag[j] = 0.0
        selected.append(j)
        if group is not None:
            taken[group[j]] = taken.get(group[j], 0) + 1

    return selected, trace


def select_batch(X: np.ndarray, q: np.ndarray, k: int = 25, sigma: float | None = None,
                 shrinkage_alpha: float | None = None, soft_norm_c: float | None = None,
                 include_intensity: bool = True, zero_scheme: str = "multiplicative",
                 zero_frac: float = 0.5, coding: str | list | None = "linear",
                 soft_normalise: bool = True, group: np.ndarray | None = None,
                 quota: dict | None = None, A_sqrt: np.ndarray | None = None,
                 preselected: list[int] | None = None,
                 excluded: list[int] | None = None, sigma_scale: float = 1.0):
    """X: (n, d) direction scores. q: (n,) quality scalar, strictly positive.

    A_sqrt: optional square root of a VALIDATED productive-difference metric
    from metric.fit_productive_difference_metric. That function returns the
    identity when the pairing data did not support a learned metric, so
    passing its output is always safe.

    include_intensity: carry log-total capability as an extra coordinate.
    Closure makes (4,4,4,4) and (2,2,2,2) the same direction, which is right,
    but that difference is real and is not in q — see geometry.intensity.

    sigma_scale: multiplies the median-heuristic bandwidth, ignored when an
    explicit sigma is given. Both robustness analyses vary the kernel through
    this rather than through an absolute sigma, so that the perturbation means
    the same thing under embeddings whose coordinates live on different scales
    — see geometry.median_bandwidth for what goes wrong otherwise.
    """
    q = np.maximum(np.asarray(q, dtype=float), 1e-3)
    emb = embed(np.asarray(X, dtype=float), alpha=shrinkage_alpha, W_metric=A_sqrt,
                c=soft_norm_c, include_intensity=include_intensity,
                coding=coding, soft_normalise=soft_normalise,
                scheme=zero_scheme, zero_frac=zero_frac)
    K, sigma_used = rbf_kernel(emb["coords"], sigma, sigma_scale=sigma_scale)
    L = (q[:, None] * q[None, :]) * K
    sel, trace = greedy_map(L, k, group, quota, preselected, excluded)
    logdet = float(np.linalg.slogdet(L[np.ix_(sel, sel)])[1]) if sel else 0.0
    off = K[~np.eye(len(K), dtype=bool)]
    return sel, trace, {
        "sigma": sigma_used, "logdet": logdet, "n_pool": len(q),
        "shrinkage_alpha": emb["shrinkage_alpha"], "soft_norm_c": emb["soft_norm_c"],
        "soft_normalised": soft_normalise,
        "atypicality": emb["atypicality"], "intensity": emb["intensity"],
        "n_coords": int(emb["coords"].shape[1]),
        # How much similarity structure the kernel actually carries. Near zero
        # means K has collapsed to the identity and the DPP has degenerated to
        # ranking by q — a failure that is invisible in logdet alone.
        "mean_offdiag_kernel": float(off.mean()) if off.size else 0.0,
        "metric_applied": A_sqrt is not None and not np.allclose(A_sqrt, np.eye(len(A_sqrt))),
    }


def faultline_strength(X: np.ndarray, selected: list[int], group=None) -> dict:
    """Subgroup faultline diagnostic (Lau & Murnighan 1998; Thatcher & Patel
    2012 meta-analysis).

    A batch can cover every direction and still fail, if the differences all
    line up the same way and split the group into non-interacting cliques.
    What you want is CROSS-CUTTING variety, not ALIGNED variety. Fg is the
    share of variance explained by the strongest two-way split: high values
    mean the batch is one cleavage away from two subgroups that will not
    talk to each other.
    """
    S = np.asarray(X, float)[selected]
    S = S - S.mean(axis=0, keepdims=True)
    total = float((S ** 2).sum())
    if total <= 0 or len(S) < 4:
        return {"fg": 0.0, "interpretation": "too small to assess"}

    axis = S @ np.linalg.svd(S, full_matrices=False)[2][0]
    order = np.argsort(axis)
    best = 0.0
    for cut in range(2, len(S) - 1):
        a, b = S[order[:cut]], S[order[cut:]]
        between = (len(a) * (a.mean(0) ** 2).sum() + len(b) * (b.mean(0) ** 2).sum())
        best = max(best, between / total)

    msg = ("low — differences cross-cut, which is what you want" if best < 0.35 else
           "moderate — watch for two clusters forming" if best < 0.55 else
           "high — this batch is likely to split into two subgroups")
    return {"fg": round(float(best), 3), "interpretation": msg}
