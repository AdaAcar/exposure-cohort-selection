"""Geometry for direction vectors.

Pipeline: rubric orientation scores -> composition -> ilr -> centre ->
shrinkage-whiten -> soft-normalise -> RBF kernel.

Each step exists to fix a specific defect. Read the rationale before changing
any of them.

0. ZERO REPLACEMENT IS PART OF THE GEOMETRY, NOT A DETAIL
   An additive pseudocount destroys the scale invariance everything else
   depends on. Multiplicative replacement on the already-closed composition
   preserves it exactly. See to_composition.

1. COMPOSITION + ILR (Aitchison 1986; Egozcue et al. 2003)
   Direction items measure how a person's capability is *allocated*, not how
   much they have achieved. An allocation is a composition, and Euclidean
   geometry on raw compositions is wrong: constant-sum data carries spurious
   negative correlation and distances are not subcompositionally coherent.
   The isometric log-ratio transform maps the simplex isometrically to
   R^(d-1), where Euclidean operations are legitimate.

   This also does the real work of separating direction from quality: ilr is
   scale-invariant, so (4,4,4,4) and (1,1,1,1) map to the same point. Overall
   level is quality, and quality lives in q. Under the previous design the
   direction anchors were achievement ladders, so accomplished applicants got
   both a high q and a distinctive direction — the same success counted twice.

2. SHRINKAGE COVARIANCE (Schäfer & Strimmer 2005, target D)
   Whitening multiplies each eigendirection by 1/sqrt(lambda). On ordinal
   0-4 judgements from ~100 raters-of-record, the smallest sample eigenvalue
   is mostly noise, and inverting it declares the dimension nobody can
   distinguish people on to be the most important one. Shrinking correlations
   toward zero with an analytically chosen intensity fixes this. Variances are
   left alone — only the off-diagonal structure (the halo signal we actually
   want to correct for) is shrunk.

3. SOFT NORMALISATION
   Hard row normalisation r -> r/||r|| maps (0.1, 0, ...) and (4, 0, ...) to
   the same unit vector, so an applicant who is barely atypical and one who is
   a genuine outlier become geometrically identical. Worse, after centring, an
   applicant sitting almost exactly at the pool mean has a residual that is
   pure rubric noise — and normalisation inflates that noise to unit length.
   z / sqrt(c + ||z||^2) is monotone in ||z||, bounded so single outliers
   cannot dominate the kernel, and keeps near-mean applicants near the origin
   where they belong (near each other, and therefore mutually redundant).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Compositional transform
# ---------------------------------------------------------------------------

def helmert_basis(d: int) -> np.ndarray:
    """(d, d-1) matrix with orthonormal columns spanning the complement of 1.

    Column i (1-indexed) is sqrt(i/(i+1)) * (1/i, ..., 1/i, -1, 0, ..., 0)
    with i leading entries. Columns are unit-norm, mutually orthogonal, and
    each sums to zero — the standard Helmert contrast basis for ilr.
    """
    V = np.zeros((d, d - 1))
    for i in range(1, d):
        V[:i, i - 1] = 1.0 / i
        V[i, i - 1] = -1.0
        V[:, i - 1] *= np.sqrt(i / (i + 1.0))
    return V


def to_composition(X: np.ndarray, zero_frac: float = 0.5,
                   scheme: str = "multiplicative", pseudocount: float = 0.5) -> np.ndarray:
    """Rubric scores -> closed composition with zeros replaced.

    Log-ratios are undefined at zero, so a 0 has to become something. HOW it
    becomes something decides whether the scale-invariance this whole design
    rests on is exact or merely approximate.

    ADDITIVE (x + c, then close) BREAKS IT. ilr(cx) = ilr(x), but
    ilr(cx + c0) != ilr(x + c0), because adding a constant before closing is
    not scale-equivariant. At the old default of 0.5, the profiles (4,4,2,2,
    1,1,0,0) and its exact half landed 0.64 apart — the same order as genuine
    between-applicant distances. The documentation claimed the separation of
    direction from quality was structural; with an additive pseudocount it was
    only approximate, and not very.

    MULTIPLICATIVE (Martín-Fernández et al. 2003) fixes it. Close first, then
    replace each zero with a small share and rescale the non-zero parts by the
    complement. Ratios among non-zero parts are preserved exactly, and because
    delta is computed from the ALREADY-CLOSED composition — where cx and x are
    literally the same vector — the whole transform is exactly scale
    invariant. This is the default.

    `scheme="additive"` is kept only so the distortion can be measured; use
    `scale_invariance_distortion` to see it on your own pool.
    """
    X = np.asarray(X, dtype=float)
    if (X < 0).any():
        raise ValueError("direction scores must be non-negative")

    if scheme == "additive":
        Xp = X + pseudocount
        if (Xp <= 0).any():
            raise ValueError(
                "log-ratio geometry is undefined at zero: a score of 0 with "
                "pseudocount=0 gives a zero component. Use pseudocount > 0, or "
                "the default multiplicative scheme.")
        return Xp / Xp.sum(axis=1, keepdims=True)

    if scheme != "multiplicative":
        raise ValueError(f"unknown zero-replacement scheme {scheme!r}")

    totals = X.sum(axis=1, keepdims=True)
    d = X.shape[1]
    P = np.where(totals > 0, X / np.where(totals > 0, totals, 1.0), 1.0 / d)

    out = P.copy()
    for i, row in enumerate(P):
        zeros = row == 0
        n_zero = int(zeros.sum())
        if n_zero == 0:
            continue
        if n_zero == d:                       # no information at all
            out[i] = 1.0 / d
            continue
        # delta depends only on the closed composition, so scaling the raw
        # scores cannot change it — that is what keeps invariance exact.
        delta = min(zero_frac * float(row[~zeros].min()), 0.5 / n_zero)
        out[i] = np.where(zeros, delta, row * (1.0 - delta * n_zero))
    return out


def ilr(P: np.ndarray) -> np.ndarray:
    """Isometric log-ratio coordinates: (n, d) composition -> (n, d-1).

    ilr(p) = clr(p) @ V, but V's columns are orthogonal to 1, so the clr
    centring term projects to zero and log(p) @ V is identical and cheaper.
    """
    return np.log(np.asarray(P, dtype=float)) @ helmert_basis(P.shape[1])


def scale_invariance_distortion(X: np.ndarray, factor: float = 2.0, **kw) -> dict:
    """How far does doubling every score move an applicant's direction?

    Should be 0 under the multiplicative scheme. Run it on your own pool
    before trusting any claim about direction and quality being separate.
    """
    X = np.asarray(X, float)
    a = ilr(to_composition(X, **kw))
    b = ilr(to_composition(X * factor, **kw))
    dist = np.linalg.norm(a - b, axis=1)
    ref = np.linalg.norm(a - a.mean(0), axis=1)
    return {"max": float(dist.max()), "median": float(np.median(dist)),
            "relative_to_typical_spread": float(np.median(dist) / max(np.median(ref), 1e-12))}


def intensity(X: np.ndarray, eps: float = 0.25) -> np.ndarray:
    """log of total capability, the one thing closure throws away.

    Closure makes (4,4,4,4) and (2,2,2,2) the same direction, which is
    correct — they are allocated identically. But the difference between them
    is real and it is NOT in q: verifiability, outcome magnitude, shipping
    velocity and reciprocity say nothing about how broadly capable someone is.
    A genuine polymath and a competent generalist can have identical q.

    So the pair (composition, total) is carried, not the composition alone —
    the standard treatment of compositions whose total is itself informative.
    log, because the surrounding geometry is multiplicative throughout.
    """
    return np.log(np.asarray(X, float).sum(axis=1) + eps)


def directions_to_coords(X: np.ndarray, include_intensity: bool = True,
                         coding: str | list | None = "linear", **kw) -> np.ndarray:
    """(n, d) scores -> (n, d-1) ilr coordinates, plus intensity if enabled.

    `coding` maps the ordered rubric anchors to numbers. The rubric anchors are
    ORDINAL; the log-ratio geometry reads them as ratio-scale. That gap is a
    real assumption, not a technicality — see measurement.py, and run
    measurement.coding_sensitivity on your own pool to find out whether it
    changes who gets in.
    """
    from .measurement import apply_coding
    X = apply_coding(X, coding)
    Z = ilr(to_composition(X, **kw))
    if not include_intensity:
        return Z
    return np.column_stack([Z, intensity(X)])


# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------

def shrink_covariance(Z: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, float]:
    """Schäfer-Strimmer target-D shrinkage: shrink correlations toward zero,
    leave variances untouched. Returns (Sigma, alpha_used).

    alpha=None selects the intensity analytically. alpha may be forced in
    [0, 1] to override; 0 recovers the raw sample covariance.
    """
    Z = np.asarray(Z, dtype=float)
    n, d = Z.shape
    Zc = Z - Z.mean(axis=0, keepdims=True)
    var = Zc.var(axis=0, ddof=1)
    var = np.maximum(var, 1e-12)
    sd = np.sqrt(var)
    Zs = Zc / sd                                   # standardised
    R = (Zs.T @ Zs) / (n - 1)                      # sample correlation
    np.fill_diagonal(R, 1.0)

    if alpha is None:
        if n < 4:
            alpha = 1.0
        else:
            # Var_hat(r_ij) = n/(n-1)^3 * sum_k (w_kij - mean_k w_kij)^2
            W = np.einsum("ki,kj->kij", Zs, Zs)
            Wc = W - W.mean(axis=0, keepdims=True)
            var_r = (n / (n - 1.0) ** 3) * (Wc ** 2).sum(axis=0)
            off = ~np.eye(d, dtype=bool)
            denom = (R[off] ** 2).sum()
            alpha = 1.0 if denom <= 1e-12 else float(var_r[off].sum() / denom)
        alpha = float(np.clip(alpha, 0.0, 1.0))

    Rs = (1.0 - alpha) * R + alpha * np.eye(d)
    return (sd[:, None] * Rs * sd[None, :]), alpha


def whitener(Sigma: np.ndarray, floor_ratio: float = 1e-3) -> np.ndarray:
    """Sigma^(-1/2) with an eigenvalue floor at floor_ratio * lambda_max.
    Second line of defence: shrinkage handles the statistics, the floor
    guarantees no direction is amplified without bound."""
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, floor_ratio * max(vals.max(), 1e-12))
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


# ---------------------------------------------------------------------------
# Normalisation and kernel
# ---------------------------------------------------------------------------

def soft_normalize(Z: np.ndarray, c: float | None = None) -> tuple[np.ndarray, float]:
    """z / sqrt(c + ||z||^2). Monotone in ||z||, bounded above by 1.

    c defaults to the median squared norm, which makes the transform
    scale-free: the typical applicant lands at norm ~0.71 regardless of how
    the rubric is scaled, with room above and below.
    """
    Z = np.asarray(Z, dtype=float)
    sq = (Z ** 2).sum(axis=1)
    if c is None:
        c = float(max(np.median(sq), 1e-9))
    return Z / np.sqrt(c + sq)[:, None], c


def median_bandwidth(Z: np.ndarray) -> float:
    """The median heuristic: sigma such that the typical pair sits one sigma
    apart. THIS IS A PROPERTY OF THE COORDINATES, NOT A CONSTANT.

    Every embedding choice rescales the coordinates. Soft normalisation bounds
    them below 1; the raw whitened geometry does not, and its natural bandwidth
    is ~4x larger on a realistic pool. A bandwidth computed under one embedding
    and imposed on another is not the same kernel — imposing the soft-normalised
    sigma on raw whitened coordinates drives every off-diagonal entry to ~0.002,
    the kernel becomes the identity, and the DPP silently degenerates to ranking
    by quality.

    So any analysis that varies the embedding must recompute this per variant.
    That is what `sigma_scale` below is for: it perturbs the bandwidth *relative
    to whatever is natural for these coordinates*, which is a comparable
    quantity across embeddings in a way that an absolute sigma is not.
    """
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    off = sq[~np.eye(len(Z), dtype=bool)]
    return float(np.sqrt(max(np.median(off), 1e-9) / 2.0))


def rbf_kernel(Z: np.ndarray, sigma: float | None = None,
               ridge: float = 1e-3, sigma_scale: float = 1.0) -> tuple[np.ndarray, float]:
    """Gaussian kernel. Strictly positive definite on distinct points at any
    dimension — which is why it is used instead of a linear Gram matrix: with
    d-1 = 7 coordinates a linear Gram has rank <= 7, so det(L_S) is identically
    zero for every subset larger than that and the objective does not exist.

    The ridge keeps near-duplicate profiles from driving a residual to exactly
    zero, which would strand the greedy short of k.

    `sigma_scale` multiplies the MEDIAN-HEURISTIC bandwidth and is ignored when
    an explicit `sigma` is supplied. Bandwidth uncertainty and deliberate
    wide/narrow kernel choices both belong on this parameter, never on an
    absolute sigma — see median_bandwidth.
    """
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    if sigma is None:
        off = sq[~np.eye(len(Z), dtype=bool)]
        sigma = float(np.sqrt(max(np.median(off), 1e-9) / 2.0)) * float(sigma_scale)
    return np.exp(-sq / (2.0 * sigma ** 2)) + ridge * np.eye(len(Z)), sigma


def embed(X: np.ndarray, alpha: float | None = None,
          W_metric: np.ndarray | None = None, c: float | None = None,
          include_intensity: bool = True, coding: str | list | None = "linear",
          soft_normalise: bool = True, **kw) -> dict:
    """Full direction-vector embedding. Returns coords and diagnostics.

    Intensity enters as one of d PRE-whitening coordinates. It does NOT
    thereby carry 1/d of the geometry — whitening rescales by the covariance
    structure, so a low-variance coordinate is amplified and a coordinate
    collinear with the ilr block has its role changed by shrinkage. What it
    actually contributes is measured by measurement.coordinate_contributions.

    `soft_normalise=False` runs the raw whitened geometry, for ablation.
    """
    from .measurement import apply_coding
    Z = directions_to_coords(X, include_intensity=include_intensity,
                             coding=coding, **kw)
    X_coded = apply_coding(X, coding)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Sigma, alpha_used = shrink_covariance(Zc, alpha)
    Zw = Zc @ whitener(Sigma)
    if W_metric is not None:
        Zw = Zw @ W_metric
    if soft_normalise:
        Zs, c_used = soft_normalize(Zw, c)
    else:
        Zs, c_used = Zw, None
    return {"coords": Zs, "whitened": Zw, "ilr": Z,
            "shrinkage_alpha": alpha_used, "soft_norm_c": c_used,
            "atypicality": np.linalg.norm(Zw, axis=1),
            "intensity": intensity(X_coded)}
