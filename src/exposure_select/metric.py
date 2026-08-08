"""Learning complementarity from realised pairings.

WHAT WAS WRONG BEFORE
---------------------
The previous fit_metric estimated a bilinear compatibility form

    synergy(i, j) ~= x_i^T M x_j

and then applied M as a Mahalanobis *distance* in the selection step. Those
are not the same object, and the mismatch inverts the sign of the effect:

    (x_i - x_j)^T M (x_i - x_j) = x_i^T M x_i + x_j^T M x_j - 2 x_i^T M x_j

so a pair with high learned synergy got a SMALL Mahalanobis distance, a LARGE
kernel value, and was therefore treated by the DPP as redundant and pushed
apart. The old code did the precise opposite of what it claimed.

WHAT THIS LEARNS — AND WHAT IT CANNOT
-------------------------------------
This learns a PRODUCTIVE-DIFFERENCE METRIC: which KINDS of difference between
two people have historically been productive. It is not general
complementarity, and it should not be described as such.

A Mahalanobis form is symmetric and global — the same transformation applies
everywhere in the space — so it can only represent compatibility that is a
function of the difference vector z_i - z_j. Position-dependent structure such
as "builder + seller is excellent, seller + domain expert is not" generally
has no faithful representation as a single distance, because it depends on
WHERE the two people sit, not only how far apart they are.

That restriction buys robust estimation: p(p+1)/2 parameters instead of an
unrestricted compatibility function, which matters enormously at the sample
sizes a community this size can produce. `specification_test` reports whether
the restriction is actually costing anything on your data — fit a general
bilinear pair model alongside the difference model and compare held-out fit.
If the general model wins clearly, a difference metric is the wrong family and
no amount of tuning A will fix it.

WHAT THIS DOES INSTEAD
----------------------
Regress the distance directly on the outcome. Because

    d_A(i, j) = (z_i - z_j)^T A (z_i - z_j) = <A, dd^T>,   d = z_i - z_j

is *linear* in A, fitting A to predict a pair's residualised outcome is an
ordinary ridge regression on the features vec(dd^T), followed by projection
onto the PSD cone. High-outcome pairs are pulled apart in the learned
geometry, which is what makes the DPP select them together. No
reinterpretation step, no sign ambiguity.

VALIDATION IS NOT OPTIONAL
--------------------------
A ridge fit with p(p+1)/2 free parameters produces a distorted A on pure
noise just as readily as on real structure, so in-sample fit proves nothing.
Every fit is scored by k-fold held-out R^2 against a permutation null. If the
held-out fit does not beat the null, A is returned as the identity and
`accepted` is False. Plain diversity is the correct default; a learned metric
has to earn its way in.

CONFOUNDING
-----------
Good people produce good interactions. Without controls, A rediscovers
quality and nothing else. Stage one removes an additive quality model and
batch fixed effects:

    y_ij = a + b1*(q_i + q_j) + b2*|q_i - q_j| + batch_FE + e_ij

and A is fitted on e_ij only.

That handles *composition* confounding. It does NOT handle *assignment*
confounding: if organisers historically paired people they already expected
to succeed, the pairing indicator is endogenous and A absorbs the organisers'
priors. No regression fixes that from observational data. The fix is design,
not statistics — randomise a fraction of introductions within strata.
`randomisation_plan` builds that schedule.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Stage 1 — strip confounds
# ---------------------------------------------------------------------------

def _design(q_i, q_j, batch):
    q_i, q_j = np.asarray(q_i, float), np.asarray(q_j, float)
    cols = [np.ones(len(q_i)), q_i + q_j, np.abs(q_i - q_j)]
    if batch is not None:
        batch = np.asarray(batch)
        for b in sorted(set(batch.tolist()))[1:]:      # first level is reference
            cols.append((batch == b).astype(float))
    return np.column_stack(cols)


def residualize_outcomes(y, q_i, q_j, batch=None) -> dict:
    y = np.asarray(y, float)
    D = _design(q_i, q_j, batch)
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    return {"resid": resid, "coef": coef,
            "r2_controls": float(1 - (resid ** 2).sum() / ss) if ss > 0 else 0.0}


# ---------------------------------------------------------------------------
# Stage 2 — fit A
# ---------------------------------------------------------------------------

def _features(Z_i, Z_j) -> tuple[np.ndarray, np.ndarray]:
    """Phi[m] = vec(dd^T), so <A, dd^T> = Phi @ vec(A). `base` is what the
    identity already predicts: plain squared distance."""
    D = np.asarray(Z_i, float) - np.asarray(Z_j, float)
    Phi = np.einsum("mp,mq->mpq", D, D).reshape(len(D), D.shape[1] ** 2)
    return Phi, Phi @ np.eye(D.shape[1]).ravel()


def _ridge_gcv(Phi: np.ndarray, resid: np.ndarray, ridge: float):
    """Ridge coefficients with lambda by generalised cross-validation.

    A fixed ridge shrinks identically at 30 pairs and 3000, which is
    backwards: shrinkage should be heavy when the data cannot support the
    parameter count and light when it can.
    """
    m = Phi.shape[0]
    evals, evecs = np.linalg.eigh(Phi.T @ Phi)
    evals = np.maximum(evals, 0.0)
    rhs = evecs.T @ (Phi.T @ resid)
    proj = Phi @ evecs

    best, lam = np.inf, float(evals.max())
    for cand in max(float(evals.max()), 1e-12) * np.logspace(-6, 3, 50):
        pred = proj @ (rhs / (evals + cand))
        dof = float((evals / (evals + cand)).sum())
        gcv = float(((resid - pred) ** 2).mean()) / max(1.0 - dof / m, 1e-6) ** 2
        if gcv < best:
            best, lam = gcv, cand
    lam *= float(ridge)
    return evecs @ (rhs / (evals + lam)), lam, float((evals / (evals + lam)).sum())


def _fit_A(Phi: np.ndarray, base: np.ndarray, target: np.ndarray,
           p: int, ridge: float):
    """A = I + B, fitting B only to what the identity fails to explain.

    """
    coef, lam, edof = _ridge_gcv(Phi, target - base, ridge)
    B = coef.reshape(p, p)
    A = np.eye(p) + 0.5 * (B + B.T)

    vals, vecs = np.linalg.eigh(A)
    # Floor relatively, not at ~0. Annihilating a direction asserts the data
    # proved it irrelevant, which thin data never proves; compressing it says
    # the data found it less useful, which is what actually happened.
    floor = 1e-3 * max(float(vals.max()), 1e-12)
    clipped = int((vals < floor).sum())
    A = vecs @ np.diag(np.maximum(vals, floor)) @ vecs.T
    return A, lam, edof, clipped


def _cv_r2(Phi, base, target, p, ridge, folds, rng) -> float:
    """Held-out R^2 of the full predictor Phi @ vec(A) against `target`."""
    parts = np.array_split(rng.permutation(len(target)), folds)
    pred = np.zeros(len(target))
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        if len(tr) < p + 2:
            return -np.inf
        A, *_ = _fit_A(Phi[tr], base[tr], target[tr], p, ridge)
        pred[te] = Phi[te] @ A.ravel()
    ss = float(((target - target.mean()) ** 2).sum())
    return float(1 - ((target - pred) ** 2).sum() / ss) if ss > 0 else 0.0


def fit_productive_difference_metric(Z_i, Z_j, y, q_i, q_j, batch=None, ridge: float = 1.0,
                               folds: int = 5, n_perm: int = 200, alpha: float = 0.05,
                               seed: int = 0) -> dict:
    """Learn PSD A whose induced distance tracks residual pairing outcome.

    Z_i, Z_j : (m, p) embedded coordinates of each member of a realised pair
    y        : (m,) any numeric measure of what the pairing produced
    q_i, q_j : (m,) quality scalars, for confound control
    batch    : (m,) optional batch labels for fixed effects
    ridge    : multiplier on the GCV-selected lambda; raise to shrink harder

    `A` is safe to use directly: it is the identity unless the permutation
    test accepted it. `A_unvalidated` is exposed only for inspection.
    """
    Z_i = np.asarray(Z_i, float)
    m, p = Z_i.shape
    rng = np.random.default_rng(seed)

    r = residualize_outcomes(y, q_i, q_j, batch)
    Phi, base = _features(Z_i, Z_j)
    e = r["resid"]
    # Put the outcome on the scale of plain squared distance so that the
    # identity is a meaningful null model rather than an arbitrary one.
    target = base.mean() + (e / (np.std(e) or 1.0)) * (float(np.std(base)) or 1.0)

    A_raw, lam, edof, clipped = _fit_A(Phi, base, target, p, ridge)
    cv = _cv_r2(Phi, base, target, p, ridge, folds, rng)

    null = np.empty(n_perm)
    for t in range(n_perm):
        shuffled = base + (target - base)[rng.permutation(m)]
        null[t] = _cv_r2(Phi, base, shuffled, p, ridge, folds, rng)
    pval = float((null >= cv).sum() + 1) / (n_perm + 1)
    accepted = bool(pval <= alpha and cv > 0)

    # Only the SHAPE of A matters: the RBF bandwidth is set by the median
    # heuristic after A is applied, so any overall scaling is absorbed by sigma.
    A_shape = A_raw * (p / float(np.trace(A_raw)))
    A_out = A_shape if accepted else np.eye(p)
    vals, vecs = np.linalg.eigh(A_out)
    A_sqrt = vecs @ np.diag(np.sqrt(np.maximum(vals, 0.0))) @ vecs.T

    return {
        "A": A_out, "A_sqrt": A_sqrt, "A_unvalidated": A_shape,
        "accepted": accepted, "p_value": pval,
        "cv_r2": cv, "null_r2_95th": float(np.quantile(null, 0.95)),
        "n_pairs": m, "ridge_lambda": lam, "effective_dof": edof,
        "eigenvalues_clipped": clipped, "controls_r2": r["r2_controls"],
        "shape_deviation_from_identity": float(np.linalg.norm(A_shape - np.eye(p)) / np.sqrt(p)),
        "warnings": _warn(m, p, r["r2_controls"], accepted, pval),
    }


def _warn(m: int, p: int, controls_r2: float, accepted: bool, pval: float) -> list[str]:
    w = []
    if not accepted:
        w.append(f"No complementarity signal survived validation (permutation "
                 f"p={pval:.3f}). Returning the identity — plain diversity. That is "
                 f"the correct outcome when the data cannot support a learned metric.")
    if m < 10 * p:
        w.append(f"{m} pairs for {p*(p+1)//2} free parameters. Want at least {10*p}.")
    if controls_r2 > 0.5:
        w.append(f"Quality and batch alone explain {controls_r2:.0%} of outcome "
                 f"variance; little is left for complementarity to claim.")
    if accepted:
        w.append("Observational pairings: A cannot separate complementarity from "
                 "organisers' prior beliefs about who would work well together. "
                 "Randomise some introductions before relying on it.")
    return w


# ---------------------------------------------------------------------------
# Is a difference metric even the right family?
# ---------------------------------------------------------------------------

def _pair_features(Z_i, Z_j):
    """General symmetric pair model.

    Note that (z_i - z_j)(z_i - z_j)^T = [z_iz_i^T + z_jz_j^T] - [z_iz_j^T +
    z_jz_i^T], so the difference metric is exactly the RESTRICTION of the
    general model in which the two blocks carry coefficients A and -A. That
    makes the comparison a properly nested specification test rather than a
    contest between unrelated models.
    """
    Z_i, Z_j = np.asarray(Z_i, float), np.asarray(Z_j, float)
    same = (np.einsum("mp,mq->mpq", Z_i, Z_i) + np.einsum("mp,mq->mpq", Z_j, Z_j))
    cross = (np.einsum("mp,mq->mpq", Z_i, Z_j) + np.einsum("mp,mq->mpq", Z_j, Z_i))
    m, p, _ = same.shape
    return np.hstack([same.reshape(m, p * p), cross.reshape(m, p * p)])


def _cv_r2_generic(Phi, base, target, ridge, folds, rng) -> float:
    parts = np.array_split(rng.permutation(len(target)), folds)
    pred = np.zeros(len(target))
    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        if len(tr) < Phi.shape[1] // 4 + 2:
            return -np.inf
        coef, *_ = _ridge_gcv(Phi[tr], (target - base)[tr], ridge)
        pred[te] = base[te] + Phi[te] @ coef
    ss = float(((target - target.mean()) ** 2).sum())
    return float(1 - ((target - pred) ** 2).sum() / ss) if ss > 0 else 0.0


def specification_test(Z_i, Z_j, y, q_i, q_j, batch=None, ridge: float = 1.0,
                       folds: int = 5, margin: float = 0.05, seed: int = 0) -> dict:
    """Does the difference-metric restriction cost anything on this data?

    Fits the restricted difference model and the general symmetric bilinear
    pair model on identical folds. If the general model wins by more than
    `margin` in held-out R^2, compatibility here is position-dependent —
    "builder + seller works, seller + domain expert does not" — and no amount
    of tuning A will capture it. That is the signal to go collect randomised
    interaction data and fit a real compatibility function, not to keep
    refining the metric.
    """
    Z_i = np.asarray(Z_i, float)
    p = Z_i.shape[1]
    rng = np.random.default_rng(seed)

    r = residualize_outcomes(y, q_i, q_j, batch)
    Phi_d, base = _features(Z_i, Z_j)
    e = r["resid"]
    target = base.mean() + (e / (np.std(e) or 1.0)) * (float(np.std(base)) or 1.0)

    Phi_g = _pair_features(Z_i, Z_j)
    base_g = Phi_g @ np.concatenate([np.eye(p).ravel(), -np.eye(p).ravel()])

    r2_diff = _cv_r2_generic(Phi_d, base, target, ridge, folds,
                             np.random.default_rng(seed))
    r2_gen = _cv_r2_generic(Phi_g, base_g, target, ridge, folds,
                            np.random.default_rng(seed))
    gap = r2_gen - r2_diff
    return {
        "cv_r2_difference_metric": r2_diff,
        "cv_r2_general_bilinear": r2_gen,
        "gap": float(gap),
        "difference_metric_adequate": bool(gap <= margin),
        "verdict": ("a difference metric fits as well as the general model — "
                    "the restriction costs nothing here"
                    if gap <= margin else
                    "compatibility looks position-dependent: the general pair model "
                    "beats the difference metric by "
                    f"{gap:.3f} held-out R^2. A single distance cannot represent "
                    "this; collect randomised interaction data and fit a "
                    "compatibility function instead."),
    }


# ---------------------------------------------------------------------------
# The only real fix for assignment confounding
# ---------------------------------------------------------------------------

def randomisation_plan(ids, coords, frac: float = 0.15, n_strata: int = 4,
                       seed: int = 0) -> list[tuple]:
    """Randomised introductions, stratified by position in the direction space.

    Stratifying keeps randomised pairs plausible enough that members actually
    engage; the within-stratum randomisation is what makes the resulting
    outcomes usable for causal estimation rather than correlation. Runs
    alongside normal curated pairing — a supplement, not a replacement.
    """
    rng = np.random.default_rng(seed)
    Z = np.asarray(coords, float)
    axis = Z @ np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
    plan = []
    for s in np.array_split(np.argsort(axis), n_strata):
        s = rng.permutation(s)
        k = max(2, int(len(s) * frac) // 2 * 2)
        plan += [(ids[a], ids[b]) for a, b in zip(s[:k:2], s[1:k:2])]
    return plan


# Old name kept so existing callers do not break. The new name is the accurate
# one: what is learned is which kinds of DIFFERENCE have been productive, not
# an arbitrary compatibility function.
fit_complementarity_metric = fit_productive_difference_metric
