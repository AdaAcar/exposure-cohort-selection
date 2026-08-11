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
    (Shrout & Fleiss 1979). Requires a complete matrix.

    Also returns the residual mean square (`mse`), its sum of squares
    (`ss_resid`) and degrees of freedom (`df`) — the same two-way model's
    MSE term, computed here in any case to get ICC. This is the ABSOLUTE,
    leniency-removed rater-error variance the noise-calibration estimator in
    this module uses (see `calibrate_noise_model`): a reliability RATIO like
    ICC or alpha depends on the between-unit spread of whatever sample
    produced it, so the same true error variance yields a different ICC on
    a widely-spread sample than on a narrow one. sqrt(mse) does not have
    that problem — it is on the rating scale itself.
    """
    R = np.asarray(ratings, float)
    R = R[~np.isnan(R).any(axis=1)]
    n, k = R.shape
    if n < 2 or k < 2:
        return {"icc_2_1": float("nan"), "icc_2_k": float("nan"), "n": int(n), "k": int(k),
                "mse": float("nan"), "ss_resid": float("nan"), "df": 0}

    grand = R.mean()
    MSR = k * ((R.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    MSC = n * ((R.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = R - R.mean(axis=1, keepdims=True) - R.mean(axis=0, keepdims=True) + grand
    df = (n - 1) * (k - 1)
    ss_resid = float((resid ** 2).sum())
    MSE = ss_resid / df

    den1 = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    den_k = MSR + (MSC - MSE) / n
    return {"icc_2_1": float((MSR - MSE) / den1) if den1 else float("nan"),
            "icc_2_k": float((MSR - MSE) / den_k) if den_k else float("nan"),
            "n": int(n), "k": int(k),
            "mse": float(MSE), "ss_resid": ss_resid, "df": int(df)}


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
        stats = icc(R)
        per_item[it] = {"alpha": round(krippendorff_alpha(R, list(levels)), 3),
                        **{k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in stats.items()},
                        "sigma_hat": (round(float(np.sqrt(stats["mse"])), 3)
                                     if stats["df"] else None),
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


# ---------------------------------------------------------------------------
# Stage-C reviewer-noise calibration
# ---------------------------------------------------------------------------
#
# decision_stability() perturbs direction scores and (through the quality
# items) log q with a declared sd. That sd is a claim about how much one
# rater's rating of one cell would have differed from another equally
# qualified rater's, net of systematic leniency — an absolute error scale on
# the rating itself, not a reliability RATIO. ICC and alpha are ratios: at a
# FIXED true error variance they read differently on a widely-spread
# calibration sample than on a narrow one, so plugging either straight into
# a noise sd would make the noise model a function of who happened to be
# double-scored. sqrt(residual mean square) from the same two-way model does
# not have that problem, which is why `calibrate_noise_model` below uses it
# and treats alpha/ICC as a cross-check, reported but not consumed.
#
# The other failure this guards against is closer to home: `out/audit.jsonl`
# in this repository has 793 (applicant, item) pairs re-submitted by the
# SAME reviewer, and all 793 are byte-identical every time — the UI re-POSTs
# the whole form on every save. A naive estimator run on that log would
# report sigma_hat = 0 and calibration would present a "settled" cohort that
# is really an artefact of how the web app happens to send data. Two design
# choices exist entirely because of that: calibration never reads score
# history (only independently-supplied review sheets, the same format
# `reliability_report` already reads), and `disagreement_rate` is a hard
# gate, not a diagnostic — real double-blind rating on an ordinal rubric
# essentially never produces exact agreement on every cell.

CALIBRATION_ESTIMATION_METHOD = (
    "two-way random-effects residual mean square (the Shrout-Fleiss ICC(2,1) "
    "model's MSE term), rater leniency removed by the row/column means, "
    "pooled across direction items by residual degrees of freedom"
)

FALLBACK_REASONS = {
    "no_calibration_data": "no dual-review calibration input was supplied",
    "single_rater": "fewer than the required number of independently completed "
                    "review sheets were supplied",
    "blindness_not_attested": "independent, blind rating was not explicitly "
                              "attested — this cannot be inferred from the data",
    "insufficient_double_scored": "fewer applicants were completely double-scored "
                                  "than the minimum required",
    "implausible_agreement": "disagreement between raters was at or below the "
                             "floor that separates genuine agreement from "
                             "duplicated or non-independent submissions",
    "malformed_calibration_input": "the supplied review sheets could not be read",
}


def _item_matrix(sheets: list[dict], ids: list[str], item: str) -> np.ndarray:
    return np.array([[s[u][item] for s in sheets] for u in ids], float)


def _within_applicant_error_correlation(dir_cells: np.ndarray) -> float | None:
    """rho in e_urj = sqrt(rho)*h_uj + sqrt(1-rho)*eps_urj (halo-correlated
    error across direction items), from paired differences. Two raters only;
    `dir_cells` is (n_double_scored, n_direction_items, 2).

    D_uj = Y_u1j - Y_u2j = (b_1j - b_2j) + (e_u1j - e_u2j). Centring on j
    removes the leniency contrast. Cov(D_j, D_j') across applicants estimates
    2*rho*sigma_j*sigma_j' (cross-rater terms vanish under independence), so
    corr(D_j, D_j') = rho directly, regardless of how sigma varies by item —
    diagnostic only; see the escalation trigger in decision_stability's noise
    model documentation before ever consuming this for a correlated draw.
    """
    if dir_cells.shape[2] != 2 or dir_cells.shape[0] < 3:
        return None
    D = dir_cells[:, :, 0] - dir_cells[:, :, 1]
    D = D - D.mean(axis=0, keepdims=True)
    C = np.cov(D, rowvar=False)
    d = np.sqrt(np.maximum(np.diag(C), 0))
    denom = np.outer(d, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(denom > 0, C / denom, np.nan)
    off = corr[~np.eye(len(d), dtype=bool)]
    off = off[np.isfinite(off)]
    return round(float(np.clip(off.mean(), 0.0, 1.0)), 3) if off.size else None


def calibrate_noise_model(sheet_paths: list[str], rubric, *,
                          attested_independent: bool = False,
                          sampling: str = "unknown",
                          min_double_scored: int = 20,
                          min_raters: int = 2,
                          min_disagreement_rate: float = 0.05,
                          n_bootstrap: int = 500,
                          seed: int = 0,
                          levels=(0, 1, 2, 3, 4)) -> dict:
    """Estimate Stage-C reviewer-noise sd from independent dual-review sheets.

    `sheet_paths` are completed review sheets in the same format
    `reliability_report` reads (one per independent rater). Returns a report
    with `provenance` in {"reviewer_disagreement", "asserted"}. Every gate
    below must pass for calibration to activate; the first one that fails
    determines `fallback_reason`, and calibration falls back EXPLICITLY —
    it never silently substitutes a weak estimate for the asserted default:

      - at least `min_raters` distinct completed sheets
      - `attested_independent` is explicitly True — blindness of the second
        rating cannot be inferred from the data itself, so it is never
        assumed
      - at least `min_double_scored` applicants have every direction and
        quality item present in every sheet
      - the observed disagreement rate on direction items is at least
        `min_disagreement_rate` — see the module-level note above on why
        this is a hard gate rather than a diagnostic

    Direction items get one pooled scalar sd (`direction.sigma_hat`), with
    per-item sd reported only as a diagnostic (see decision_stability's
    module docs for the escalation trigger to a per-direction vector).
    Quality items each get their own sd (`quality.per_item_sd`); propagating
    those through Rubric.quality_scalar into a per-applicant log-q sd is
    `robust._quality_log_sd_vector`'s job, not this function's — this
    function only measures rater disagreement, applicant scores are never
    read or touched here.
    """
    n_raters = len(sheet_paths)
    dir_items = rubric.direction_keys
    qual_items = rubric.quality_keys
    items = dir_items + qual_items

    def fallback(reason: str, **extra) -> dict:
        return {"provenance": "asserted", "fallback_reason": reason,
                "fallback_detail": FALLBACK_REASONS[reason],
                "n_raters": n_raters,
                "independent_rating_attested": bool(attested_independent),
                "sampling": sampling, "n_double_scored": extra.pop("n_double_scored", 0),
                **extra}

    if n_raters < min_raters:
        return fallback("single_rater")
    if not attested_independent:
        return fallback("blindness_not_attested")

    try:
        sheets = [_read_sheet(p, items) for p in sheet_paths]
        sets = [set(s) for s in sheets]
        shared = sorted(set.intersection(*sets)) if sets else []
        complete_ids = [u for u in shared
                        if all(not np.isnan(s[u][it]) for s in sheets for it in items)]
    except Exception as exc:
        return fallback("malformed_calibration_input", error=str(exc))

    n_double = len(complete_ids)
    if n_double < min_double_scored:
        return fallback("insufficient_double_scored", n_double_scored=n_double)

    dir_cells = np.stack([_item_matrix(sheets, complete_ids, it) for it in dir_items],
                         axis=1)                                    # (n, 8, k)
    flat = dir_cells.reshape(-1, n_raters)
    disagreement_rate = float((flat.max(axis=1) != flat.min(axis=1)).mean())
    if disagreement_rate < min_disagreement_rate:
        return fallback("implausible_agreement", n_double_scored=n_double,
                        disagreement_rate=round(disagreement_rate, 4))

    # -- per-item stats, both instruments, on the SAME complete_ids ----------
    per_item = {}
    for j, it in enumerate(dir_items):
        R = dir_cells[:, j, :]
        per_item[it] = {"alpha": krippendorff_alpha(R, list(levels)), **icc(R)}
    for it in qual_items:
        R = _item_matrix(sheets, complete_ids, it)
        per_item[it] = {"alpha": krippendorff_alpha(R, list(levels)), **icc(R)}

    ss_dir = sum(per_item[it]["ss_resid"] for it in dir_items)
    df_dir = sum(per_item[it]["df"] for it in dir_items)
    sigma_dir = float(np.sqrt(ss_dir / df_dir)) if df_dir > 0 else float("nan")

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_double, n_double)
        ss_b = df_b = 0.0
        for j in range(len(dir_items)):
            st = icc(dir_cells[idx, j, :])
            if st["df"] > 0:
                ss_b += st["ss_resid"]
                df_b += st["df"]
        if df_b > 0:
            boot.append(float(np.sqrt(ss_b / df_b)))
    boot_arr = np.array(boot) if boot else np.array([sigma_dir])
    if len(boot_arr) > 1:
        ci = [round(float(np.percentile(boot_arr, 2.5)), 4),
              round(float(np.percentile(boot_arr, 97.5)), 4)]
    else:
        ci = [round(sigma_dir, 4), round(sigma_dir, 4)]

    per_dir_sd = {it: (round(float(np.sqrt(per_item[it]["mse"])), 4)
                       if per_item[it]["df"] else None) for it in dir_items}
    finite = [v for v in per_dir_sd.values() if v]
    ratio_max_min = round(max(finite) / min(finite), 2) if finite and min(finite) > 0 else None

    rater_means = [float(np.nanmean([[s[u][it] for it in items] for u in complete_ids]))
                   for s in sheets]

    return {
        "provenance": "reviewer_disagreement",
        "fallback_reason": None,
        "estimation_method": CALIBRATION_ESTIMATION_METHOD,
        "n_double_scored": n_double,
        "n_raters": n_raters,
        "independent_rating_attested": True,
        "sampling": sampling,
        "disagreement_rate": round(disagreement_rate, 4),
        "leniency_spread": round(max(rater_means) - min(rater_means), 4),
        "within_applicant_error_correlation": _within_applicant_error_correlation(dir_cells),
        "direction": {
            "sigma_hat": round(sigma_dir, 4),
            "sigma_ci95": ci,
            "residual_df": int(df_dir),
            "n_bootstrap": len(boot_arr),
            "per_direction_sd": per_dir_sd,
            "per_direction_ratio_max_min": ratio_max_min,
            "alpha_by_item": {it: round(per_item[it]["alpha"], 3) for it in dir_items},
            "icc_2_1_by_item": {it: round(per_item[it]["icc_2_1"], 3) for it in dir_items},
        },
        "quality": {
            "per_item_sd": {it: (round(float(np.sqrt(per_item[it]["mse"])), 4)
                                 if per_item[it]["df"] else None) for it in qual_items},
            "alpha_by_item": {it: round(per_item[it]["alpha"], 3) for it in qual_items},
            "icc_2_1_by_item": {it: round(per_item[it]["icc_2_1"], 3) for it in qual_items},
            "n_by_item": {it: per_item[it]["n"] for it in qual_items},
        },
    }
