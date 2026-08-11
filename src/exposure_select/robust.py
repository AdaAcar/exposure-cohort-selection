"""Stage C — decision stability, and cohort counterfactuals.

    K  --(composition)-->  25

The optimiser itself is unchanged. What changes is what gets reported.

A single deterministic list of 25 names implies a precision this pipeline does
not have. The inputs are ordinal reviewer judgements with measurable
disagreement, a covariance estimated from ~n rows, and a kernel bandwidth set by
a heuristic. Presenting one answer as *the* answer hides all of that.

So the selection is rerun many times with the INPUTS perturbed and the MODEL
HELD FIXED, and the output is an inclusion frequency per applicant:

    f_i = (1/B) sum_b 1{ i in S^(b) }

    stable admits    in almost every draw — noise alone will not move them
    contested        in some draws — genuinely competing for the last seats
    rarely selected  seldom in, but worth seeing before the batch closes

WHAT THIS DELIBERATELY NO LONGER DOES
-------------------------------------
It used to also vary the ordinal coding, the intensity coordinate, soft
normalisation and the shrinkage target inside the same average. Those are not
uncertainty about the inputs — they are alternative models. Mixing them
produced a number that was part "the reviewers might have scored differently"
and part "we might have built a different geometry", with an implicit and
undefended prior over model families supplying the mixing weights (0.75 for
intensity-on, uniform over four codings, and so on: numbers nobody chose). The
two questions are now answered separately; see sensitivity.py.

That change is not cosmetic. Under the old design the soft-normalisation arm
also inherited a bandwidth computed under a different embedding, which drove the
kernel to the identity and silently turned a quarter of the draws into ranking
by quality. Holding the family fixed and scaling the bandwidth relative to each
draw's own median heuristic removes both defects at once.

HOW MUCH TO BELIEVE f_i
-----------------------
Exactly as much as the declared noise model, which is reported next to it and is
currently ASSERTED rather than measured. `direction_score_sd` dominates how
diffuse the answer looks — at 0 it is the bandwidth alone and most seats are
settled, at the asserted 0.5 rubric points per item most seats are not — and
nobody has yet checked it against what reviewers actually disagree by. Until
that happens, a diffuse result is a statement about an assumption, and the tie
diagnostic below is there to say whether the pool's marginal seats are close
enough for that assumption to matter.

f_i is not a probability of admission. It is not a rank. It says how much of
the declared input noise would have to break a candidate's way — a question that
has an answer, unlike "why is 26 below 25".
"""

from __future__ import annotations

import numpy as np

from .geometry import embed, shrink_covariance
from .measurement import jaccard
from .select import faultline_strength, select_batch

# The model family held fixed across every draw. It is expressed as "the
# defaults of select_batch", which is what pipeline.stage_c calls to produce the
# recommendation — so the draws and the recommendation cannot drift apart.
FIXED_SPECIFICATION = {
    "coding": "linear",
    "include_intensity": True,
    "soft_normalise": True,
    "shrinkage": "analytic (bootstrapped per draw)",
    "kernel": "rbf_median_heuristic",
    "zero_scheme": "multiplicative",
}


def _cfg(rubric):
    return getattr(rubric, "decision_stability", {}) or {}


def _bootstrap_shrinkage_alpha(Z: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Sampling distribution of the analytic shrinkage intensity.

    alpha is estimated from the pool, so it carries estimation error, and
    pretending it is known exactly understates how much the whitening could have
    differed. Resampling applicants is the honest representation of that error.

    This REPLACES the per-draw analytic estimate rather than stacking on top of
    it. Re-estimating alpha inside a draw whose scores are already jittered, and
    then also perturbing it, would count the same noise twice. The old code
    instead drew alpha from Uniform(0.1, 0.9) three times in ten, which is not
    an estimation error distribution at all — it is a wide arbitrary interval
    with no relation to how well alpha is actually pinned down.
    """
    n = len(Z)
    return np.array([shrink_covariance(Z[rng.integers(0, n, n)], None)[1]
                     for _ in range(n_boot)], dtype=float)


def _tie_diagnostic(q: np.ndarray, k: int, quality_log_sd,
                    provenance: str = "asserted") -> dict:
    """Is a diffuse result the model's fault, or the pool's?

    If the applicants either side of the last seat are separated by less than
    the measurement noise, no analysis can settle that seat, and the honest
    reading of a low inclusion frequency is "these people are tied", not
    "the model is unsure". Reported on q alone, which is only part of the
    objective — the novelty term also moves seats — so it is a lower bound on
    how tied the boundary is, not the whole decision margin.

    `quality_log_sd` may be a scalar (asserted, uniform across applicants) or
    a per-applicant array (calibrated, via `_quality_log_sd_vector`) — either
    way, the value AT the boundary applicant is what is used, so a calibrated
    pool where some applicants carry more rubric uncertainty than others is
    read at the number that actually applies to seat k, not a pool average.
    """
    n = len(q)
    if n <= k or k < 1:
        return {"applicable": False,
                "note": f"pool of {n} for {k} seats — no boundary to be tied at"}
    order = np.argsort(q)[::-1]
    boundary_idx = int(order[k - 1])
    boundary = float(q[boundary_idx])
    sd_arr = np.broadcast_to(np.asarray(quality_log_sd, float), q.shape)
    sd_at_boundary = float(sd_arr[boundary_idx])
    # First-order sd of a lognormal perturbation of q at the boundary value.
    noise_sd = boundary * sd_at_boundary
    within = int(np.sum(np.abs(q - boundary) <= noise_sd))
    word = "measured" if provenance == "reviewer_disagreement" else "declared"
    return {
        "applicable": True,
        "quality_at_seat_k": round(boundary, 4),
        "quality_gap_at_seat_k": round(float(q[order[k - 1]] - q[order[k]]), 4),
        "quality_log_sd_at_seat_k": round(sd_at_boundary, 4),
        "declared_quality_noise_sd_at_seat_k": round(noise_sd, 4),
        "n_within_one_noise_sd_of_seat_k": within,
        "note": (f"Applicants whose quality sits within one {word} noise sd of the "
                 "last seat. When this is large the marginal seats are ties in the "
                 "pool itself, and a diffuse inclusion frequency is reporting that "
                 "fact rather than a defect in the model. Computed on q alone; the "
                 "novelty term moves seats too, so treat it as a lower bound."),
    }


def _quality_log_sd_vector(quality_items: list[dict], rubric,
                           per_item_sd: dict) -> np.ndarray:
    """Per-applicant sd of log q, propagated from per-quality-item rater
    disagreement through Rubric.quality_scalar's weighted geometric mean by
    the delta method:

        log q_i = log(MAX_SCORE) + sum_k (w_k/W) * [log(v_ik+eps) - log(MAX_SCORE+eps)]
        d(log q_i)/d(v_ik) = (w_k/W) / (v_ik + eps)
        Var(log q_i) ~= sum_k [ d(log q_i)/d(v_ik) ]^2 * sigma_k^2

    Uses the SAME weights and eps as Rubric.quality_scalar — this measures
    uncertainty propagation through the existing aggregation, it does not
    define a new one. `quality_items` is the list of raw per-applicant
    quality-item score dicts (`a.quality`), in the same order as `q`; scores
    themselves are only read here, never written. MAX_SCORE cancels out of
    the derivative, so it does not appear below.
    """
    w = rubric.policy["quality_weights"]
    W = sum(w.values()) or 1.0
    eps = 0.25
    out = np.zeros(len(quality_items))
    for i, scores in enumerate(quality_items):
        var = 0.0
        for k, wk in w.items():
            v = float(scores.get(k, 0) or 0)
            sk = per_item_sd.get(k)
            if sk is None:
                continue
            var += ((wk / W) / (v + eps)) ** 2 * float(sk) ** 2
        out[i] = np.sqrt(var)
    return out


def decision_stability(X, q, rubric, k: int = 25, n_draws: int | None = None,
                       preselected=None, excluded=None, seed: int = 0,
                       reference_cohort: list[int] | None = None,
                       quality_items: list[dict] | None = None) -> dict:
    """Rerun selection under input noise with the model family held fixed.

    Perturbed: direction scores, the quality scalar, the shrinkage intensity
    (through its bootstrap distribution) and the kernel bandwidth (modestly, and
    relative to each draw's OWN median heuristic).

    Held fixed: ordinal coding, intensity coordinate, soft normalisation, zero
    replacement scheme — i.e. everything that makes this one model rather than a
    family of them. Those are answered by sensitivity.specification_sensitivity.

    There is deliberately no `base_kwargs`: the family is held fixed by not
    passing anything, so it cannot be varied by a caller without editing this
    function.

    Locks and exclusions are honoured in every draw — a reviewer's decision is
    not something to be uncertain about — which makes their frequency 1.0 or 0.0
    by construction rather than by estimation. They are listed separately under
    `fixed_by_reviewer` so nobody reads a constraint as a finding.

    THE NOISE MAGNITUDE ITSELF: ASSERTED VS CALIBRATED
    ----------------------------------------------------
    `rubric.calibration` (see `reliability.calibrate_noise_model`) is a
    COMPUTED artefact, never loaded from rubric.yaml by `load_rubric` — a
    caller (`Pipeline.calibrate`) attaches it explicitly once dual-review
    data pass every sufficiency gate. When it is absent, or present with
    `provenance == "asserted"`, this function behaves exactly as before:
    the direction sd and the quality log-sd are the constants in
    `rubric.decision_stability`, asserted rather than measured. When it is
    present with `provenance == "reviewer_disagreement"`, the direction sd
    becomes the calibrated pooled scalar `sigma_hat`, and — only if the
    caller also supplies `quality_items` (the raw per-applicant quality-item
    scores, e.g. `[dict(a.quality) for a in pool]`, the same list
    `specification_sensitivity` already takes) — the quality log-sd becomes
    a PER-APPLICANT vector propagated through `Rubric.quality_scalar` by
    `_quality_log_sd_vector`. Calibration is never per-direction and never a
    covariance: see this module's history for why a scalar direction sd is
    the smallest model the data actually support, and the escalation
    triggers (`per_direction_ratio_max_min >= 2` at `n_double_scored >= 50`,
    `within_applicant_error_correlation > 0.5`) that would change that.
    """
    cfg = _cfg(rubric)
    n_draws = int(n_draws or cfg.get("n_draws", 200))
    bw_log_sd = float(cfg.get("bandwidth_log_sd", 0.10))
    n_boot = int(cfg.get("n_bootstrap", 200))
    hi = float(cfg.get("stable_admit", 0.85))
    lo = float(cfg.get("contested_floor", 0.10))

    X = np.asarray(X, float)
    q = np.asarray(q, float)
    n = len(q)
    k = min(k, n)

    cal = dict(getattr(rubric, "calibration", None) or
              {"provenance": "asserted", "fallback_reason": "no_calibration_data",
               "fallback_detail": "no dual-review calibration input was supplied",
               "n_double_scored": 0, "n_raters": 0,
               "independent_rating_attested": False})
    cal_active = cal.get("provenance") == "reviewer_disagreement"

    asserted_dir_sd = float(cfg.get("direction_score_sd", 0.5))
    asserted_dir_provenance = str(cfg.get("direction_score_sd_provenance", "asserted"))
    if cal_active:
        dir_sd = float(cal["direction"]["sigma_hat"])
        dir_provenance = "reviewer_disagreement"
    else:
        dir_sd = asserted_dir_sd
        dir_provenance = asserted_dir_provenance

    asserted_q_log_sd = float(cfg.get("quality_log_sd", 0.0625))
    q_cal_active = cal_active and quality_items is not None
    if q_cal_active:
        q_sd = _quality_log_sd_vector(quality_items, rubric, cal["quality"]["per_item_sd"])
        q_log_sd_provenance = "reviewer_disagreement"
    else:
        q_sd = np.full(n, asserted_q_log_sd)
        q_log_sd_provenance = "asserted"

    rng = np.random.default_rng(seed)

    if reference_cohort is None:
        ref, _, _ = select_batch(X, q, k=k, preselected=preselected, excluded=excluded)
        reference_cohort = ref
    reference_cohort = sorted(int(i) for i in reference_cohort)

    emb = embed(X)
    alpha_hat = float(emb["shrinkage_alpha"])
    boot = _bootstrap_shrinkage_alpha(emb["ilr"], n_boot, rng)

    counts = np.zeros(n)
    runs: list[list[int]] = []
    # Realised sd of the actual clipped direction-score perturbation, pooled
    # over every cell and every draw — reported alongside the nominal dir_sd
    # rather than used to rescale it. On a pool with cells at the 0/4
    # boundary, clip(X + N(0, dir_sd), 0, 4) is not mean-preserving and its
    # realised sd runs below the nominal one; see the noise-model docs.
    diff_sum = 0.0
    diff_sumsq = 0.0
    diff_n = 0
    for _ in range(n_draws):
        noise = rng.normal(0, dir_sd, X.shape)
        Xb = np.clip(X + noise, 0, 4)
        diff = Xb - X
        diff_sum += float(diff.sum())
        diff_sumsq += float((diff ** 2).sum())
        diff_n += diff.size
        qb = q * np.exp(rng.normal(0, 1, q.shape) * q_sd)
        alpha_b = float(boot[rng.integers(len(boot))])
        scale_b = float(np.exp(rng.normal(0, bw_log_sd)))
        # Every other argument is left at its default ON PURPOSE: those defaults
        # are the fixed specification, and not passing them is the strongest
        # available guarantee that this draw is the same model as the
        # recommendation.
        sel, _, _ = select_batch(Xb, qb, k=k, shrinkage_alpha=alpha_b,
                                 sigma_scale=scale_b, preselected=preselected,
                                 excluded=excluded)
        counts[sel] += 1
        runs.append(sel)

    realised_dir_sd = (float(np.sqrt(max(diff_sumsq / diff_n - (diff_sum / diff_n) ** 2, 0.0)))
                       if diff_n else 0.0)

    p = counts / n_draws
    se = np.sqrt(np.maximum(p * (1.0 - p), 0.0) / n_draws)

    # Symmetric mean pairwise Jaccard. The old statistic compared every run with
    # run 0, which by the old grid was always the narrowest bandwidth — an
    # arbitrary anchor presented as an average. Subsampled so the pair count
    # stays bounded as n_draws grows.
    step = max(1, len(runs) // 60)
    sample = runs[::step][:60]
    pairs = [jaccard(a, b) for i, a in enumerate(sample) for b in sample[i + 1:]]

    stable = sorted(int(i) for i in np.flatnonzero(p >= hi))
    consensus = sorted(int(i) for i in np.argsort(-p, kind="stable")[:k].tolist())
    locked = sorted(int(i) for i in (preselected or []))
    excl = sorted(int(i) for i in (excluded or []))

    if dir_provenance == "reviewer_disagreement":
        n_dbl, n_rtr = cal["n_double_scored"], cal["n_raters"]
        dir_caveat = (f"This direction-score noise model is MEASURED from reviewer "
                     f"disagreement: {n_dbl} independently double-scored applicants "
                     f"across {n_rtr} raters ({cal['estimation_method']}). sigma_hat="
                     f"{dir_sd:.4f}, 95% bootstrap CI {cal['direction']['sigma_ci95']}. "
                     f"Inclusion frequency remains conditional on this estimate and on "
                     f"the fixed model specification — it is not an empirically "
                     f"calibrated probability, and not a probability of admission.")
    else:
        reason = cal.get("fallback_detail")
        dir_caveat = ("This noise model is declared, not estimated from reviewer "
                     "data. Inclusion frequency is conditional on it and is not "
                     "empirically calibrated."
                     + (f" Calibration from supplied dual-review data was attempted "
                        f"and did not activate: {reason}."
                        if cal.get("fallback_reason") not in (None, "no_calibration_data")
                        else ""))

    return {
        "analysis": "decision_stability",
        "version": "v1",
        "question": ("How stable is the recommended cohort under plausible "
                     "measurement and estimation noise, holding the model "
                     "specification fixed?"),
        "specification": dict(FIXED_SPECIFICATION),
        "n_draws": n_draws,
        "seed": seed,
        "noise_model": {
            "direction_score_sd": round(dir_sd, 4),
            "direction_score_sd_units": "rubric points, per direction item",
            "direction_score_sd_provenance": dir_provenance,
            "realised_direction_score_sd": round(realised_dir_sd, 4),
            "quality_log_sd": {
                "provenance": q_log_sd_provenance,
                "per_applicant": bool(q_cal_active),
                "value": (None if q_cal_active else round(asserted_q_log_sd, 4)),
                "median": round(float(np.median(q_sd)), 4),
                "min": round(float(q_sd.min()), 4),
                "max": round(float(q_sd.max()), 4),
            },
            "bandwidth_log_sd": bw_log_sd,
            "bandwidth_is_relative_to": "each draw's own median-heuristic bandwidth",
            "shrinkage_alpha": {
                "method": "bootstrap over resampled applicants",
                "alpha_hat": round(alpha_hat, 4),
                "bootstrap_sd": round(float(boot.std(ddof=1)) if len(boot) > 1 else 0.0, 4),
                "n_bootstrap": n_boot},
            "caveat": dir_caveat,
            "calibration": cal,
        },
        "inclusion_frequency": {int(i): round(float(v), 3) for i, v in enumerate(p)},
        "monte_carlo_se": {int(i): round(float(v), 4) for i, v in enumerate(se)},
        "stable_admits": stable,
        "contested": sorted(int(i) for i in np.flatnonzero((p < hi) & (p >= lo))),
        "rarely_selected": sorted(int(i) for i in np.flatnonzero((p < lo) & (p > 0))),
        "never_selected": sorted(int(i) for i in np.flatnonzero(p == 0)),
        "seats_contested": max(0, k - len(stable)),
        "mean_pairwise_jaccard": round(float(np.mean(pairs)), 3) if pairs else 1.0,
        "n_draws_compared_pairwise": len(sample),
        "stability_consensus_cohort": consensus,
        "reference_cohort": reference_cohort,
        "fixed_by_reviewer": {"locked": locked, "excluded": excl},
        "tie_diagnostic": _tie_diagnostic(q, k, q_sd, provenance=q_log_sd_provenance),
        "stability_threshold_observed": {"threshold": hi, "n_clearing": len(stable),
                                         "seats": k, "pool": n},
        "framing": ("Inclusion frequency is the share of draws in which an applicant "
                    "was selected, under the fixed specification above and the "
                    "declared noise model. It is not a probability of admission, not "
                    "a rank, and says nothing about whether the specification itself "
                    "is right — that is specification sensitivity."),
    }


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


def classify_stability(result: dict, ids: list[str]) -> dict:
    """Turn index-keyed decision-stability results into rows a UI can render.

    Every row carries its Monte-Carlo standard error alongside the frequency,
    because "0.86 +/- 0.02" and "0.86 +/- 0.15" are different claims about the
    same threshold and the UI should not be able to show one as the other.
    """
    f = result["inclusion_frequency"]
    se = result["monte_carlo_se"]
    locked = set(result["fixed_by_reviewer"]["locked"])
    excluded = set(result["fixed_by_reviewer"]["excluded"])

    def rows(key):
        return sorted(({"id": ids[i], "index": i, "f": f[i], "se": se[i],
                        "fixed": ("locked" if i in locked else
                                  "excluded" if i in excluded else "")}
                       for i in result[key]), key=lambda r: (-r["f"], r["id"]))

    return {
        "stable_admits": rows("stable_admits"),
        "contested": rows("contested"),
        "rarely_selected": rows("rarely_selected"),
        "seats_contested": result["seats_contested"],
        "stability_consensus_cohort": [ids[i] for i in result["stability_consensus_cohort"]],
        "fixed_by_reviewer": {"locked": [ids[i] for i in sorted(locked)],
                              "excluded": [ids[i] for i in sorted(excluded)]},
    }


def classify_specifications(result: dict, ids: list[str]) -> dict:
    """Turn index-keyed specification-sensitivity results into UI rows.

    `selected_in` stays an integer and is paired with its denominator in the
    same row, so there is no point at which a renderer is handed a bare ratio it
    could format as a percentage.
    """
    m = result["n_specifications"]
    ref = set(result["reference_cohort"])
    counts = result["selected_in"]
    under = result["selected_under"]

    def row(i):
        return {"id": ids[i], "index": i, "selected_in": counts[i], "of": m,
                "in_recommendation": i in ref,
                "selected_under": under.get(i, [])}

    interesting = sorted(set(result["specification_contested"]) | ref)
    return {
        "n_specifications": m,
        "rows": sorted((row(i) for i in interesting),
                       key=lambda r: (-r["selected_in"], r["id"])),
        "specification_core": [ids[i] for i in result["specification_core"]],
        "entries": {name: [ids[i] for i in v]
                    for name, v in result["entries"].items() if v},
        "exits": {name: [ids[i] for i in v]
                  for name, v in result["exits"].items() if v},
        "overlap_with_reference": result["overlap_with_reference"],
        "axis_influence": result["axis_influence"],
        "degenerate": result["degenerate"],
        "specifications": result["specifications"],
    }
