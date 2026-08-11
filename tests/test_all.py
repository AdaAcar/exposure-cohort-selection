"""Every claim the modules make about themselves, pinned as a test.

Run: python -m pytest tests/ -q      (or: python tests/test_all.py)
"""
import io
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "rubric.yaml").is_file() and (Path(__file__).parent / "rubric.yaml").is_file():
    ROOT = Path(__file__).resolve().parent          # flattened archive
sys.path.insert(0, str(ROOT))
from _bootstrap import ensure_importable, resolve_asset  # noqa: E402

ensure_importable(ROOT)
SAMPLE = resolve_asset("sample_applications.csv", ROOT)

from exposure_select.geometry import (  # noqa: E402
    directions_to_coords, embed, helmert_basis, ilr, intensity, median_bandwidth,
    rbf_kernel, scale_invariance_distortion, shrink_covariance, soft_normalize,
    to_composition)
from exposure_select.ablation import (  # noqa: E402
    analyse_blind_preferences, blind_comparison_sheet, soft_norm_ablation)
from exposure_select.measurement import (  # noqa: E402
    CODINGS, apply_coding, calibrate_anchors, coding_sensitivity,
    coordinate_contributions)
from exposure_select.metric import (  # noqa: E402
    fit_productive_difference_metric, randomisation_plan, specification_test)
from exposure_select.claims import (  # noqa: E402
    STATUS_WEIGHT, accessibility, credibility, detect_contradictions,
    detect_duplicates, extract_claims)
from exposure_select.evidence import (  # noqa: E402
    EvidenceSpan, artifact_spans, attach_documents, attribute, candidate_applicant,
    form_spans, pdf_spans, suggest_mapping, suggest_mappings)
from exposure_select.enrich import derive_signals  # noqa: E402
from exposure_select.ingest import applicant_index  # noqa: E402
from exposure_select.compare import build_standard_cohorts, compare_cohorts  # noqa: E402
from exposure_select.interactions import Interaction, InteractionLog  # noqa: E402
from exposure_select.pipeline import Pipeline, queues, scaling_projection  # noqa: E402
from exposure_select.qualify import qualified_set  # noqa: E402
from exposure_select.reliability import (  # noqa: E402
    calibrate_noise_model, halo_diagnostic, icc, krippendorff_alpha)
from exposure_select.research import (  # noqa: E402
    DiscoveredSource, entity_terms, generate_queries, query_allowed,
    research_applicant, research_summary, select_consequential_claims)
from exposure_select.research_model import (  # noqa: E402
    ClassificationRequest, ClassificationResult, DeterministicResearchModel,
    OllamaResearchModel, ResearchModel)
from exposure_select.robust import (  # noqa: E402
    FIXED_SPECIFICATION, _quality_log_sd_vector, counterfactuals, decision_stability)
from exposure_select.sensitivity import (  # noqa: E402
    REFERENCE_SPECIFICATION, SPECIFICATIONS, specification_sensitivity)
from exposure_select.search import (  # noqa: E402
    MockSearchProvider, NullSearchProvider, SearchHit, SearchProvider,
    SearchResponse, normalise_query)
from exposure_select.store import AuditEvent, Store  # noqa: E402
from exposure_select.triage import (  # noqa: E402
    band_health, hard_reject, pass1_features, recall_check, review_budget, run_triage)
from exposure_select.rubric import load_rubric  # noqa: E402
from exposure_select.select import faultline_strength, greedy_map, select_batch  # noqa: E402
from exposure_select.tier0 import classify_modality, extract_spans  # noqa: E402


# --- geometry ---------------------------------------------------------------

def test_scale_invariance_is_exact_at_production_defaults():
    """v2 claimed the direction/quality separation was structural, but the
    additive pseudocount broke it: ilr(cx + c0) != ilr(x + c0). The test that
    'passed' used pseudocount=0, which is not what production ran."""
    r = load_rubric(ROOT / "rubric.yaml")
    assert r.policy["zero_replacement"] == "multiplicative"
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (200, 8)).astype(float)
    kw = {"scheme": r.policy["zero_replacement"], "zero_frac": r.policy["zero_frac"]}
    d = scale_invariance_distortion(X, 2.0, **kw)
    assert d["max"] < 1e-9, f"not scale invariant: {d}"
    for f in (0.5, 3.0, 7.5):
        assert scale_invariance_distortion(X, f, **kw)["max"] < 1e-9


def test_additive_scheme_is_measurably_distorted():
    """Keep the failure mode visible rather than deleting the evidence."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (200, 8)).astype(float)
    d = scale_invariance_distortion(X, 2.0, scheme="additive", pseudocount=0.5)
    assert d["median"] > 0.1 and d["relative_to_typical_spread"] > 0.1


def test_intensity_is_preserved_where_closure_discards_it():
    """(4,4,4,4) and (2,2,2,2) are the same DIRECTION — correct. But that
    difference is real and is not in q, so it has to survive somewhere."""
    hi = np.full((1, 8), 4.0)
    lo = np.full((1, 8), 2.0)
    assert np.allclose(directions_to_coords(hi, include_intensity=False),
                       directions_to_coords(lo, include_intensity=False))
    assert intensity(hi)[0] > intensity(lo)[0]
    assert not np.allclose(directions_to_coords(hi), directions_to_coords(lo))


def test_intensity_adds_exactly_one_coordinate():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 5, (40, 8)).astype(float)
    assert embed(X, include_intensity=False)["coords"].shape[1] == 7
    assert embed(X, include_intensity=True)["coords"].shape[1] == 8


def test_all_zero_profile_does_not_explode():
    X = np.vstack([np.zeros(8), np.array([4., 0, 0, 0, 0, 0, 0, 0])])
    assert np.isfinite(directions_to_coords(X)).all()


def test_helmert_is_orthonormal_and_zero_sum():
    V = helmert_basis(8)
    assert np.allclose(V.T @ V, np.eye(7), atol=1e-12)
    assert np.allclose(V.sum(axis=0), 0.0, atol=1e-12)


def test_ilr_is_scale_invariant():
    """The claim that direction and quality are separate rests on this: a
    uniformly stronger applicant must occupy the SAME direction."""
    X = np.array([[4, 4, 2, 2, 1, 1, 0, 0], [2, 2, 1, 1, .5, .5, 0, 0]], float)
    Z = directions_to_coords(X, include_intensity=False)
    assert np.allclose(Z[0], Z[1], atol=1e-12)


def test_additive_scheme_still_raises_on_zero_pseudocount():
    try:
        to_composition(np.zeros((2, 8)), scheme="additive", pseudocount=0.0)
    except ValueError as e:
        assert "undefined at zero" in str(e)
    else:
        raise AssertionError("silently produced -inf instead of raising")


def test_ilr_is_an_isometry_of_aitchison_distance():
    rng = np.random.default_rng(0)
    P = to_composition(rng.integers(0, 5, (8, 8)).astype(float))
    Z = ilr(P)
    for i in range(8):
        for j in range(8):
            la, lb = np.log(P[i]), np.log(P[j])
            aitch = np.linalg.norm((la - la.mean()) - (lb - lb.mean()))
            assert abs(aitch - np.linalg.norm(Z[i] - Z[j])) < 1e-10


def test_shrinkage_intensity_falls_as_data_grows():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(8, 8))
    S = A @ A.T / 8
    alphas = [shrink_covariance(rng.multivariate_normal(np.zeros(8), S, size=n))[1]
              for n in (20, 100, 1000)]
    assert alphas[0] > alphas[1] > alphas[2]
    assert all(0.0 <= a <= 1.0 for a in alphas)


def test_soft_normalisation_preserves_magnitude_ordering():
    """The reported bug: hard normalisation mapped a barely-atypical applicant
    and a genuine outlier to the same unit vector."""
    z = np.array([[0.1, 0, 0], [4.0, 0, 0]])
    zs, _ = soft_normalize(z, c=1.0)
    n = np.linalg.norm(zs, axis=1)
    assert n[0] < 0.2 < 0.9 < n[1] < 1.0
    assert np.allclose(zs[0] / n[0], zs[1] / n[1])          # direction preserved


def test_rbf_full_rank_where_linear_kernel_collapses():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(25, 7))
    K, _ = rbf_kernel(Z)
    assert np.linalg.matrix_rank(K) == 25
    assert np.linalg.matrix_rank(Z @ Z.T) == 7
    assert np.linalg.slogdet(K)[1] > -1e3


def test_embed_is_deterministic_and_finite():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 5, (60, 8)).astype(float)
    a, b = embed(X), embed(X)
    assert np.allclose(a["coords"], b["coords"])
    assert np.isfinite(a["coords"]).all()


# --- selection --------------------------------------------------------------

def test_greedy_returns_exactly_k_with_duplicate_profiles():
    """Near-duplicates drove residuals to zero and stranded greedy short of k."""
    X = np.tile(np.array([[4., 0, 0, 0, 0, 0, 0, 0]]), (40, 1))
    X[:20, 1] = 4.0
    sel, _, _ = select_batch(X, np.full(40, 2.0), k=25)
    assert len(sel) == 25 and len(set(sel)) == 25


def test_gain_decomposes_additively():
    rng = np.random.default_rng(4)
    X = rng.integers(0, 5, (60, 8)).astype(float)
    _, trace, _ = select_batch(X, rng.uniform(1, 4, 60), k=15)
    for t in trace:
        assert abs(t["gain"] - (t["quality_term"] + t["novelty_term"])) < 1e-9
        assert t["novelty_term"] <= 1e-9
        assert 0.0 < t["residual"] <= 1.0 + 1e-9


def test_quotas_are_respected():
    rng = np.random.default_rng(5)
    X = rng.integers(0, 5, (80, 8)).astype(float)
    g = np.array(["a"] * 40 + ["b"] * 40)
    sel, _, _ = select_batch(X, rng.uniform(1, 4, 80), k=20, group=g, quota={"a": 5})
    assert (g[sel] == "a").sum() <= 5


def test_selection_beats_topk_on_coverage():
    rng = np.random.default_rng(6)
    arch = rng.choice(8, size=200, p=[.30, .30, .08, .08, .06, .06, .06, .06])
    X = np.eye(8)[arch] * 4 + rng.uniform(0, 1.2, (200, 8))
    q = rng.uniform(1, 4, 200)
    sel, _, _ = select_batch(X, q, k=12)
    topk = np.argsort(-q)[:12]
    assert len(set(arch[sel])) >= len(set(arch[topk]))


def test_faultline_detects_an_aligned_split():
    a = np.tile([4, 4, 0, 0, 0, 0, 0, 0], (12, 1)).astype(float)
    b = np.tile([0, 0, 0, 0, 4, 4, 0, 0], (12, 1)).astype(float)
    split = faultline_strength(np.vstack([a, b]), list(range(24)))["fg"]
    rng = np.random.default_rng(7)
    mixed = faultline_strength(rng.integers(0, 5, (24, 8)).astype(float), list(range(24)))["fg"]
    assert split > 0.7 and mixed < split


def test_greedy_matches_brute_force_on_a_small_instance():
    from itertools import combinations
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(9, 4))
    K, _ = rbf_kernel(Z)
    q = rng.uniform(1, 3, 9)
    L = (q[:, None] * q[None, :]) * K
    sel, _ = greedy_map(L, 4)
    got = np.linalg.slogdet(L[np.ix_(sel, sel)])[1]
    best = max(np.linalg.slogdet(L[np.ix_(list(c), list(c))])[1]
               for c in combinations(range(9), 4))
    assert got >= best - 0.35          # greedy is near-optimal, not optimal


# --- metric -----------------------------------------------------------------

def _pairs(m, signal, seed, p=5):
    rng = np.random.default_rng(seed)
    Zi, Zj = rng.normal(size=(m, p)), rng.normal(size=(m, p))
    qi, qj = rng.uniform(1, 4, m), rng.uniform(1, 4, m)
    D = Zi - Zj
    y = (2.0 * (qi + qj)
         + signal * np.einsum("mp,pq,mq->m", D, np.diag([4., 4., .2, .2, .2]), D)
         + rng.normal(0, 3, m))
    return Zi, Zj, y, qi, qj


def test_metric_returns_identity_on_pure_noise():
    for seed in range(6):
        Zi, Zj, y, qi, qj = _pairs(300, 0.0, seed)
        out = fit_productive_difference_metric(Zi, Zj, y, qi, qj, n_perm=60, seed=seed)
        assert not out["accepted"]
        assert np.allclose(out["A"], np.eye(5))


def test_metric_recovers_true_structure_with_enough_pairs():
    Zi, Zj, y, qi, qj = _pairs(600, 0.5, 0)
    out = fit_productive_difference_metric(Zi, Zj, y, qi, qj, n_perm=60)
    assert out["accepted"] and out["p_value"] <= 0.05
    d = np.diag(out["A"])
    assert d[:2].mean() > 3 * d[2:].mean()


def test_learned_distance_has_the_right_sign():
    """The bug: synergy entered the Mahalanobis form as -2 x_i^T M x_j, so
    complementary pairs became CLOSE, hence redundant, hence repelled."""
    Zi, Zj, y, qi, qj = _pairs(600, 0.5, 1)
    out = fit_productive_difference_metric(Zi, Zj, y, qi, qj, n_perm=60)
    dist = np.linalg.norm(Zi @ out["A_sqrt"] - Zj @ out["A_sqrt"], axis=1)
    assert np.corrcoef(dist, y - 2.0 * (qi + qj))[0, 1] > 0.3


def test_metric_controls_for_quality():
    """Quality-driven outcomes with no directional structure must not be
    mistaken for complementarity."""
    rng = np.random.default_rng(9)
    m, p = 400, 5
    Zi, Zj = rng.normal(size=(m, p)), rng.normal(size=(m, p))
    qi, qj = rng.uniform(1, 4, m), rng.uniform(1, 4, m)
    out = fit_productive_difference_metric(Zi, Zj, 5.0 * (qi + qj) + rng.normal(0, .5, m),
                                     qi, qj, n_perm=60)
    assert not out["accepted"]


def test_randomisation_plan_is_disjoint_and_stratified():
    rng = np.random.default_rng(10)
    ids = [f"A{i}" for i in range(60)]
    plan = randomisation_plan(ids, rng.normal(size=(60, 5)), frac=0.4, n_strata=4)
    flat = [x for pair in plan for x in pair]
    assert len(flat) == len(set(flat)) and plan


def test_specification_test_accepts_a_true_difference_metric():
    rng = np.random.default_rng(0)
    m, p = 900, 4
    Zi, Zj = rng.normal(size=(m, p)), rng.normal(size=(m, p))
    qi, qj = rng.uniform(1, 4, m), rng.uniform(1, 4, m)
    D = Zi - Zj
    y = (2 * (qi + qj) + 0.5 * np.einsum("mp,pq,mq->m", D, np.diag([4., 4., .2, .2]), D)
         + rng.normal(0, 2, m))
    assert specification_test(Zi, Zj, y, qi, qj)["difference_metric_adequate"]


def test_specification_test_detects_position_dependent_compatibility():
    """The honest limit of a Mahalanobis form: 'builder + seller works,
    seller + domain expert does not' is not a function of the difference."""
    rng = np.random.default_rng(0)
    m, p = 900, 4
    Zi, Zj = rng.normal(size=(m, p)), rng.normal(size=(m, p))
    qi, qj = rng.uniform(1, 4, m), rng.uniform(1, 4, m)
    y = (2 * (qi + qj) + 3.0 * (Zi[:, 0] * Zj[:, 1] + Zi[:, 1] * Zj[:, 0])
         + rng.normal(0, 2, m))
    out = specification_test(Zi, Zj, y, qi, qj)
    assert not out["difference_metric_adequate"] and out["gap"] > 0.2


# --- measurement -------------------------------------------------------------

def test_codings_are_monotone_and_pin_zero():
    for name, vals in CODINGS.items():
        assert vals[0] == 0, name
        assert all(b > a for a, b in zip(vals, vals[1:])), name


def test_coding_changes_the_geometry_which_is_the_whole_problem():
    """The ordinal anchors are read as ratio-scale by the log-ratio geometry.
    That is an assumption, and it is not free: recoding moves people."""
    rng = np.random.default_rng(0)
    X = np.clip(rng.integers(0, 5, (60, 8)), 0, 4).astype(float)
    lin = directions_to_coords(X, coding="linear", include_intensity=False)
    con = directions_to_coords(X, coding="convex", include_intensity=False)
    assert not np.allclose(lin, con)


def test_coding_preserves_ordering_within_an_applicant():
    """Whatever the coding does to the geometry, it must not reorder anyone's
    own directions — that would be a bug, not an assumption."""
    rng = np.random.default_rng(1)
    X = rng.integers(0, 5, (40, 8)).astype(float)
    for name in CODINGS:
        C = apply_coding(X, name)
        for row_x, row_c in zip(X, C):
            assert np.array_equal(np.argsort(np.argsort(row_x, kind="stable")),
                                  np.argsort(np.argsort(row_c, kind="stable")))


def test_sensitivity_reports_a_stable_core_and_a_verdict():
    rng = np.random.default_rng(2)
    r = load_rubric(ROOT / "rubric.yaml")
    arch = rng.choice(8, size=90)
    X = np.clip(np.eye(8)[arch] * 4 + rng.integers(0, 3, (90, 8)), 0, 4).astype(float)
    qs = [{k: float(rng.integers(2, 5)) for k in r.quality_keys} for _ in range(90)]
    out = coding_sensitivity(X, qs, r, k=20)
    assert 0.0 <= out["min_overlap"] <= 1.0
    assert set(out["stable_core"]) <= set(out["selected_by_coding"]["linear"])
    assert out["verdict"]


def test_anchor_calibration_recovers_a_known_spacing():
    """Reviewers comparing anchor LABELS should let us estimate their spacing
    rather than assuming 0,1,2,3,4."""
    rng = np.random.default_rng(3)
    true = np.array([0.0, 0.3, 0.7, 2.0, 4.0])          # strongly convex truth
    comps = []
    for _ in range(1200):
        a, b = rng.choice(5, 2, replace=False)
        p = 1 / (1 + np.exp(-(true[a] - true[b])))
        comps.append((int(a), int(b), int(a) if rng.random() < p else int(b)))
    out = calibrate_anchors(comps)
    assert out["monotone"]
    got = np.array(out["coding"])
    assert np.corrcoef(got, true)[0, 1] > 0.95
    assert got[3] - got[2] > got[1] - got[0]            # convexity recovered


def test_intensity_influence_is_measured_not_asserted():
    rng = np.random.default_rng(4)
    X = np.clip(rng.integers(0, 5, (80, 8)), 0, 4).astype(float)
    c = coordinate_contributions(X, q=rng.uniform(1.5, 4, 80), k=20)
    assert c["variance_share_is_uninformative"] is True
    assert 0.0 <= c["cohort_overlap_with_vs_without_intensity"] <= 1.0


# --- reliability -------------------------------------------------------------

def test_krippendorff_matches_a_hand_calculation():
    """Units (1,1) and (1,2), levels {1,2}: o=[[2,1],[1,0]], n=4,
    delta^2(1,2)=4, D_o=2, D_e=2, alpha=0."""
    assert abs(krippendorff_alpha(np.array([[1, 1], [1, 2]], float), [1, 2])) < 1e-9


def test_krippendorff_limits():
    perfect = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [0, 0]], float)
    assert abs(krippendorff_alpha(perfect, [0, 1, 2, 3, 4]) - 1.0) < 1e-9
    rng = np.random.default_rng(0)
    rand = rng.integers(0, 5, (3000, 2)).astype(float)
    assert abs(krippendorff_alpha(rand, [0, 1, 2, 3, 4])) < 0.05


def test_krippendorff_ordinal_metric_ranks_near_above_far():
    near = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [0, 0], [2, 2]], float)
    far = near.copy()
    near[0, 1], far[0, 1] = 2, 4
    assert (krippendorff_alpha(near, [0, 1, 2, 3, 4])
            > krippendorff_alpha(far, [0, 1, 2, 3, 4]))


def test_krippendorff_handles_missing_ratings():
    R = np.array([[1, 1], [2, np.nan], [3, 3], [np.nan, 4], [0, 0]], float)
    a = krippendorff_alpha(R, [0, 1, 2, 3, 4])
    assert np.isfinite(a) and a > 0.9


def test_icc_limits():
    perfect = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [0, 0]], float)
    assert abs(icc(perfect)["icc_2_1"] - 1.0) < 1e-9
    rng = np.random.default_rng(1)
    assert abs(icc(rng.integers(0, 5, (500, 2)).astype(float))["icc_2_1"]) < 0.1


def test_halo_detects_a_single_factor():
    rng = np.random.default_rng(2)
    independent = rng.integers(0, 5, (150, 8)).astype(float)
    one_factor = np.clip(rng.normal(size=(150, 1)) + rng.normal(0, .25, (150, 8)) + 2, 0, 4)
    assert halo_diagnostic(independent)["pc1_variance_share"] < 0.45
    assert halo_diagnostic(one_factor)["pc1_variance_share"] > 0.6


def test_icc_exposes_residual_mean_square_without_changing_icc_semantics():
    """calibrate_noise_model's estimand is sqrt(mse), the same two-way model's
    residual term ICC was already computing and discarding. This pins that
    the ADDED keys are correct and the ORIGINAL keys are untouched."""
    perfect = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [0, 0]], float)
    d = icc(perfect)
    assert abs(d["icc_2_1"] - 1.0) < 1e-9          # unchanged semantics
    assert abs(d["mse"]) < 1e-9                    # no residual when raters agree
    assert d["df"] == (5 - 1) * (2 - 1)
    assert abs(d["ss_resid"] - d["mse"] * d["df"]) < 1e-9

    rng = np.random.default_rng(3)
    T = rng.uniform(0, 4, 300)
    Y = np.stack([T + rng.normal(0, 0.5, 300), T + rng.normal(0, 0.5, 300)], axis=1)
    d2 = icc(Y)
    assert abs(np.sqrt(d2["mse"]) - 0.5) < 0.08     # recovers the injected sigma
    assert d2["df"] == 299


# --- Stage-C reviewer-noise calibration --------------------------------------

def _write_review_sheet(path, rubric, ids, scores):
    import csv as _csv
    items = rubric.direction_keys + rubric.quality_keys
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["id"] + items)
        for u in ids:
            row = scores.get(u, {})
            w.writerow([u] + ["" if row.get(it) is None else row.get(it) for it in items])


def _dual_review_sheets(tmpdir, rubric, n=40, sigma=0.5, seed=0, n_raters=2,
                        leniency=None, drop_frac=0.0):
    """Synthetic independent dual-review sheets. Each (applicant, item) has a
    true latent value plus N(0, sigma) rater error, rounded and clipped to
    [0, 4] — the same bounded-ordinal shape real rubric scores have.
    `drop_frac` randomly blanks cells to test incompleteness handling.
    """
    rng = np.random.default_rng(seed)
    items = rubric.direction_keys + rubric.quality_keys
    ids = [f"C{i:03d}" for i in range(n)]
    true = {u: {it: float(rng.integers(0, 5)) for it in items} for u in ids}
    leniency = leniency or [0.0] * n_raters
    paths = []
    for r in range(n_raters):
        scores = {}
        for u in ids:
            row = {}
            for it in items:
                if drop_frac and rng.random() < drop_frac:
                    row[it] = None
                    continue
                v = true[u][it] + leniency[r] + rng.normal(0, sigma)
                row[it] = float(np.clip(round(v), 0, 4))
            scores[u] = row
        p = Path(tmpdir) / f"sheet_{r}.csv"
        _write_review_sheet(p, rubric, ids, scores)
        paths.append(str(p))
    return paths, true, ids


def test_calibration_recovers_known_sigma_and_is_not_the_reliability_ratio():
    """The estimand is an absolute error sd on the rating scale, not ICC/alpha
    — the same true sigma must recover to about the same sigma_hat regardless
    of how spread the calibration sample's true scores happen to be, while
    ICC/alpha (ratios) are free to differ."""
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        paths_a, _, _ = _dual_review_sheets(d1, r, n=100, sigma=0.5, seed=1)
        cal_a = calibrate_noise_model(paths_a, r, attested_independent=True,
                                      min_double_scored=20)
        assert cal_a["provenance"] == "reviewer_disagreement"
        assert 0.30 < cal_a["direction"]["sigma_hat"] < 0.75

        # A second calibration sample, same true sigma, generated independently.
        paths_b, _, _ = _dual_review_sheets(d2, r, n=100, sigma=0.5, seed=99)
        cal_b = calibrate_noise_model(paths_b, r, attested_independent=True,
                                      min_double_scored=20)
        assert abs(cal_a["direction"]["sigma_hat"] - cal_b["direction"]["sigma_hat"]) < 0.15


def test_increasing_disagreement_increases_calibrated_sigma():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    sigmas = (0.35, 0.7, 1.2)
    hats = []
    for s in sigmas:
        with tempfile.TemporaryDirectory() as d:
            paths, _, _ = _dual_review_sheets(d, r, n=80, sigma=s, seed=7)
            cal = calibrate_noise_model(paths, r, attested_independent=True,
                                        min_double_scored=20)
            assert cal["provenance"] == "reviewer_disagreement", cal.get("fallback_reason")
            hats.append(cal["direction"]["sigma_hat"])
    assert hats == sorted(hats), hats
    assert hats[-1] > hats[0]


def test_identical_resubmissions_never_calibrate():
    """The out/audit.jsonl case: every repeated write from the SAME reviewer
    in this codebase's own real audit log is byte-identical (793 of 793
    repeat cells, checked by hand against the live file). An estimator that
    read exact resubmission as agreement would report sigma_hat = 0 and
    present a settled cohort that is really an artefact of how the web app
    re-POSTs the whole form on every save. This is the guard against that:
    two 'independent' sheets with zero disagreement must fall back, never
    calibrate to zero."""
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, true, ids = _dual_review_sheets(d, r, n=40, sigma=0.0, seed=2)
        cal = calibrate_noise_model(paths, r, attested_independent=True,
                                    min_double_scored=20)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "implausible_agreement"
        assert cal["disagreement_rate"] == 0.0


def test_single_rater_falls_back():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=3, n_raters=1)
        cal = calibrate_noise_model(paths, r, attested_independent=True)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "single_rater"
        assert cal["n_raters"] == 1
        assert cal["n_double_scored"] == 0
        assert "direction" not in cal and "quality" not in cal


def test_unattested_independence_falls_back():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=4)
        cal = calibrate_noise_model(paths, r, attested_independent=False)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "blindness_not_attested"


def test_insufficient_double_scored_falls_back_explicitly():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=15, sigma=0.5, seed=5)
        cal = calibrate_noise_model(paths, r, attested_independent=True,
                                    min_double_scored=20)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "insufficient_double_scored"
        assert cal["n_double_scored"] == 15

    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=25, sigma=0.5, seed=5)
        cal = calibrate_noise_model(paths, r, attested_independent=True,
                                    min_double_scored=20)
        assert cal["provenance"] == "reviewer_disagreement"


def test_malformed_or_sparse_calibration_input_fails_safely():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    # 1. Nonexistent files.
    cal = calibrate_noise_model(["/no/such/file_a.csv", "/no/such/file_b.csv"], r,
                                attested_independent=True)
    assert cal["provenance"] == "asserted"
    assert cal["fallback_reason"] == "malformed_calibration_input"

    # 2. No shared applicant ids between sheets.
    with tempfile.TemporaryDirectory() as d:
        _write_review_sheet(Path(d) / "a.csv", r, ["X1"], {})
        _write_review_sheet(Path(d) / "b.csv", r, ["Y1"], {})
        cal = calibrate_noise_model([str(Path(d) / "a.csv"), str(Path(d) / "b.csv")], r,
                                    attested_independent=True)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "insufficient_double_scored"
        assert cal["n_double_scored"] == 0

    # 3. Sparse: half the cells blank, so few rows are fully complete.
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=6, drop_frac=0.6)
        cal = calibrate_noise_model(paths, r, attested_independent=True,
                                    min_double_scored=20)
        assert cal["provenance"] == "asserted"          # does not raise
        assert cal["fallback_reason"] in ("insufficient_double_scored",
                                          "implausible_agreement")

    # 4. A garbled cell (non-numeric) does not crash calibration either.
    with tempfile.TemporaryDirectory() as d:
        items = r.direction_keys + r.quality_keys
        import csv as _csv
        with open(Path(d) / "a.csv", "w", newline="") as f:
            w = _csv.writer(f); w.writerow(["id"] + items)
            w.writerow(["Z1"] + ["not_a_number"] * len(items))
        with open(Path(d) / "b.csv", "w", newline="") as f:
            w = _csv.writer(f); w.writerow(["id"] + items)
            w.writerow(["Z1"] + ["2"] * len(items))
        cal = calibrate_noise_model([str(Path(d) / "a.csv"), str(Path(d) / "b.csv")], r,
                                    attested_independent=True)
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"] == "malformed_calibration_input"


def test_fallback_reason_is_always_present_and_named_when_calibration_is_rejected():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    cases = []
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=15, sigma=0.5, seed=8)
        cases.append(calibrate_noise_model(paths, r, attested_independent=True,
                                           min_double_scored=20))
    with tempfile.TemporaryDirectory() as d:
        cases.append(calibrate_noise_model(
            [str(Path(d) / "missing_a.csv"), str(Path(d) / "missing_b.csv")],
            r, attested_independent=True))
    with tempfile.TemporaryDirectory() as d:
        _write_review_sheet(Path(d) / "empty_a.csv", r, [], {})
        _write_review_sheet(Path(d) / "empty_b.csv", r, [], {})
        cases.append(calibrate_noise_model(
            [str(Path(d) / "empty_a.csv"), str(Path(d) / "empty_b.csv")],
            r, attested_independent=True))
    for cal in cases:
        assert cal["provenance"] == "asserted"
        assert cal["fallback_reason"]
        assert cal.get("fallback_detail")


def test_quality_log_sd_vector_matches_the_delta_method_by_hand():
    """d(log q_i)/d(v_ik) = (w_k/W)/(v_ik+eps); Var(log q_i) = sum_k that^2 *
    sigma_k^2 — computed against the ACTUAL rubric weights and eps=0.25, by
    hand, for one applicant profile."""
    r = load_rubric(ROOT / "rubric.yaml")
    w = r.policy["quality_weights"]
    W = sum(w.values())
    eps = 0.25
    profile = {"claim_credibility": 3.0, "agency": 2.0, "outcome_magnitude": 3.0,
              "shipping_velocity": 4.0, "reciprocity": 1.0}
    per_item_sd = {"claim_credibility": 0.4, "agency": 0.7, "outcome_magnitude": 0.5,
                   "shipping_velocity": 0.3, "reciprocity": 0.6}
    expected = np.sqrt(sum(((w[k] / W) / (profile[k] + eps)) ** 2 * per_item_sd[k] ** 2
                           for k in w))
    got = _quality_log_sd_vector([profile], r, per_item_sd)
    assert abs(got[0] - expected) < 1e-9

    # Monotone in each item's own sd, holding everything else fixed.
    higher = dict(per_item_sd, agency=1.4)
    got2 = _quality_log_sd_vector([profile], r, higher)
    assert got2[0] > got[0]

    # A profile near the top of the scale carries less propagated uncertainty
    # than the same sigma near the gate floor — the delta-method denominator
    # (v_ik + eps) is what produces this, not an extra assumption.
    top = {k: 4.0 for k in w}
    floor = {k: 2.0 for k in w}
    uniform_sd = {k: 0.5 for k in w}
    sd_top = _quality_log_sd_vector([top], r, uniform_sd)[0]
    sd_floor = _quality_log_sd_vector([floor], r, uniform_sd)[0]
    assert sd_top < sd_floor


def test_decision_stability_uses_calibrated_direction_sd_when_active():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.6, seed=10)
        r.calibration = calibrate_noise_model(paths, r, attested_independent=True,
                                              min_double_scored=20, sampling="random")
    assert r.calibration["provenance"] == "reviewer_disagreement"

    X, q = _stress_pool(n=100)
    res = decision_stability(X, q, r, k=15, n_draws=25)
    nm = res["noise_model"]
    assert nm["direction_score_sd_provenance"] == "reviewer_disagreement"
    assert nm["direction_score_sd"] == round(r.calibration["direction"]["sigma_hat"], 4)
    assert nm["calibration"]["n_double_scored"] == r.calibration["n_double_scored"]
    assert "MEASURED" in nm["caveat"]
    assert "reviewer disagreement" in nm["caveat"]
    assert "probability of admission" in nm["caveat"]     # only ever in a negation
    assert re.search(r"\bnot\b[^.]*probability of admission", nm["caveat"])
    # Quality stays asserted: no quality_items were supplied to this call.
    assert nm["quality_log_sd"]["provenance"] == "asserted"
    assert nm["quality_log_sd"]["per_applicant"] is False


def test_decision_stability_calibrates_quality_only_when_items_are_supplied():
    r = load_rubric(ROOT / "rubric.yaml")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.6, seed=11)
        r.calibration = calibrate_noise_model(paths, r, attested_independent=True,
                                              min_double_scored=20)
    assert r.calibration["provenance"] == "reviewer_disagreement"

    X, q = _stress_pool(n=60)
    profiles = [{"claim_credibility": 4.0, "agency": 4.0, "outcome_magnitude": 4.0,
                "shipping_velocity": 4.0, "reciprocity": 4.0} if i % 2 == 0 else
               {"claim_credibility": 2.0, "agency": 2.0, "outcome_magnitude": 2.0,
                "shipping_velocity": 2.0, "reciprocity": 2.0} for i in range(60)]
    res = decision_stability(X, q, r, k=15, n_draws=25, quality_items=profiles)
    nm = res["noise_model"]
    assert nm["quality_log_sd"]["provenance"] == "reviewer_disagreement"
    assert nm["quality_log_sd"]["per_applicant"] is True
    assert nm["quality_log_sd"]["max"] > nm["quality_log_sd"]["min"]     # non-degenerate
    td = res["tie_diagnostic"]
    if td["applicable"]:
        assert nm["quality_log_sd"]["min"] - 1e-6 <= td["quality_log_sd_at_seat_k"] \
               <= nm["quality_log_sd"]["max"] + 1e-6


def test_calibration_absent_or_rejected_reproduces_the_asserted_default_bit_for_bit():
    """The critical backward-compatibility guarantee: a fresh rubric (no
    calibration attempted) and a rubric whose calibration was explicitly
    rejected both drive decision_stability identically to the pre-calibration
    implementation — same draws, same output, to the last bit."""
    r_plain = load_rubric(ROOT / "rubric.yaml")
    r_rejected = load_rubric(ROOT / "rubric.yaml")
    r_rejected.calibration = {"provenance": "asserted",
                              "fallback_reason": "insufficient_double_scored",
                              "fallback_detail": "not enough data",
                              "n_double_scored": 4, "n_raters": 2,
                              "independent_rating_attested": True, "sampling": "random"}
    X, q = _stress_pool(n=80)
    a = decision_stability(X, q, r_plain, k=20, n_draws=30, seed=42)
    b = decision_stability(X, q, r_rejected, k=20, n_draws=30, seed=42)
    assert a["inclusion_frequency"] == b["inclusion_frequency"]
    assert a["stable_admits"] == b["stable_admits"]
    assert a["noise_model"]["direction_score_sd"] == b["noise_model"]["direction_score_sd"]
    assert a["noise_model"]["direction_score_sd_provenance"] == "asserted"
    assert b["noise_model"]["direction_score_sd_provenance"] == "asserted"
    # The rejected case says WHY, the never-attempted case does not overclaim.
    assert "was attempted and did not activate" in b["noise_model"]["caveat"]
    assert "was attempted" not in a["noise_model"]["caveat"]

    # This is exactly the branch the banned-phrase scan in
    # test_no_user_facing_text_calls_inclusion_frequency_a_calibrated_probability
    # does NOT exercise (that test only ever sees the never-attempted default),
    # so it is checked here directly against the same regex.
    bad = re.compile(
        r"calibrated probab|empirical(ly)? calibrat|probability of admission|"
        r"admission probability|chance of (getting )?in|likelihood of (being )?select",
        re.I)
    text = b["noise_model"]["caveat"]
    for m in bad.finditer(text):
        window = text[max(0, m.start() - 70):m.start()]
        assert re.search(r"\b(not|never|is not)\b[^.]*$", window, re.I), \
            text[max(0, m.start() - 90):m.end() + 40]


def test_calibration_does_not_move_the_deterministic_recommendation():
    p, r = _scored_pipeline()
    before = p.stage_c(k=10, n_draws=15)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=12)
        p.calibrate(paths, attested_independent=True, sampling="random")
    assert r.calibration["provenance"] == "reviewer_disagreement"
    after = p.stage_c(k=10, n_draws=15)

    assert before["selected"] == after["selected"]
    assert before["trace"] == after["trace"]
    assert before["meta"] == after["meta"]
    assert before["atypicality"] == after["atypicality"]


def test_calibration_does_not_move_specification_sensitivity():
    p, r = _scored_pipeline()
    before = p.stage_c(k=10, n_draws=15)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=13)
        p.calibrate(paths, attested_independent=True, sampling="random")
    after = p.stage_c(k=10, n_draws=15)
    assert before["specification_sensitivity"] == after["specification_sensitivity"]


def test_calibration_does_not_change_qualification_scores_or_selection_inputs():
    p, r = _scored_pipeline()
    before_qual = {a.id: dict(a.quality) for a in p.review_pool()}
    before_dirs = {a.id: dict(a.directions) for a in p.review_pool()}
    before_n_qualified = qualified_set(p.review_pool(), r)["n_qualified"]
    before_audit_len = len(p.store.history())

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.5, seed=14)
        p.calibrate(paths, attested_independent=True, sampling="random")

    after_qual = {a.id: dict(a.quality) for a in p.review_pool()}
    after_dirs = {a.id: dict(a.directions) for a in p.review_pool()}
    after_n_qualified = qualified_set(p.review_pool(), r)["n_qualified"]

    assert before_qual == after_qual
    assert before_dirs == after_dirs
    assert before_n_qualified == after_n_qualified
    # Calibration appends exactly one new event (the calibration itself), and
    # touches no applicant's score/confirm/override trail.
    new_events = p.store.history()[before_audit_len:]
    assert len(new_events) == 1 and new_events[0]["action"] == "calibrate"
    assert all(e["applicant_id"] != "__calibration__" for e in
              p.store.history()[:before_audit_len])


def test_calibration_never_activates_from_repeated_writes_by_one_reviewer():
    """End-to-end version of the audit-log guard: apply_scores overwrites a
    single live rating per cell (never averages), so even calling it twice
    for the same applicant with the same values could never look like two
    independent raters to calibrate_noise_model — it never reaches it, since
    Pipeline.calibrate only ever consumes explicitly-supplied review sheets,
    never audit.jsonl or app.directions/app.quality history."""
    p, r = _scored_pipeline()
    a = p.review_pool()[0]
    before = dict(a.directions)
    p.apply_scores([{"id": a.id, "directions": before, "quality": dict(a.quality)}], "t")
    p.apply_scores([{"id": a.id, "directions": before, "quality": dict(a.quality)}], "t")
    # Confirms the structural invariant calibration relies on: one live
    # rating per cell, no averaging, however many times a score is resubmitted —
    # the audit log accumulates repeat events, but a.directions has one value.
    assert a.directions == before
    repeats = [e for e in p.store.history(a.id) if e["item"] in a.directions]
    assert len(repeats) >= 2                              # the log DOES accumulate

    # calibrate_noise_model's only data source is caller-supplied sheet paths
    # read through _read_sheet — it has no parameter and no code path that
    # takes a Store, an audit log, or an Applicant/Pipeline object, so
    # audit.jsonl's repeated identical writes are structurally unreachable
    # from it, not merely unused by convention.
    import inspect
    from exposure_select import reliability as _rel
    sig = inspect.signature(_rel.calibrate_noise_model)
    assert "store" not in sig.parameters and "audit" not in sig.parameters
    src = inspect.getsource(_rel.calibrate_noise_model)
    assert "audit" not in src.lower() and "store" not in src.lower()


def test_stress_fixture_stable_admits_under_several_plausible_calibrated_sigmas():
    """Read-only report, not a target: calibration is not tuned to produce a
    particular count. sigma values here span the plausible reviewer-alpha
    range (see the planning report's alpha -> sigma table); the count is
    reported, never asserted to equal anything specific, per instruction not
    to tune the estimator toward ~25 stable admits."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=200)
    report = []
    for sigma in (0.35, 0.5, 0.65, 0.85):
        rr = load_rubric(ROOT / "rubric.yaml")
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            paths, _, _ = _dual_review_sheets(d, rr, n=40, sigma=sigma, seed=20)
            rr.calibration = calibrate_noise_model(paths, rr, attested_independent=True,
                                                   min_double_scored=20)
        res = decision_stability(X, q, rr, k=25, n_draws=150)
        report.append((sigma, rr.calibration["direction"]["sigma_hat"],
                      len(res["stable_admits"]), res["mean_pairwise_jaccard"]))
    print("\n  calibrated-sigma stress report (nominal sigma, sigma_hat, "
         "stable admits, jaccard):")
    for row in report:
        print(f"    {row}")
    # The only assertion: the mechanism runs end to end and produces a valid,
    # internally consistent count at every plausible calibration level.
    for sigma, sigma_hat, n_stable, jac in report:
        assert 0 <= n_stable <= 25
        assert 0.0 <= jac <= 1.0


# --- ablation ----------------------------------------------------------------

def test_ablation_compares_extreme_profile_retention():
    rng = np.random.default_rng(5)
    arch = rng.choice(8, size=120)
    X = np.clip(np.eye(8)[arch] * 4 + rng.integers(0, 3, (120, 8)), 0, 4).astype(float)
    out = soft_norm_ablation(X, rng.uniform(1.5, 4, 120), k=25)
    for v in ("soft_normalised", "raw_whitened"):
        assert 0.0 <= out[v]["extreme_retention"] <= 1.0
        assert len(out[v]["selected"]) == 25
    assert 0.0 <= out["overlap"] <= 1.0


def test_blind_sheets_hide_the_mapping_and_the_key_recovers_it():
    import json
    import tempfile
    from exposure_select.rubric import Applicant
    r = load_rubric(ROOT / "rubric.yaml")
    apps = [Applicant(id=f"A{i}", name=f"N{i}",
                      directions={k: 2.0 for k in r.direction_keys}) for i in range(10)]
    with tempfile.TemporaryDirectory() as d:
        out = blind_comparison_sheet({"soft_normalised": [0, 1, 2],
                                      "raw_whitened": [3, 4, 5]},
                                     apps, r, d, ["r1", "r2"])
        for path in out["sheets"]:
            text = Path(path).read_text()
            assert "soft_normalised" not in text and "raw_whitened" not in text
        key = json.loads(Path(out["key"]).read_text())
        votes = {rv: key[rv]["raw_whitened"] for rv in key}
        res = analyse_blind_preferences(votes, out["key"])
    assert res["votes"] == {"raw_whitened": 2}


def test_small_panel_is_flagged_as_underpowered():
    """3/3 unanimous cannot reach p<0.05. Returning a quiet null invites
    someone to read a coin flip as a finding."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        key = Path(d) / "k.json"
        key.write_text(json.dumps({f"r{i}": {"soft_normalised": "A",
                                             "raw_whitened": "B"} for i in range(3)}))
        res = analyse_blind_preferences({f"r{i}": "B" for i in range(3)}, key)
    assert res["underpowered"] and res["smallest_achievable_p"] > 0.05
    assert "at least 6 reviewers" in res["verdict"]


# --- tier 0 -----------------------------------------------------------------

def test_negation_is_flagged():
    s = extract_spans("I have never had 10k users on anything I built.")
    assert s and s[0]["negated"]


def test_third_party_attribution_is_flagged():
    s = extract_spans("Our competitor raised 10m ARR last year.")
    assert s and s[0]["third_party"]


def test_first_person_claim_is_not_flagged():
    s = extract_spans("I grew my product to 12k users over eight months.")
    assert s and not s[0]["negated"] and not s[0]["third_party"] and s[0]["first_person"]


def test_modalities_are_distinguished():
    assert classify_modality("https://github.com/x/y") == "code_host"
    assert classify_modality("https://apps.apple.com/app/id1") == "app_store"
    assert classify_modality("https://arxiv.org/abs/1") == "publication"
    assert classify_modality("https://mysaas.io/pricing") == "live_product"


# --- rubric -----------------------------------------------------------------

def test_quality_is_non_compensatory():
    """Weak verifiability must not be bought off with strong everything else."""
    r = load_rubric(ROOT / "rubric.yaml")
    weak = {"claim_credibility": 0, "agency": 4, "outcome_magnitude": 4,
            "shipping_velocity": 4, "reciprocity": 4}
    even = {k: 2.4 for k in weak}
    assert r.quality_scalar(weak) < r.quality_scalar(even)


def test_rubric_direction_anchors_carry_no_achievement_language():
    """Regression guard on the deepest defect of v1: direction anchors that
    were achievement ladders, double-counting success into the geometry."""
    r = load_rubric(ROOT / "rubric.yaml")
    banned = ["revenue", "mrr", "arr", "raised", "funding", "top-tier", "6-digit",
              "7-digit", "stars", "backing", "institutional round"]
    blob = " ".join(f"{s['question']} {s['looks_like']}" for s in r.directions.values())
    blob += " " + " ".join(str(v) for v in r.direction_scale.values())
    assert not [w for w in banned if w in blob.lower()]


def test_unscored_quality_items_are_reported_not_guessed():
    r = load_rubric(ROOT / "rubric.yaml")
    assert set(r.unscored({"claim_credibility": 3, "shipping_velocity": 2})) == {
        "agency", "outcome_magnitude", "reciprocity"}


def test_review_sheet_routes_scores_to_the_right_instrument():
    """Regression: destination was chosen by inspecting app.directions, which
    Tier 0 now leaves empty, so every direction score landed in quality."""
    import csv
    import tempfile
    from exposure_select.rubric import Applicant
    from exposure_select.rubric_score import read_review_sheet, write_review_sheet

    r = load_rubric(ROOT / "rubric.yaml")
    app = Applicant(id="A1", quality={"claim_credibility": 2})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([app], r, path)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        for k in r.direction_keys:
            rows[0][k] = "3"
        for k in r.quality_keys:
            rows[0][k] = "2"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        read_review_sheet([app], r, path)
    assert set(app.directions) == set(r.direction_keys)
    assert set(app.quality) == set(r.quality_keys)
    assert all(v == 3 for v in app.directions.values())


def test_review_sheet_survives_a_garbled_cell():
    import csv
    import tempfile
    from exposure_select.rubric import Applicant
    from exposure_select.rubric_score import read_review_sheet, write_review_sheet

    r = load_rubric(ROOT / "rubric.yaml")
    app = Applicant(id="A1")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([app], r, path)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        rows[0][r.direction_keys[0]] = "n/a"
        rows[0][r.direction_keys[1]] = "3"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        read_review_sheet([app], r, path)
    assert app.directions[r.direction_keys[1]] == 3
    assert any("could not read" in n for n in app.notes)


def test_review_sheet_confirms_unchanged_scores_when_reviewed_is_marked():
    """Regression: score_source used to flip to 'human' only when a reviewer
    DISAGREED with the model. A reviewer who checks every proposed value and
    agrees with all of them must still count as human-confirmed — confirmation
    records that a person reviewed the applicant, not that they overrode the
    model (PROJECT.md invariant 5)."""
    import csv
    import tempfile
    from exposure_select.rubric import Applicant
    from exposure_select.rubric_score import read_review_sheet, write_review_sheet
    from exposure_select.store import Store

    r = load_rubric(ROOT / "rubric.yaml")
    app = Applicant(id="A1", directions={k: 2.0 for k in r.direction_keys},
                    quality={k: 2.0 for k in r.quality_keys}, score_source="llm")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([app], r, path)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        rows[0]["reviewed"] = "yes"          # confirmed; no score cell touched
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        store = Store(d)
        read_review_sheet([app], r, path, store=store, reviewer_id="dana")
        events = store.history("A1")
    assert app.score_source == "human"
    assert "overrides" not in app.signals, "nothing actually changed"
    assert events and all(e["action"] == "confirm" for e in events), \
        "every scored cell round-tripped unchanged, so the audit log must " \
        "record confirmations, not proposals or overrides"


def test_review_sheet_untouched_does_not_count_as_confirmed():
    """Merely generating — or later re-opening — a prefilled sheet is not a
    review event. Neither leaves any evidence a human looked, so score_source
    must stay whatever it was before, and no audit event should appear."""
    import tempfile
    from exposure_select.rubric import Applicant
    from exposure_select.rubric_score import read_review_sheet, write_review_sheet
    from exposure_select.store import Store

    r = load_rubric(ROOT / "rubric.yaml")
    app = Applicant(id="A1", directions={k: 2.0 for k in r.direction_keys},
                    quality={k: 2.0 for k in r.quality_keys}, score_source="llm")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([app], r, path)
        store = Store(d)
        read_review_sheet([app], r, path, store=store)   # opened, nothing edited
    assert app.score_source == "llm"
    assert store.history("A1") == []

    # Model-only applicants (never scored at all) must stay unconfirmed too.
    blank = Applicant(id="A2")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([blank], r, path)
        read_review_sheet([blank], r, path)
    assert blank.score_source == "none"


def test_review_sheet_override_counts_as_human_and_audit_distinguishes_it():
    """The other half of the same invariant: an actual score change is
    unambiguous evidence of review and must still confirm — and the persisted
    audit log must record that cell as an override while every other,
    unchanged cell in the same row is recorded as a confirm, not a proposal."""
    import csv
    import tempfile
    from exposure_select.rubric import Applicant
    from exposure_select.rubric_score import read_review_sheet, write_review_sheet
    from exposure_select.store import Store

    r = load_rubric(ROOT / "rubric.yaml")
    app = Applicant(id="A1", directions={k: 2.0 for k in r.direction_keys},
                    quality={k: 2.0 for k in r.quality_keys}, score_source="llm")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "review.csv"
        write_review_sheet([app], r, path)
        rows = list(csv.DictReader(path.read_text().splitlines()))
        rows[0][r.quality_keys[0]] = "4"     # a reviewer moving one score
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        store = Store(d)
        read_review_sheet([app], r, path, store=store, reviewer_id="dana")
        actions = {e["item"]: e["action"] for e in store.history("A1")}
    assert app.score_source == "human"
    assert actions[r.quality_keys[0]] == "override"
    assert actions[r.direction_keys[0]] == "confirm"


# --- Stage A: evidence, triage, scalability ---------------------------------

def _pipeline(offline=True, out=None):
    import tempfile
    r = load_rubric(ROOT / "rubric.yaml")
    p = Pipeline(r, out_dir=out or tempfile.mkdtemp(), offline=offline)
    p.load(SAMPLE)
    p.stage_a()
    return p, r


def test_accessibility_never_penalises_credibility_below_a_floor():
    """The NDA case, which is the whole reason accessibility and credibility are
    separate fields. An applicant whose claims are all self-asserted and none
    contradicted must land mid-scale, not near zero: absence of corroboration is
    not evidence against."""
    claims = extract_claims("I grew my product to 40k users and 12k MRR in 2025.")
    for c in claims:
        c.status = "self_asserted"
    priv = credibility(claims, accessibility([], claims))
    assert 1.5 <= priv["score"] <= 2.5, priv


def test_low_accessibility_caps_credibility_rather_than_reducing_it():
    """The ceiling has to actually bind — otherwise the split is decorative."""
    claims = extract_claims("I grew my product to 40k users and 12k MRR in 2025.")
    for c in claims:
        c.status = "verified"
        c.ownership_confidence = 1.0
    arts = [{"url": "https://x.io", "ok": True, "modality": "live_product"},
            {"url": "https://github.com/a/b", "ok": True, "modality": "code_host"},
            {"url": "https://apps.apple.com/x", "ok": True, "modality": "app_store"}]
    for c in claims:
        c.supporting_sources = ["https://x.io"]
    public = credibility(claims, accessibility(arts, claims))
    private = credibility(claims, accessibility([], claims))
    assert public["score"] > private["score"]
    assert private["ceiling_applied"] == 2.5 and private["score"] == 2.5
    assert public["score"] > 2.5, "verifiable work must be able to exceed the cap"


def test_contradiction_outranks_every_other_signal():
    claims = extract_claims("I grew my product to 40k users and 12k MRR in 2025.")
    for c in claims:
        c.status = "verified"
    good = credibility(claims, accessibility([], claims))["score"]
    claims[0].status = "contradicted"
    bad = credibility(claims, accessibility([], claims))["score"]
    assert bad <= 1.5 < good


def test_low_accessibility_routes_to_manual_verification():
    claims = extract_claims("We reached 20k users last year.")
    acc = accessibility([], claims)
    assert acc["band"] == "low" and acc["needs_manual_verification"]


def test_contradiction_is_the_only_negative_evidence():
    assert STATUS_WEIGHT["contradicted"] < 0
    assert all(v >= 0 for k, v in STATUS_WEIGHT.items() if k != "contradicted")
    assert STATUS_WEIGHT["self_asserted"] > 0, "saying a checkable thing is not nothing"


def test_claims_flag_negation_and_third_party_attribution():
    neg = extract_claims("I have never had 10k users on anything.")
    third = extract_claims("Our competitor raised 10m ARR last year.")
    mine = extract_claims("I grew my product to 12k users over eight months.")
    assert neg and neg[0].negated and neg[0].status == "irrelevant"
    assert third and third[0].third_party and third[0].ownership_confidence < 0.3
    assert mine and not mine[0].negated and mine[0].ownership_confidence > 0.5


def test_duplicate_claims_collapse():
    c = extract_claims("I have 5k users. Elsewhere: I have 5k users.")
    assert len(detect_duplicates(c)) < len(c)


def test_contradiction_detection_flags_inconsistent_magnitudes():
    c = extract_claims("We had 1k users in spring. We had 90k users in spring.")
    assert detect_contradictions(c)


# --- evidence layer: normalized multi-source ingestion ----------------------

def _make_pdf(page_texts: list[str]) -> bytes:
    """A minimal, hand-built multi-page PDF with a real text layer — enough
    for pypdf to read back, without pulling in a PDF-writing dependency just
    for tests. No compression, no fonts beyond base Helvetica."""
    n = len(page_texts)
    kids = " ".join(f"{3 + i} 0 R" for i in range(n))
    font_num = 3 + n
    content_start = font_num + 1
    objs = ["<</Type/Catalog/Pages 2 0 R>>",
            f"<</Type/Pages/Kids[{kids}]/Count {n}>>"]
    for _ in page_texts:
        objs.append(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
                    f"/Resources<</Font<</F1 {font_num} 0 R>>>>"
                    f"/Contents {content_start + len(objs) - 2} 0 R>>")
    objs.append("<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    for t in page_texts:
        esc = t.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        stream = f"BT /F1 12 Tf 72 700 Td ({esc}) Tj ET"
        objs.append(f"<</Length {len(stream)}>>stream\n{stream}\nendstream")

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for i, o in enumerate(objs, start=1):
        offsets.append(buf.tell())
        buf.write(f"{i} 0 obj{o}endobj\n".encode("latin-1"))
    xref_start = buf.tell()
    total = len(objs) + 1
    buf.write(f"xref\n0 {total}\n".encode())
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(f"trailer<</Size {total}/Root 1 0 R>>\nstartxref\n{xref_start}\n%%EOF".encode())
    return buf.getvalue()


def _pipeline_with_docs(documents, offline=True):
    import tempfile
    r = load_rubric(ROOT / "rubric.yaml")
    p = Pipeline(r, out_dir=tempfile.mkdtemp(), offline=offline)
    result = p.load(SAMPLE, documents=documents)
    return p, r, result


def test_csv_only_ingestion_is_unaffected_by_the_evidence_layer():
    """Loading a CSV with no documents must look exactly like the world before
    the evidence layer existed: one application_form span per free-text
    answer, no attachments, and a normal Stage A run."""
    p, r, result = _pipeline_with_docs(None)
    assert result["documents"] == {"matched": [], "unmatched": [], "unreadable": []}
    assert p.apps
    for a in p.apps:
        assert a.attachments == []
        assert a.evidence, f"{a.id} has no evidence spans"
        assert all(s.source_type == "application_form" and s.applicant_supplied
                   for s in a.evidence)
    funnel = p.stage_a()
    assert funnel["N"] == len(p.apps)
    for a in p.apps:
        assert all(c.source_type == "application_form" and c.applicant_supplied
                   for c in a.claims)


def test_linkedin_pdf_is_ingested_and_flows_into_claims():
    aid = "A0001"
    pdf = _make_pdf(["LinkedIn profile: Founder at Acme, grew the product to "
                     "77k users and 9k MRR."])
    p, r, result = _pipeline_with_docs(
        [{"filename": f"{aid}-linkedin.pdf", "data": pdf}])
    assert result["documents"]["matched"] == [
        {"filename": f"{aid}-linkedin.pdf", "id": aid, "source_type": "linkedin_pdf",
         "pages": 1, "readable_pages": 1}]
    app = next(a for a in p.apps if a.id == aid)
    li_spans = [s for s in app.evidence if s.source_type == "linkedin_pdf"]
    assert len(li_spans) == 1 and li_spans[0].applicant_supplied and li_spans[0].ok
    assert "77k users" in app.text

    p.stage_a()
    app = next(a for a in p.apps if a.id == aid)
    li_claims = [c for c in app.claims if c.source_type == "linkedin_pdf"]
    assert li_claims, "no claim was attributed to the LinkedIn PDF"
    assert all(c.applicant_supplied for c in li_claims)
    assert any("77k" in c.text for c in li_claims)


def test_cv_pdf_ingestion_preserves_page_references():
    aid = "A0002"
    pdf = _make_pdf(["Experience: shipped a 40k-user product in 2023.",
                     "Education: BSc Computer Science."])
    p, r, result = _pipeline_with_docs([{"filename": f"{aid}-cv.pdf", "data": pdf}])
    assert result["documents"]["matched"][0]["source_type"] == "cv_pdf"
    assert result["documents"]["matched"][0]["pages"] == 2
    app = next(a for a in p.apps if a.id == aid)
    cv_spans = sorted((s for s in app.evidence if s.source_type == "cv_pdf"),
                      key=lambda s: s.location)
    assert [s.location for s in cv_spans] == ["page 1 of 2", "page 2 of 2"]
    assert "BSc" in cv_spans[1].text and "40k-user" in cv_spans[0].text


def test_provenance_is_retained_per_claim_and_per_span():
    """Every claim can name where it came from, and whether that source was
    applicant-supplied-and-unverified or independently fetched by this
    system — the distinction the whole module exists to preserve."""
    row = {"traction": "We reached 12k users in 2025."}
    spans = form_spans(row, ["traction"])
    assert spans[0].source_type == "application_form"
    assert spans[0].applicant_supplied is True
    assert spans[0].location == "column: traction"

    pdf_span = pdf_spans(_make_pdf(["Grew to 30k followers."]), "linkedin_pdf", "x.pdf")[0]
    assert pdf_span.source_type == "linkedin_pdf" and pdf_span.applicant_supplied is True
    assert pdf_span.location == "page 1 of 1"

    claims = detect_duplicates(extract_claims("We reached 12k users in 2025."))
    attribute(claims, spans)
    assert claims[0].source_type == "application_form"
    assert claims[0].applicant_supplied is True
    assert claims[0].location == "column: traction"

    from exposure_select.rubric import Applicant
    app = Applicant(id="G1", github="octocat",
                    signals={"github": {"ok": True, "repo_text": "an inference runtime"}},
                    artifacts=[{"url": "https://p.example.com", "ok": True,
                               "body": "we charge $40/mo", "title": "Pricing"}],
                    website="https://p.example.com")
    fetched = artifact_spans(app)
    assert {s.source_type for s in fetched} == {"github", "website"}
    assert all(s.applicant_supplied is False for s in fetched)


def test_malformed_or_unreadable_attachments_are_reported_not_dropped():
    """A garbled PDF, and a file nobody can match to an applicant, must both
    surface as an explicit reason to the reviewer — never raise, never
    silently vanish, and never get attached to the wrong person. An
    unrecognised *document type* (id resolved, filename says nothing about
    which kind of PDF it is) is not a safety issue and safely falls back to
    other_pdf — only applicant identity is allowed to block ingestion."""
    from exposure_select.rubric import Applicant
    junk = b"this is not a pdf, just some bytes pretending to be one " * 5
    report = attach_documents(
        [Applicant(id="A0001")],
        [{"filename": "A0001-cv.pdf", "data": junk},
         {"filename": "ZZZZ-linkedin.pdf", "data": _make_pdf(["hello"])},
         {"filename": "A0001-mystery.pdf", "data": _make_pdf(["hello"])}])
    assert [m["filename"] for m in report["matched"]] == ["A0001-mystery.pdf"]
    assert report["matched"][0]["source_type"] == "other_pdf"
    assert len(report["unreadable"]) == 1
    assert report["unreadable"][0]["id"] == "A0001"
    assert "unreadable" in report["unreadable"][0]["reason"].lower()
    assert len(report["unmatched"]) == 1
    assert report["unmatched"][0]["filename"] == "ZZZZ-linkedin.pdf"
    assert "applicant" in report["unmatched"][0]["reason"].lower()

    # Pipeline.load must not crash on a batch that includes junk attachments.
    p, r, result = _pipeline_with_docs(
        [{"filename": "A0001-cv.pdf", "data": junk}])
    assert result["documents"]["unreadable"]
    p.stage_a()  # still runs to completion


# --- document mapping: explicit resolution over filename inference ----------

def test_id_based_filename_inference_still_works():
    """The Phase-1 convenience — a filename that starts with a known
    applicant id — keeps resolving unassisted."""
    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0042", name="Ada Acar"), Applicant(id="A0007", name="Baran Kaya")]
    report = attach_documents(apps, [{"filename": "A0042-linkedin.pdf",
                                      "data": _make_pdf(["hello"])}])
    assert report["matched"] == [{"filename": "A0042-linkedin.pdf", "id": "A0042",
                                  "source_type": "linkedin_pdf", "pages": 1,
                                  "readable_pages": 1}]
    cand = candidate_applicant("A0042-linkedin.pdf", [(a.id, a.name) for a in apps])
    assert cand == {"id": "A0042", "status": "id_match", "candidates": []}


def test_unambiguous_name_based_filename_inference_works():
    """A real-world filename with no id in it at all — 'Ada Acar LinkedIn.pdf'
    — must still resolve when exactly one applicant's name is in it."""
    pairs = [("A0042", "Ada Acar"), ("A0007", "Baran Kaya")]
    cand = candidate_applicant("Ada Acar LinkedIn.pdf", pairs)
    assert cand == {"id": "A0042", "status": "name_match", "candidates": []}

    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0042", name="Ada Acar"), Applicant(id="A0007", name="Baran Kaya")]
    report = attach_documents(apps, [{"filename": "Ada Acar LinkedIn.pdf",
                                      "data": _make_pdf(["Founder, 50k users."])}])
    assert report["matched"][0]["id"] == "A0042"
    app = next(a for a in apps if a.id == "A0042")
    assert app.evidence and app.evidence[0].source_type == "linkedin_pdf"


def test_ambiguous_name_match_does_not_silently_attach():
    """Two applicants who share a name must never have a document guessed
    onto one of them — this is exactly the wrong-person failure the mapping
    step exists to prevent."""
    pairs = [("A0001", "Ada Acar"), ("A0002", "Ada Acar")]
    cand = candidate_applicant("Ada Acar CV.pdf", pairs)
    assert cand["id"] is None and cand["status"] == "ambiguous"
    assert set(cand["candidates"]) == {"A0001", "A0002"}

    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0001", name="Ada Acar"), Applicant(id="A0002", name="Ada Acar")]
    report = attach_documents(apps, [{"filename": "Ada Acar CV.pdf",
                                      "data": _make_pdf(["hello"])}])
    assert report["matched"] == []
    assert len(report["unmatched"]) == 1
    assert "more than one applicant" in report["unmatched"][0]["reason"]
    assert all(not a.evidence for a in apps), \
        "an ambiguous document must not land in anyone's evidence"


def test_turkish_ascii_filename_matches_the_correct_diacritic_name():
    """A filename typed with plain ASCII must still match a CSV name spelled
    with the correct Turkish letters — ı/İ, ş, ğ, ç, ö, ü have no accent to
    strip the way é does, so this needs an explicit equivalence, not just a
    generic Unicode fold."""
    pairs = [("A0001", "Sarp Aydın"), ("A0002", "Baran Kaya")]
    for filename in ("Sarp Aydin LinkedIn.pdf", "Sarp Aydın LinkedIn.pdf",
                     "SARP AYDIN.pdf"):
        cand = candidate_applicant(filename, pairs)
        assert cand == {"id": "A0001", "status": "name_match", "candidates": []}, filename


def test_turkish_ascii_filename_matches_ozturk():
    pairs = [("A0017", "Nil Öztürk"), ("A0038", "Emre Kaya")]
    cand = candidate_applicant("Nil_Ozturk_resume.pdf", pairs)
    assert cand == {"id": "A0017", "status": "name_match", "candidates": []}
    cand = candidate_applicant("Nil Öztürk CV.pdf", pairs)
    assert cand == {"id": "A0017", "status": "name_match", "candidates": []}
    # surname alone must not match — only the full ASCII-or-Turkish name does
    cand = candidate_applicant("Ozturk_resume.pdf", pairs)
    assert cand["id"] is None and cand["status"] == "none"


def test_turkish_ascii_filename_matches_sahin():
    pairs = [("A0006", "Bora Şahin"), ("A0099", "Someone Else")]
    cand = candidate_applicant("Bora Sahin - LinkedIn.pdf", pairs)
    assert cand == {"id": "A0006", "status": "name_match", "candidates": []}
    cand = candidate_applicant("bora sahin.pdf", pairs)
    assert cand == {"id": "A0006", "status": "name_match", "candidates": []}


def test_turkish_normalization_collision_stays_ambiguous():
    """Two applicants whose names differ only by Turkish spelling collapse to
    the same normalized form — that must still be reported as ambiguous, not
    silently resolved to whichever happens to be first."""
    pairs = [("A0001", "Aydın Kaya"), ("A0002", "Aydin Kaya")]
    cand = candidate_applicant("Aydin Kaya CV.pdf", pairs)
    assert cand["id"] is None and cand["status"] == "ambiguous"
    assert set(cand["candidates"]) == {"A0001", "A0002"}

    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0001", name="Aydın Kaya"), Applicant(id="A0002", name="Aydin Kaya")]
    report = attach_documents(apps, [{"filename": "Aydin Kaya CV.pdf",
                                      "data": _make_pdf(["hello"])}])
    assert report["matched"] == []
    assert len(report["unmatched"]) == 1
    assert all(not a.evidence for a in apps)


def test_arbitrary_filename_can_be_explicitly_assigned():
    """'profile.pdf' names nobody and nothing — but an explicit, reviewer-
    resolved id (what the mapping UI sends once a reviewer picks someone
    from the dropdown) must still attach it correctly."""
    pairs = [("A0042", "Ada Acar")]
    cand = candidate_applicant("profile.pdf", pairs)
    assert cand["id"] is None and cand["status"] == "none"

    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0042", name="Ada Acar")]
    report = attach_documents(apps, [{"filename": "profile.pdf", "id": "A0042",
                                      "source_type": "portfolio_pdf",
                                      "data": _make_pdf(["hello"])}])
    assert report["matched"] == [{"filename": "profile.pdf", "id": "A0042",
                                  "source_type": "portfolio_pdf", "pages": 1,
                                  "readable_pages": 1}]


def test_inferred_document_type_can_be_overridden():
    """A filename that would infer linkedin_pdf must still take an explicit,
    reviewer-chosen type instead — the override always wins."""
    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0001", name="")]
    assert suggest_mapping([(a.id, a.name) for a in apps], "A0001-linkedin.pdf"
                           )["suggested_type"] == "linkedin_pdf"
    report = attach_documents(apps, [{"filename": "A0001-linkedin.pdf", "id": "A0001",
                                      "source_type": "cv_pdf",
                                      "data": _make_pdf(["hello"])}])
    assert report["matched"][0]["source_type"] == "cv_pdf"
    assert apps[0].evidence[0].source_type == "cv_pdf"


def test_explicit_mapping_determines_evidence_span_provenance():
    """The final EvidenceSpan must reflect the resolved mapping — not
    whatever the filename alone would have suggested."""
    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0001", name="Someone Else"), Applicant(id="A0002", name="Right Person")]
    # Filename inference would suggest nothing useful; the reviewer resolved
    # it to A0002 as a résumé PDF.
    attach_documents(apps, [{"filename": "scan007.pdf", "id": "A0002",
                            "source_type": "resume_pdf",
                            "data": _make_pdf(["Shipped to 9k users."])}])
    a1, a2 = apps
    assert a1.evidence == []
    assert len(a2.evidence) == 1
    span = a2.evidence[0]
    assert span.source_type == "resume_pdf"
    assert span.applicant_supplied is True
    assert span.location == "page 1 of 1"


def test_no_document_enters_evidence_without_a_resolved_applicant():
    """Whatever the reason — ambiguous name, unknown id, unmatched filename —
    an unresolved document must never appear in any applicant's evidence."""
    from exposure_select.rubric import Applicant
    apps = [Applicant(id="A0001", name="Ada Acar"), Applicant(id="A0002", name="Ada Acar"),
           Applicant(id="A0003", name="Someone Else")]
    attach_documents(apps, [
        {"filename": "Ada Acar Resume.pdf", "data": _make_pdf(["ambiguous name"])},
        {"filename": "no-idea-whose-this-is.pdf", "data": _make_pdf(["no match at all"])},
        {"filename": "A9999-cv.pdf", "data": _make_pdf(["unknown id"])},
    ])
    assert all(a.evidence == [] for a in apps)


def test_suggest_mappings_previews_without_ingesting_anything():
    """The mapping-preview endpoint's logic must be read-only: it can be
    called freely while a reviewer is still choosing files, before any PDF
    bytes exist, and must never mutate applicant state."""
    pairs = [("A0042", "Ada Acar"), ("A0007", "Baran Kaya")]
    out = suggest_mappings(pairs, ["A0042-linkedin.pdf", "Ada Acar CV.pdf",
                                   "Baran Kaya.pdf", "profile.pdf"])
    by_file = {s["filename"]: s for s in out}
    assert by_file["A0042-linkedin.pdf"]["match_status"] == "id_match"
    assert by_file["A0042-linkedin.pdf"]["suggested_applicant_id"] == "A0042"
    assert by_file["Ada Acar CV.pdf"]["match_status"] == "name_match"
    assert by_file["Ada Acar CV.pdf"]["suggested_type"] == "cv_pdf"
    assert by_file["Baran Kaya.pdf"]["suggested_applicant_id"] == "A0007"
    assert by_file["profile.pdf"]["match_status"] == "none"
    assert by_file["profile.pdf"]["suggested_applicant_id"] is None
    # every suggestion has a document type — type never blocks, unlike identity
    assert all(s["suggested_type"] for s in out)


def test_applicant_index_matches_load_applications_ids_and_names():
    """The mapping preview reads the CSV through load_applications itself, so
    a suggested id can never diverge from what ingestion actually produces."""
    from exposure_select.ingest import load_applications
    index = applicant_index(SAMPLE.read_text(encoding="utf-8-sig"))
    apps = load_applications(SAMPLE)
    assert [d["id"] for d in index] == [a.id for a in apps]
    assert [d["name"] for d in index] == [a.name for a in apps]


def test_triage_rejects_only_on_checkable_facts():
    """A probabilistic score must never end an application on its own."""
    from exposure_select.rubric import Applicant
    seen = set()
    empty = Applicant(id="E")
    assert hard_reject(pass1_features(empty, seen), empty)
    weak = Applicant(id="W", text="I would like to join. " * 12,
                     website="https://example.com")
    assert hard_reject(pass1_features(weak, set()), weak) is None


def test_review_budget_is_sublinear():
    """The central scalability constraint: dM/dN << 1."""
    cfg = load_rubric(ROOT / "rubric.yaml").triage
    sizes = [150, 1500, 15000, 150000]
    ms = [review_budget(n, cfg) for n in sizes]
    assert ms == sorted(ms)
    for i in range(1, len(sizes)):
        dm_dn = (ms[i] - ms[i - 1]) / (sizes[i] - sizes[i - 1])
        assert dm_dn < 0.15, f"dM/dN={dm_dn:.3f} at N={sizes[i]} is not << 1"
    assert ms[-1] / sizes[-1] < 0.02


def test_cascade_costs_less_than_uniform_processing():
    p, _ = _pipeline()
    f = p.funnel
    assert f["pass3_deep_read"] <= f["pass2_resolved"] <= f["N"]
    assert f["pass2_resolved"] + f["pass3_deep_read"] < 2 * f["N"]


def test_stage_a_keeps_the_strong_applicants():
    p, _ = _pipeline()
    good = {a.id for a in p.apps if a.website and a.product_urls and len(a.text) > 260}
    rc = recall_check(p.triage, good)
    assert rc["recall"] is not None and rc["recall"] >= 0.95, rc


def test_all_three_triage_bands_fire():
    """An empty band is a silent miscalibration that looks like normal output."""
    p, r = _pipeline()
    assert p.funnel["band_health"]["ok"], p.funnel["band_health"]["warnings"]
    for state in ("advance", "human_triage", "hold"):
        assert p.funnel[state] > 0, f"{state} band never fires"


def test_held_applicants_always_carry_a_reason():
    p, _ = _pipeline()
    for res in p.triage.values():
        if res.state in ("hold", "reject"):
            assert res.reason, f"{res.id} was set aside with no reason"


# --- Phase 2A: bounded, claim-driven external evidence research -------------

def _claim_and_app(text, name="Ada Acar"):
    """A single applicant with claims extracted and attributed exactly as
    triage.pass1_features does, without needing a full Pipeline run."""
    from exposure_select.rubric import Applicant
    app = Applicant(id="A1", name=name, text=text)
    claims = detect_duplicates(extract_claims(text))
    attribute(claims, [EvidenceSpan(text=text, source_type="application_form",
                                    source_label="application form")])
    app.claims = claims
    return app, claims


def _no_fetch(url, cache=None):
    raise AssertionError("fetch should not be called when nothing was found")


def _research_cfg(**overrides):
    cfg = dict(load_rubric(ROOT / "rubric.yaml").research)
    cfg.update(overrides)
    return cfg


def _pipeline_with_research(fixtures=None, fetch_fn=None, offline=True):
    import tempfile
    r = load_rubric(ROOT / "rubric.yaml")
    r.research = {**r.research, "enabled": True, "provider": "mock"}
    provider = MockSearchProvider(fixtures or {})
    model = DeterministicResearchModel()
    p = Pipeline(r, out_dir=tempfile.mkdtemp(), offline=offline,
                research_provider=provider, research_model=model,
                research_fetch_fn=fetch_fn or _no_fetch)
    p.load(SAMPLE)
    p.stage_a()
    return p, r


# -- search provider -----------------------------------------------------

def test_mock_provider_is_deterministic_and_normalises_queries():
    hits = [SearchHit(url="https://a.example.com", title="A", rank=1)]
    provider = MockSearchProvider({normalise_query('"Acme" "12k users"'): hits})
    r1 = provider.search('"Acme"   "12K Users"')
    r2 = provider.search('"Acme" "12k users"')
    assert r1.ok and r2.ok
    assert [h.url for h in r1.hits] == [h.url for h in r2.hits] == ["https://a.example.com"]
    r3 = provider.search("no such query")
    assert r3.ok is True and r3.hits == []


def test_null_provider_returns_no_hits():
    resp = NullSearchProvider().search("anything")
    assert resp.ok is True
    assert resp.hits == []


# -- consequential-claim selection and query generation -------------------

def test_research_disabled_by_default_produces_no_research():
    p, r = _pipeline()
    assert r.research.get("enabled") is False
    assert all(getattr(c, "research", None) is None
              for a in p.apps for c in (a.claims or []))


def test_only_consequential_claims_are_researched():
    text = " ".join(f"Our product Venture{i} reached {1000 * (i + 1)} users in 2024."
                    for i in range(6))
    app, claims = _claim_and_app(text)
    cfg = _research_cfg(max_claims=3)
    picked = select_consequential_claims(app, cfg)
    assert len(picked) == 3
    assert [c.quantity for c in picked] == sorted((c.quantity for c in picked), reverse=True)
    assert picked[0].quantity == max(c.quantity for c in claims if c.quantity)


def test_negated_and_third_party_claims_are_never_researched():
    """The valid claim is kept well outside claims.py's 110-character
    context window from the negated/third-party sentences, via a plain
    filler paragraph with no quantities in it — otherwise the window
    bleeds backward across the sentence boundary and marks the valid claim
    third-party too (extract_claims's context is a window in the raw text,
    not a sentence boundary)."""
    text = ("Our product Kestrel Labs reached 12,000 users in 2024. "
           "This paragraph exists only to add enough plain distance in the "
           "text that the context window used for one quantity does not "
           "overlap with the context window used for a different quantity "
           "mentioned later on, since the extraction window looks a fixed "
           "number of characters in each direction around every match found. "
           "We have not reached 50,000 users this year. "
           "Our competitor raised 10 million dollars for 500 employees.")
    app, claims = _claim_and_app(text)
    negated_or_third = {c.fingerprint for c in claims if c.negated or c.third_party}
    assert negated_or_third, "fixture must actually contain a negated/third-party claim"
    picked = select_consequential_claims(app, _research_cfg())
    assert picked, "fixture must actually contain a valid, pickable claim"
    assert all(c.fingerprint not in negated_or_third for c in picked)


def test_queries_are_bounded_per_claim_and_deduplicated():
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg(max_queries_per_claim=2)
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    assert 0 < len(queries) <= 2
    assert len(queries) == len(set(normalise_query(q) for q in queries))


def test_application_text_never_appears_in_a_query():
    text = ("Our product Kestrel Labs reached 12,000 users in 2024, and along the "
           "way we learned an enormous amount about distribution that nobody else "
           "in our specific extremely niche corner of the market seems to grasp.")
    app, claims = _claim_and_app(text)
    cfg = _research_cfg()
    words = text.split()
    long_substrings = [" ".join(words[i:i + 6]) for i in range(len(words) - 6)]
    found_any_claim = False
    for claim in select_consequential_claims(app, cfg):
        found_any_claim = True
        entities = entity_terms(app, claim)
        for q in generate_queries(app, claim, entities, cfg):
            for sub in long_substrings:
                assert sub.lower() not in q.lower(), (sub, q)
    assert found_any_claim


# -- privacy / denylist ----------------------------------------------------

def test_no_query_contains_protected_or_personal_terms():
    bad = ['"Ada Acar" pregnant', '"Kestrel Labs" religion', '"Kestrel Labs" ethnicity',
          '"Kestrel Labs" sexual orientation', '"Kestrel Labs" disability',
          '"Ada Acar" home address', '"Ada Acar" phone number', '"Ada Acar" divorce',
          '"Kestrel Labs" arrest', '"Kestrel Labs" lawsuit', '"Kestrel Labs" scandal',
          '"Ada Acar" mugshot', '"Kestrel Labs" controversy']
    for q in bad:
        allowed, reason = query_allowed(q, "Ada Acar")
        assert not allowed, q
        assert reason


def test_no_query_is_a_bare_identity_search():
    allowed, reason = query_allowed('"Ada Acar"', "Ada Acar")
    assert not allowed and reason
    allowed2, _ = query_allowed('"Ada Acar" "Kestrel Labs"', "Ada Acar")
    assert allowed2


# -- provider failure vs. a specific blocked source ------------------------

class _FailingProvider(SearchProvider):
    name = "failing"

    def search(self, query, k=3):
        return SearchResponse(hits=[], ok=False, error="search backend unreachable")


class _CountingModel(DeterministicResearchModel):
    def __init__(self):
        self.calls = 0

    def classify(self, req):
        self.calls += 1
        return super().classify(req)


def test_provider_failure_is_a_neutral_research_state_not_a_finding():
    """Corrected per review: a dead search backend must never be recorded as
    an `inaccessible` finding about a source — it is a research-level state,
    and the model is never even called."""
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg()
    model = _CountingModel()
    research_applicant(app, _FailingProvider(), model, cfg,
                       fetch_fn=lambda u, c=None: {"ok": False})
    claim = next(c for c in app.claims if getattr(c, "research", None) is not None)
    rr = claim.research
    assert rr.provider_ok is False
    assert rr.provider_error
    assert rr.findings == []
    assert rr.sources == []
    assert rr.outcome == "research_unavailable"
    assert model.calls == 0


def test_blocked_discovered_source_is_inert_outside_claim_research():
    """Corrected per review: a blocked discovered source must not change
    evidence accessibility or any queue in Phase 2A — it is visible only as
    `sources_blocked` under that claim's ClaimResearch."""
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg()
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    fixtures = {normalise_query(q): [SearchHit(url="https://paywalled.example.com/x", title="x")]
               for q in queries}
    acc_before = accessibility(app.artifacts, app.claims)

    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": False, "status": 403, "error": "forbidden"})

    rr = claim.research
    assert rr.outcome == "sources_blocked"
    assert rr.sources and rr.sources[0].blocked is True
    assert rr.findings[0].relationship == "inaccessible"
    acc_after = accessibility(app.artifacts, app.claims)
    assert acc_after == acc_before
    assert app.artifacts == []


def test_research_does_not_change_queue_membership():
    off, _ = _pipeline()
    on, _ = _pipeline_with_research()
    off_q = {name: sorted(ids) for name, ids in queues(off.table()).items()}
    on_q = {name: sorted(ids) for name, ids in queues(on.table()).items()}
    assert off_q == on_q


# -- finds, fetches, and attributes evidence correctly ----------------------

def test_research_finds_and_attributes_a_corroborating_source():
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg()
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    assert entities and entities[0] == "Kestrel Labs"
    queries = generate_queries(app, claim, entities, cfg)
    assert queries

    page_body = ("Kestrel Labs announced today that the product has reached "
                "12,000 users, the company said in a release.")
    fixtures = {normalise_query(q): [SearchHit(url="https://news.example.com/kestrel",
                                              title="Kestrel Labs update", rank=1)]
               for q in queries}

    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": True, "status": 200,
                                                   "title": "Kestrel Labs update",
                                                   "body": page_body})

    rr = claim.research
    assert rr is not None and rr.searched is True
    assert rr.outcome == "corroboration_found"
    finding = next(f for f in rr.findings if f.relationship == "supports")
    assert finding.quote_verified is True
    assert finding.quote in page_body
    assert finding.source_url == "https://news.example.com/kestrel"


def test_discovered_span_is_marked_independently_discovered():
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg()
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    fixtures = {normalise_query(q): [SearchHit(url="https://news.example.com/kestrel", title="t")]
               for q in queries}
    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": True, "status": 200, "title": "t",
                                                   "body": "Kestrel Labs reported growth."})
    discovered = [s for s in app.evidence if s.discovery == "independently_discovered"]
    assert discovered
    assert all(s.applicant_supplied is False for s in discovered)
    assert all(s.source_type == "discovered_url" for s in discovered)


def test_discovered_span_cannot_steal_attribution_from_an_applicant_claim():
    from exposure_select.evidence import discovered_span
    text = "We reached 12,000 users in 2024."
    claims = detect_duplicates(extract_claims(text))
    form_span = EvidenceSpan(text=text, source_type="application_form",
                             source_label="application form")
    src = DiscoveredSource(url="https://news.example.com/x", title="x", fetch_ok=True)
    disc = discovered_span(src, "We reached 12,000 users in 2024. Independent coverage.",
                           '"Acme" "12k users"')
    # The discovered span is listed FIRST — if attribute() did not exclude
    # independently-discovered spans, it would win both the substring match
    # and the fallback default.
    attribute(claims, [disc, form_span])
    assert claims[0].source_type == "application_form"
    assert claims[0].applicant_supplied is True


# -- deterministic model ----------------------------------------------------

def test_deterministic_model_never_emits_contradicts():
    model = DeterministicResearchModel()
    req = ClassificationRequest(
        claim_text="grew to 12,000 users", claim_type="traction",
        claim_context="we grew to 12,000 users", quantity=12000, unit="users",
        entity="Kestrel Labs", source_url="https://x.example.com", source_title="x",
        source_text="Kestrel Labs actually only had 500 users, far below what was claimed.")
    result = model.classify(req)
    assert result.relationship != "contradicts"


def test_unverified_quote_is_discarded_as_fabrication():
    class _FabricatingModel(ResearchModel):
        name = "fabricator"

        def classify(self, req):
            return ClassificationResult("supports", 0.9, "looks right",
                                        "this exact sentence is not in the source")

    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    cfg = _research_cfg()
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    fixtures = {normalise_query(q): [SearchHit(url="https://x.example.com", title="x")]
               for q in queries}
    research_applicant(app, MockSearchProvider(fixtures), _FabricatingModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": True, "status": 200, "title": "x",
                                                   "body": "Kestrel Labs is a small startup "
                                                          "based in Berlin."})
    finding = claim.research.findings[0]
    assert finding.relationship == "irrelevant"
    assert finding.quote_verified is False
    assert finding.quote == ""


def test_ollama_model_degrades_cleanly_when_unreachable():
    """No real Ollama server is required for this suite — an unreachable
    endpoint must fail closed into 'inaccessible', never raise."""
    model = OllamaResearchModel(url="http://127.0.0.1:1", timeout=1.0)
    req = ClassificationRequest(
        claim_text="grew to 12,000 users", claim_type="traction",
        claim_context="we grew to 12,000 users", quantity=12000, unit="users",
        entity="Kestrel Labs", source_url="https://x.example.com", source_title="x",
        source_text="Kestrel Labs reported strong growth.")
    result = model.classify(req)
    assert result.relationship == "inaccessible"
    assert result.rationale


# -- research never mutates claim state, and absence is neutral ------------

def test_research_never_writes_claim_status_or_supporting_sources():
    off, r = _pipeline()
    cfg = r.research
    app = next((a for a in off.apps if select_consequential_claims(a, cfg)), None)
    assert app is not None, "sample data must contain at least one consequential claim"
    claim = select_consequential_claims(app, cfg)[0]
    before_status = claim.status
    before_supporting = list(claim.supporting_sources)
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    fixtures = {normalise_query(q): [SearchHit(url="https://news.example.com/found", title="t")]
               for q in queries}
    page = f"{entities[0] if entities else ''} reported strong growth this year."
    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": True, "status": 200, "title": "t",
                                                   "body": page})
    assert claim.status == before_status
    assert claim.supporting_sources == before_supporting
    assert claim.research is not None


def test_no_corroboration_does_not_change_credibility():
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    acc_before = accessibility(app.artifacts, app.claims)
    cred_before = credibility(app.claims, acc_before)
    research_applicant(app, MockSearchProvider({}), DeterministicResearchModel(),
                       _research_cfg(), fetch_fn=_no_fetch)
    claim = next(c for c in app.claims if getattr(c, "research", None) is not None)
    assert claim.research.outcome == "no_corroboration_found"
    acc_after = accessibility(app.artifacts, app.claims)
    cred_after = credibility(app.claims, acc_after)
    assert acc_after == acc_before
    assert cred_after == cred_before


def test_discovered_sources_never_enter_artifacts_or_applicant_text():
    off, r = _pipeline()
    cfg = r.research
    app = next((a for a in off.apps if select_consequential_claims(a, cfg)), None)
    assert app is not None
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    assert queries
    fixtures = {normalise_query(q): [SearchHit(url="https://news.example.com/found", title="t")]
               for q in queries}

    before_artifacts = list(app.artifacts)
    before_text = app.text
    before_corpus = derive_signals(app)["corpus"]

    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=lambda u, c=None: {"ok": True, "status": 200, "title": "t",
                                                   "body": "irrelevant filler text about "
                                                          "something else entirely."})

    assert app.artifacts == before_artifacts
    assert app.text == before_text
    assert derive_signals(app)["corpus"] == before_corpus
    assert any(s.discovery == "independently_discovered" for s in app.evidence)


# -- non-interference at the whole-Pipeline level ---------------------------

def test_research_does_not_change_review_worthiness_or_triage_state():
    off, _ = _pipeline()
    on, _ = _pipeline_with_research()
    off_map = {i: (r.state, round(r.review_worthiness, 6)) for i, r in off.triage.items()}
    on_map = {i: (r.state, round(r.review_worthiness, 6)) for i, r in on.triage.items()}
    assert off_map == on_map


def test_research_does_not_change_credibility_or_accessibility():
    off, _ = _pipeline()
    on, _ = _pipeline_with_research()
    off_map = {a.id: ((a.signals.get("research_pack") or {}).get("accessibility"),
                      (a.signals.get("research_pack") or {}).get("credibility"))
              for a in off.apps}
    on_map = {a.id: ((a.signals.get("research_pack") or {}).get("accessibility"),
                     (a.signals.get("research_pack") or {}).get("credibility"))
             for a in on.apps}
    assert off_map == on_map


def test_research_does_not_change_qualification():
    off, r = _pipeline()
    on, _ = _pipeline_with_research()
    off.stage_b_propose()
    on.stage_b_propose()
    off_pool, on_pool = off.review_pool(), on.review_pool()
    off_rows = [{"id": a.id, "directions": {k: 2.0 for k in r.direction_keys},
                "quality": {k: 3.0 for k in r.quality_keys}} for a in off_pool]
    on_rows = [{"id": a.id, "directions": {k: 2.0 for k in r.direction_keys},
               "quality": {k: 3.0 for k in r.quality_keys}} for a in on_pool]
    off.apply_scores(off_rows, "t")
    on.apply_scores(on_rows, "t")
    off_n = qualified_set(off_pool, r)["n_qualified"]
    on_n = qualified_set(on_pool, r)["n_qualified"]
    assert off_n == on_n == len(off_pool) == len(on_pool)


# -- reviewer-facing pack, config exposure, and packaging hygiene -----------

def test_research_pack_includes_research_summary():
    from exposure_select.claims import research_pack
    app, claims = _claim_and_app("Our product Kestrel Labs reached 12,000 users in 2024.")
    pack = research_pack(app)
    assert "research" in pack
    assert pack["research"]["n_claims_researched"] == 0

    cfg = _research_cfg()
    claim = select_consequential_claims(app, cfg)[0]
    entities = entity_terms(app, claim)
    queries = generate_queries(app, claim, entities, cfg)
    fixtures = {normalise_query(q): [] for q in queries}
    research_applicant(app, MockSearchProvider(fixtures), DeterministicResearchModel(), cfg,
                       fetch_fn=_no_fetch)

    pack2 = research_pack(app)
    assert pack2["research"]["n_claims_researched"] == 1
    assert pack2["research"]["outcomes"].get("no_corroboration_found") == 1
    claim_dict = next(c for c in pack2["claims"] if c["fingerprint"] == claim.fingerprint)
    assert claim_dict["research"]["outcome"] == "no_corroboration_found"


def test_api_config_exposes_research_enabled_flag():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_serve_research_cfg", ROOT / "serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.api_config({})
    assert cfg.get("research_enabled") is False


def test_no_provider_sdk_is_imported_in_the_research_path():
    src_dir = ROOT / "src" / "exposure_select"
    if not src_dir.is_dir():
        src_dir = ROOT
    banned = re.compile(r"\bimport anthropic\b|\bimport openai\b|"
                        r"ANTHROPIC_API_KEY|OPENAI_API_KEY", re.I)
    for name in ("search.py", "research_model.py", "research.py"):
        text = (src_dir / name).read_text(encoding="utf-8")
        assert not banned.search(text), name


# --- Stage B: qualification --------------------------------------------------

def test_agency_and_reciprocity_are_never_machine_proposed():
    p, r = _pipeline()
    p.stage_b_propose()
    pool = p.review_pool()
    assert pool
    for a in pool:
        props = {x["item"]: x for x in a.signals["proposals"]}
        assert props["agency"]["proposed"] is None
        assert props["agency"]["source"] == "human_only"
        assert props["reciprocity"]["proposed"] is None


def test_accessibility_is_not_a_quality_item():
    r = load_rubric(ROOT / "rubric.yaml")
    assert "evidence_verifiability" not in r.quality_keys
    assert "claim_credibility" in r.quality_keys and "agency" in r.quality_keys
    blob = " ".join(str(v) for v in r.policy["gates"])
    assert "accessib" not in blob.lower()


def test_qualification_ignores_composition_entirely():
    """Whether someone is admissible must not depend on the rest of the pool."""
    p, r = _pipeline()
    p.stage_b_propose()
    pool = p.review_pool()
    rows = [{"id": a.id, "directions": {k: 2.0 for k in r.direction_keys},
             "quality": {k: 3.0 for k in r.quality_keys}} for a in pool]
    p.apply_scores(rows, "t")
    full = qualified_set(pool, r)["n_qualified"]
    half = qualified_set(pool[: len(pool) // 2], r)["n_qualified"]
    assert half == len(pool) // 2 and full == len(pool)


def test_unscored_applicants_cannot_qualify():
    p, r = _pipeline()
    p.stage_b_propose()
    res = qualified_set(p.review_pool(), r)
    assert res["n_qualified"] == 0
    assert all("unscored" in " ".join(b["reasons"]) or b["reasons"]
               for b in res["blocked"])


# --- Stage C: robustness, locks, comparison ----------------------------------

def _scored_pipeline(seed=5):
    import random as _r
    p, r = _pipeline()
    p.stage_b_propose()
    pool = p.review_pool()
    dk = r.direction_keys
    rows = []
    for i, a in enumerate(pool):
        g = _r.Random(seed * 1000 + i)
        prim = g.choice(range(len(dk)))
        rows.append({"id": a.id,
                     "directions": {k: (4 if j == prim else g.choice([0, 0, 1, 2]))
                                    for j, k in enumerate(dk)},
                     "quality": {k: g.choice([2, 3, 3, 4]) for k in r.quality_keys}})
    p.apply_scores(rows, "t")
    return p, r


def _stress_pool(n=200, seed=1):
    """The synthetic skew fixture the robustness redesign was argued from.

    Eight archetypes with two dominant ones, one-hot direction profiles plus
    integer noise, quality uniform. Its defining property is that the marginal
    seats are near-ties: the quality gap at seat 25 is ~0.016 on a spread of
    ~2.17, which is why it is the right fixture for asking what an analysis
    does when the pool genuinely cannot separate the boundary.
    """
    rng = np.random.default_rng(seed)
    arch = rng.choice(8, size=n, p=[.30, .34, .07, .07, .06, .06, .05, .05])
    X = np.clip(np.eye(8)[arch] * 4 + rng.integers(0, 3, (n, 8)), 0, 4).astype(float)
    return X, rng.uniform(1.6, 3.8, n)


def test_stage_c_runs_only_inside_the_qualified_set():
    p, r = _scored_pipeline()
    res = p.stage_c(k=10, n_draws=20)
    qual = {a.id for a in qualified_set(p.review_pool(), r)["qualified"]}
    assert set(res["selected"]) <= qual
    assert set(res["ids"]) == qual


# --- the deterministic recommendation is frozen ------------------------------

def test_deterministic_recommendation_matches_golden_values():
    """THE migration test. The redesign changes what is reported ABOUT the
    recommendation, never the recommendation. These numbers were captured from
    the pre-split implementation and must not move."""
    X, q = _stress_pool()
    sel, trace, meta = select_batch(X, q, k=25)
    assert sel == [101, 178, 193, 51, 127, 1, 107, 98, 112, 62, 162, 37, 169,
                   176, 50, 137, 46, 10, 44, 188, 32, 54, 111, 140, 163]
    assert [t["index"] for t in trace] == sel          # pick ORDER, not just membership
    assert abs(meta["logdet"] - 46.392333890537614) < 1e-9
    assert abs(meta["sigma"] - 0.6983218257374448) < 1e-12
    assert abs(meta["shrinkage_alpha"] - 0.9857944781449415) < 1e-12
    assert abs(meta["soft_norm_c"] - 7.845734387836579) < 1e-9


def test_deterministic_recommendation_is_unchanged_by_either_analysis():
    """Neither analysis may feed back into the answer, including through RNG
    state or by mutating the inputs it was handed."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()
    before = select_batch(X, q, k=25)
    X_copy, q_copy = X.copy(), q.copy()
    decision_stability(X, q, r, k=25, n_draws=25)
    specification_sensitivity(X, q, r, k=25)
    after = select_batch(X, q, k=25)
    assert before[0] == after[0]
    assert before[2]["logdet"] == after[2]["logdet"]
    assert np.array_equal(X, X_copy) and np.array_equal(q, q_copy)


def test_quality_scalar_is_untouched_by_the_reference_coding():
    """Plumbing quality items into Stage C must not perturb q. The linear
    coding is the identity, and the reference specification short-circuits it
    rather than relying on that — this pins both halves."""
    r = load_rubric(ROOT / "rubric.yaml")
    rng = random.Random(3)
    for _ in range(200):
        s = {k: rng.choice([0, 1, 2, 3, 4, None]) for k in r.quality_keys}
        recoded = {k: (float(apply_coding(np.array([[v]]), "linear")[0, 0])
                       if v is not None else None) for k, v in s.items()}
        assert r.quality_scalar(s) == r.quality_scalar(recoded)


# --- decision stability ------------------------------------------------------

def test_decision_stability_holds_the_model_family_fixed():
    """The defect being fixed. Every draw must be the SAME model as the
    recommendation — only the inputs and the estimated nuisance parameters
    move. Recorded at the call boundary rather than asserted in prose."""
    import exposure_select.robust as rb
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=80)
    seen = []
    real = rb.select_batch

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)

    rb.select_batch = spy
    try:
        decision_stability(X, q, r, k=15, n_draws=30)
    finally:
        rb.select_batch = real

    # One call establishes the reference cohort; the rest are the draws.
    draws = [kw for kw in seen if "sigma_scale" in kw]
    assert len(draws) == 30 and len(seen) == 31
    for kw in draws:
        # Anything that would change the model family must be absent, i.e. left
        # at select_batch's default, which IS the reference specification.
        for forbidden in ("coding", "include_intensity", "soft_normalise",
                          "zero_scheme", "zero_frac", "A_sqrt", "soft_norm_c"):
            assert forbidden not in kw, f"{forbidden} varied inside decision stability"
        assert "sigma" not in kw, "bandwidth must be relative (sigma_scale), not absolute"
        assert kw["sigma_scale"] > 0
    # The bandwidth actually moves, and only modestly.
    scales = [kw["sigma_scale"] for kw in draws]
    assert len(set(scales)) > 1 and 0.5 < min(scales) and max(scales) < 2.0
    assert FIXED_SPECIFICATION["coding"] == "linear"
    assert FIXED_SPECIFICATION["soft_normalise"] is True


def test_inclusion_frequency_is_a_frequency_and_the_bands_partition_the_pool():
    p, _ = _scored_pipeline()
    res = p.stage_c(k=12, n_draws=30)
    ds = res["decision_stability"]
    v = list(ds["inclusion_frequency"].values())
    assert v and all(0.0 <= x <= 1.0 for x in v)

    raw = decision_stability(*p.vectors(qualified_set(p.review_pool(), p.rubric)["qualified"]),
                             p.rubric, k=12, n_draws=30)
    bands = [raw["stable_admits"], raw["contested"], raw["rarely_selected"],
             raw["never_selected"]]
    flat = [i for b in bands for i in b]
    assert sorted(flat) == list(range(len(raw["inclusion_frequency"])))
    assert len(flat) == len(set(flat))          # exactly once, no overlaps


def test_monte_carlo_se_shrinks_with_more_draws():
    """A frequency without its resolution can be read as a precision it does
    not have, especially against a 0.85 threshold."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=80)
    few = decision_stability(X, q, r, k=15, n_draws=25)
    many = decision_stability(X, q, r, k=15, n_draws=200)
    assert max(few["monte_carlo_se"].values()) > max(many["monte_carlo_se"].values())
    for res in (few, many):
        for i, f in res["inclusion_frequency"].items():
            expected = (f * (1 - f) / res["n_draws"]) ** 0.5
            assert abs(res["monte_carlo_se"][i] - expected) < 1e-3


def test_decision_stability_declares_its_noise_model_as_asserted():
    """The result is conditional on a guess, and must say so wherever it is
    shown. This is the guard against it being read as calibrated."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=60)
    res = decision_stability(X, q, r, k=12, n_draws=20)
    nm = res["noise_model"]
    assert nm["direction_score_sd_provenance"] == "asserted"
    assert "not empirically calibrated" in nm["caveat"]
    assert nm["direction_score_sd"] == 0.5
    assert nm["bandwidth_is_relative_to"].startswith("each draw's own")
    assert nm["shrinkage_alpha"]["method"].startswith("bootstrap")
    assert "probability of admission" in res["framing"]


def test_no_decision_stability_statistic_escapes_without_provenance_and_calibration_status():
    """STRENGTHENED invariant (approved to replace the narrower
    'always-asserted' version this test used to pin): no decision-stability
    statistic may be exposed without its noise-model PROVENANCE and
    CALIBRATION STATUS being reachable from the same API object / consumption
    surface. `mean_inclusion_frequency` is the case that matters most: it
    travels into the comparison table, entirely outside `decision_stability`,
    so a caller reading only the comparison must still be able to tell an
    asserted number from a measured one without going back for the other
    object.

    Checked under BOTH an asserted run (no calibration data supplied — still
    the default) and a calibrated run (sufficient, attested, independent
    dual-review data), so neither branch of the invariant can rot unnoticed.
    In both cases, inclusion_frequency must never read as a probability of
    admission.
    """
    def paths(o, at=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from paths(v, f"{at}.{k}")
        elif isinstance(o, list):
            for v in o[:1]:
                yield from paths(v, f"{at}[]")
        else:
            yield at

    def exposing_roots(res):
        found = {".".join(pp.split(".")[:2]) for pp in paths(res)
                if "inclusion" in pp or "_freq" in pp}
        assert found, "no inclusion frequency found at all — has the payload moved?"
        return {root.split(".")[1] for root in found}

    def assert_never_a_probability_of_admission(blob):
        for m in re.finditer(r"probability of admission", blob, re.I):
            window = blob[max(0, m.start() - 70):m.start()]
            assert re.search(r"\b(not|never|is not)\b[^.]*$", window, re.I), \
                blob[max(0, m.start() - 90):m.end() + 40]

    p, r = _scored_pipeline()

    # -- branch 1: asserted — no calibration data supplied, still the default
    res_a = p.stage_c(k=12, n_draws=20)
    for key in exposing_roots(res_a):
        sub = res_a[key]
        blob = json.dumps(sub, default=str)
        low = blob.lower()
        assert '"provenance":"asserted"' in blob.replace(" ", ""), \
            f"{key}: no reachable provenance: asserted"
        assert ("not an empirically calibrated" in low or
                "not empirically calibrated" in low), \
            f"{key}: asserted result does not disclaim empirical calibration"
        assert_never_a_probability_of_admission(blob)
    note_a = res_a["comparison"]["metric_notes"]["mean_inclusion_frequency"]
    assert "ASSERTED" in note_a and "not an empirically calibrated" in note_a.lower()

    # -- branch 2: calibrated — sufficient, attested, independent dual-review
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        sheet_paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.6, seed=77)
        p.calibrate(sheet_paths, attested_independent=True, sampling="random")
    assert r.calibration["provenance"] == "reviewer_disagreement"
    cal = r.calibration
    res_b = p.stage_c(k=12, n_draws=20)
    for key in exposing_roots(res_b):
        sub = res_b[key]
        blob = json.dumps(sub, default=str)
        low = blob.lower()
        assert '"reviewer_disagreement"' in blob, \
            f"{key}: no reachable provenance: reviewer_disagreement"
        assert str(cal["n_double_scored"]) in blob, f"{key}: n_double_scored not reachable"
        assert str(cal["n_raters"]) in blob, f"{key}: n_raters not reachable"
        assert cal["estimation_method"] in blob, f"{key}: estimation_method not reachable"
        assert "sigma_hat" in blob, f"{key}: sigma_hat / calibration metadata not reachable"
        assert "measured" in low and "reviewer disagreement" in low, \
            f"{key}: user-facing text does not identify this as measured"
        assert_never_a_probability_of_admission(blob)
    note_b = res_b["comparison"]["metric_notes"]["mean_inclusion_frequency"]
    assert "MEASURED" in note_b and "reviewer disagreement" in note_b.lower()
    assert "ASSERTED" not in note_b


def test_no_user_facing_text_calls_inclusion_frequency_a_calibrated_probability():
    """The failure mode this whole redesign exists to prevent, checked against
    every surface a reviewer actually reads.

    Prose assembled at runtime is checked as ASSEMBLED, not as source: the
    disclaimers are built from concatenated string literals, and scanning the
    .py files would read a line break in the middle of "not an empirically
    calibrated probability" as two unrelated fragments.
    """
    bad = re.compile(
        r"calibrated probab|empirical(ly)? calibrat|probability of admission|"
        r"admission probability|chance of (getting )?in|likelihood of (being )?select",
        re.I)

    def check(label, text):
        for m in bad.finditer(text):
            window = text[max(0, m.start() - 70):m.start()]
            # The phrases are permitted only inside an explicit negation.
            assert re.search(r"\b(not|never|is not)\b[^.]*$", window, re.I), \
                f"{label}: {text[max(0, m.start() - 90):m.end() + 40]!r}"

    # 1. Every string the API actually emits, assembled.
    p, _ = _scored_pipeline()
    res = p.stage_c(k=12, n_draws=20)

    def strings(o, at=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from strings(v, f"{at}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from strings(v, f"{at}[{i}]")
        elif isinstance(o, str):
            yield at, o

    n_checked = 0
    for at, s in strings(res):
        check(f"payload{at}", s)
        n_checked += 1
    assert n_checked > 50, "payload prose was not actually walked"

    # 2. Static surfaces, as written.
    for f in (ROOT / "web" / "index.html", ROOT / "README.md",
              ROOT / "QUICKSTART.md", ROOT / "rubric.yaml"):
        check(f.name, f.read_text(encoding="utf-8"))

    # The UI restates the caveat on the Advanced tab, which is a different
    # screen from the Cohort tab where the noise-model box lives.
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "freqcaveat" in page
    assert "direction_score_sd_provenance" in page.split("#freqcaveat")[-1] or \
           "direction_score_sd_provenance" in page
    assert page.count("direction_score_sd_provenance") >= 2, \
        "the provenance is shown on only one screen"


def test_no_user_facing_text_calls_a_calibrated_frequency_a_probability_either():
    """Companion to the test above, exercised under a CALIBRATED run — a
    measured noise model still does not make inclusion frequency a
    probability of admission, and the same banned-phrase scan must hold when
    the payload is describing sigma_hat from real reviewer disagreement, not
    only when it is describing the asserted constant."""
    bad = re.compile(
        r"calibrated probab|empirical(ly)? calibrat|probability of admission|"
        r"admission probability|chance of (getting )?in|likelihood of (being )?select",
        re.I)

    def check(label, text):
        for m in bad.finditer(text):
            window = text[max(0, m.start() - 70):m.start()]
            assert re.search(r"\b(not|never|is not)\b[^.]*$", window, re.I), \
                f"{label}: {text[max(0, m.start() - 90):m.end() + 40]!r}"

    p, r = _scored_pipeline()
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        sheet_paths, _, _ = _dual_review_sheets(d, r, n=40, sigma=0.6, seed=78)
        p.calibrate(sheet_paths, attested_independent=True, sampling="random")
    assert r.calibration["provenance"] == "reviewer_disagreement"
    res = p.stage_c(k=12, n_draws=20)

    def strings(o, at=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from strings(v, f"{at}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from strings(v, f"{at}[{i}]")
        elif isinstance(o, str):
            yield at, o

    n_checked = 0
    for at, s in strings(res):
        check(f"calibrated_payload{at}", s)
        n_checked += 1
    assert n_checked > 50, "calibrated payload prose was not actually walked"
    # And it does still say what it is — measured, not asserted.
    assert "MEASURED" in res["decision_stability"]["noise_model"]["caveat"]


def test_the_stable_admit_threshold_is_not_quietly_lowered():
    """The diffuse result must not be 'fixed' by moving the goalposts. If this
    ever needs to change it needs an argument, and this test is where the
    argument has to be made."""
    r = load_rubric(ROOT / "rubric.yaml")
    assert r.decision_stability["stable_admit"] == 0.85
    X, q = _stress_pool(n=60)
    res = decision_stability(X, q, r, k=12, n_draws=20)
    assert res["stability_threshold_observed"]["threshold"] == 0.85
    assert res["stability_threshold_observed"]["n_clearing"] == len(res["stable_admits"])


def test_stability_concentrates_as_the_asserted_noise_falls():
    """Pins the decomposition the redesign was argued from: the diffuse result
    is driven by the ASSERTED noise magnitude, not by the model family mixing
    that has now been removed. At zero score noise the cohort is nearly settled;
    at the asserted 0.5 rubric points per item it is not. Whoever revisits the
    calibration ticket should be able to read this off the test suite."""
    import copy
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()
    counts = []
    for sd in (0.0, 0.1, 0.5):
        rr = copy.deepcopy(r)
        rr.decision_stability["direction_score_sd"] = sd
        rr.decision_stability["quality_log_sd"] = 0.0 if sd == 0.0 else 0.0625
        res = decision_stability(X, q, rr, k=25, n_draws=150)
        counts.append(len(res["stable_admits"]))
    assert counts[0] >= 15, f"noiseless draws should nearly settle the cohort, got {counts[0]}"
    assert counts == sorted(counts, reverse=True), counts
    assert counts[-1] < counts[0]


def test_tie_diagnostic_separates_a_tied_pool_from_a_separated_one():
    """Whether a diffuse frequency is the model's fault or the pool's."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, _ = _stress_pool()
    tied = decision_stability(X, np.full(200, 3.0), r, k=25,
                              n_draws=20)["tie_diagnostic"]
    spread = decision_stability(X, np.linspace(0.5, 4.0, 200), r, k=25,
                                n_draws=20)["tie_diagnostic"]
    assert tied["applicable"] and spread["applicable"]
    assert tied["n_within_one_noise_sd_of_seat_k"] == 200
    assert spread["n_within_one_noise_sd_of_seat_k"] < 30
    assert tied["quality_gap_at_seat_k"] == 0.0

    small = decision_stability(X[:10], np.full(10, 3.0), r, k=25, n_draws=5)
    assert small["tie_diagnostic"]["applicable"] is False


def test_locks_and_exclusions_are_honoured_under_noise():
    p, _ = _scored_pipeline()
    base = p.stage_c(k=12, n_draws=20)
    lock, excl = base["selected"][:3], [base["selected"][4]]
    res = p.stage_c(k=12, n_draws=20, locked=lock, excluded=excl)
    ds = res["decision_stability"]
    assert all(x in res["selected"] for x in lock)
    assert all(x not in res["selected"] for x in excl)
    assert all(ds["inclusion_frequency"][x] == 1.0 for x in lock)
    assert all(ds["inclusion_frequency"][x] == 0.0 for x in excl)
    # A constraint is not a finding: it must be labelled as one in the UI rows.
    assert set(ds["groups"]["fixed_by_reviewer"]["locked"]) == set(lock)
    fixed = {r["id"]: r["fixed"] for r in ds["groups"]["stable_admits"]}
    assert all(fixed.get(x) == "locked" for x in lock)


# --- specification sensitivity ----------------------------------------------

def test_reference_specification_reproduces_the_recommendation_exactly():
    """If this fails, the specification registry has drifted from what
    stage_c actually recommends and every entry/exit below is measured against
    the wrong baseline."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()
    sel, _, _ = select_batch(X, q, k=25)
    res = specification_sensitivity(X, q, r, k=25)
    assert res["cohorts"]["reference"] == sorted(sel)
    assert res["entries"]["reference"] == [] and res["exits"]["reference"] == []
    assert res["overlap_with_reference"]["reference"] == 1.0
    assert REFERENCE_SPECIFICATION["coding"] == "linear"


def test_specification_sensitivity_exposes_no_probability_semantics():
    """The hard rule. A count out of a named denominator, never a rate."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=90)
    res = specification_sensitivity(X, q, r, k=15)
    m = res["n_specifications"]
    assert res["is_probability"] is False
    assert m == len(SPECIFICATIONS) == 12
    for i, c in res["selected_in"].items():
        # An int, never a float — a float invites a renderer to scale it.
        assert isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= m

    def keys(o):
        if isinstance(o, dict):
            return set(o) | {k for v in o.values() for k in keys(v)}
        if isinstance(o, list):
            return {k for v in o for k in keys(v)}
        return set()

    named = {str(k).lower() for k in keys(res)} - {"is_probability"}
    # Word-boundary matched, so `rationale` is not mistaken for a rate.
    banned = re.compile(r"(^|_)(probability|frequency|percent|rate|pct|p_in)($|_)")
    assert not [k for k in named if banned.search(k)], \
        f"probability semantics leaked into: {sorted(k for k in named if banned.search(k))}"
    # The one place the word may appear is the disclaimer that it is not one.
    assert res["is_probability"] is False
    assert "not a probability" in res["framing"]
    # The denominator is always available next to the count.
    assert len(res["specifications"]) == m
    assert {s["name"] for s in res["specifications"]} == set(res["cohorts"])


def test_each_specification_computes_its_own_bandwidth():
    """THE bandwidth regression. The old code computed one sigma under the
    reference embedding and imposed it on every variant. Soft normalisation
    bounds the coordinates below 1 and the raw whitened geometry does not, so
    the imposed sigma drove the kernel to the identity and the DPP silently
    became a quality ranking. Pinned at the kernel, so it survives the deletion
    of the path that had the bug."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()

    # What the old design did, reproduced directly: reference sigma on a
    # non-reference geometry.
    sigma_ref = median_bandwidth(embed(X)["coords"])
    sigma_own = median_bandwidth(embed(X, soft_normalise=False)["coords"])
    assert sigma_own > 3 * sigma_ref            # the scales are not comparable

    top_q = set(np.argsort(-q)[:25].tolist())
    bad_sel, _, bad_meta = select_batch(X, q, k=25, soft_normalise=False, sigma=sigma_ref)
    assert bad_meta["mean_offdiag_kernel"] < 0.01    # kernel collapsed to identity
    assert len(set(bad_sel) & top_q) >= 23           # ...and so did the objective

    # What the new design does: every specification on its own scale.
    res = specification_sensitivity(X, q, r, k=25)
    assert not res["degenerate"], res["degenerate"]
    for name, d in res["diagnostics"].items():
        assert d["mean_offdiag_kernel"] > 0.01, name
    own = res["diagnostics"]["soft_norm:off"]["sigma"]
    assert own == round(sigma_own, 4)               # its own scale, not the reference's
    assert own > 3 * res["diagnostics"]["reference"]["sigma"]
    assert len(set(res["cohorts"]["soft_norm:off"]) & top_q) < 23


def test_entries_and_exits_are_exact_against_the_reference():
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=120)
    res = specification_sensitivity(X, q, r, k=20)
    ref = set(res["reference_cohort"])
    for name, cohort in res["cohorts"].items():
        assert len(cohort) == 20
        assert set(res["entries"][name]) == set(cohort) - ref
        assert set(res["exits"][name]) == ref - set(cohort)
        assert len(res["entries"][name]) == len(res["exits"][name])


def test_specification_core_and_counts_agree_with_the_cohorts():
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=120)
    res = specification_sensitivity(X, q, r, k=20)
    m = res["n_specifications"]
    for i, c in res["selected_in"].items():
        assert c == sum(1 for s in res["cohorts"].values() if i in s)
        assert len(res["selected_under"].get(i, [])) == c
    assert all(res["selected_in"][i] == m for i in res["specification_core"])
    assert all(0 < res["selected_in"][i] < m for i in res["specification_contested"])
    assert all(res["selected_in"][i] == 0 for i in res["never_selected"])


def test_specification_sensitivity_recodes_quality_with_the_directions():
    """A coding change that recodes X but leaves q on the reference coding is
    half a specification. The geometric mean assumes the same cardinality the
    log-ratios do, so leaving it fixed understates the coding axis."""
    r = load_rubric(ROOT / "rubric.yaml")
    p, _ = _scored_pipeline()
    pool = qualified_set(p.review_pool(), r)["qualified"]
    X, q = p.vectors(pool)
    items = [dict(a.quality) for a in pool]
    k = min(12, len(pool))

    with_q = specification_sensitivity(X, q, r, k=k, quality_items=items)
    without = specification_sensitivity(X, q, r, k=k)
    assert with_q["quality_recoded"] is True
    assert without["quality_recoded"] is False
    assert "UNDERSTATES" in without["quality_recoding_note"]
    # Reference is unaffected either way — linear is the identity on q.
    assert with_q["cohorts"]["reference"] == without["cohorts"]["reference"]
    # ...and a non-reference coding genuinely differs once q moves with it.
    assert any(with_q["cohorts"][n] != without["cohorts"][n]
               for n in ("coding:convex", "coding:concave", "coding:threshold"))


def test_coding_axis_agrees_with_measurement_coding_sensitivity():
    """Two modules must not answer the same question differently."""
    r = load_rubric(ROOT / "rubric.yaml")
    p, _ = _scored_pipeline()
    pool = qualified_set(p.review_pool(), r)["qualified"]
    X, q = p.vectors(pool)
    items = [dict(a.quality) for a in pool]
    k = min(12, len(pool))

    spec = specification_sensitivity(X, q, r, k=k, quality_items=items)
    ref = coding_sensitivity(X, items, r, k=k)
    for coding in ("convex", "concave", "wide_zero", "threshold"):
        assert spec["cohorts"][f"coding:{coding}"] == sorted(ref["selected_by_coding"][coding])
    assert spec["cohorts"]["reference"] == sorted(ref["selected_by_coding"]["linear"])


def test_axis_influence_is_ranked_by_how_far_it_moves_the_cohort():
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()
    res = specification_sensitivity(X, q, r, k=25)
    axes = res["axis_influence"]
    assert [a["min_overlap_with_reference"] for a in axes] == \
           sorted(a["min_overlap_with_reference"] for a in axes)
    assert "reference" not in {a["axis"] for a in axes}
    assert {a["axis"] for a in axes} == {"coding", "intensity", "soft_norm",
                                         "kernel", "shrinkage", "combined"}


def test_specifications_honour_locks_and_exclusions():
    """A reviewer's decision is not a modelling choice."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool(n=100)
    lock, excl = [7, 8, 9], [11, 12]
    res = specification_sensitivity(X, q, r, k=20, preselected=lock, excluded=excl)
    for name, cohort in res["cohorts"].items():
        assert set(lock) <= set(cohort), name
        assert not (set(excl) & set(cohort)), name


# --- wiring ------------------------------------------------------------------

def test_counterfactual_candidates_are_the_most_contested_not_the_lowest_index():
    """The old rule concatenated two index-sorted lists and truncated at 20, so
    the reviewer argued about the twenty lowest-indexed contested candidates."""
    p, _ = _scored_pipeline()
    res = p.stage_c(k=12, n_draws=40)
    f = res["decision_stability"]["inclusion_frequency"]
    got = [c["candidate_id"] for c in res["counterfactuals"]]
    assert got, "no boundary candidates produced"
    assert not (set(got) & set(res["selected"]))
    expected = sorted((i for i in res["ids"]
                       if i not in set(res["selected"]) and f[i] > 0),
                      key=lambda i: (-f[i], res["ids"].index(i)))[:20]
    assert sorted(got) == sorted(expected)
    # And the mechanism itself is preserved.
    for c in res["counterfactuals"][:5]:
        assert c["would_displace_id"] in res["selected"]
        assert c["explanation"] and "delta_logdet" in c


def test_stage_c_payload_carries_both_analyses_and_no_misleading_aliases():
    p, _ = _scored_pipeline()
    res = p.stage_c(k=12, n_draws=20)
    assert res["decision_stability"]["analysis"] == "decision_stability"
    assert res["specification_sensitivity"]["analysis"] == "specification_sensitivity"
    # The retired names carried bad semantics and are not kept as aliases.
    for gone in ("inclusion_probability", "robust_admits", "composition_sensitive",
                 "consensus_cohort", "stability", "bandwidth_only_candidates",
                 "near_misses", "framing", "groups", "n_runs"):
        assert gone not in res, f"{gone} survived the migration at the top level"
    json.dumps(res, default=str)          # the server serialises this verbatim


def test_comparison_reports_selection_ratio_with_its_verdict():
    """Blaming the optimiser for a property of how selective the round is
    would be a wrong conclusion drawn from a correct number."""
    r = load_rubric(ROOT / "rubric.yaml")
    X, q = _stress_pool()
    ds = decision_stability(X, q, r, k=25, n_draws=20)
    cohorts = build_standard_cohorts(
        X, q, r, 25, stability_consensus=ds["stability_consensus_cohort"])
    cmp = compare_cohorts(X, q, r, cohorts,
                          inclusion_frequency=ds["inclusion_frequency"])
    assert cmp["selection_ratio"] < 0.2
    assert (cmp["cohorts"]["composition"]["directions_covered_at_3"]
            >= cmp["cohorts"]["quality_only"]["directions_covered_at_3"])
    assert "selection ratio" in cmp["verdict"]
    assert "stability_consensus" in cmp["cohorts"]
    assert "robust_consensus" not in cmp["cohorts"]
    assert "mean_inclusion_frequency" in cmp["cohorts"]["composition"]
    assert "mean_inclusion_probability" not in cmp["cohorts"]["composition"]


def test_legacy_robustness_config_migrates_end_to_end_and_warns():
    """The whole migration path, driven by a genuine old-format rubric.

    One release of grace, so an operator who edited `robust_admit` does not lose
    it in silence. But the numbers the old block produced are not comparable
    with the new ones, and the keys that no longer mean anything are named in
    the warning rather than dropped quietly.
    """
    import tempfile
    import warnings as _w

    data = yaml.safe_load((ROOT / "rubric.yaml").read_text(encoding="utf-8"))
    data.pop("decision_stability")
    data.pop("specification_sensitivity")
    data["robustness"] = {                    # verbatim pre-split shape
        "n_runs": 50,
        "score_jitter": 0.3,
        "bandwidth_multipliers": [0.6, 0.8, 1.0, 1.25, 1.5],
        "codings": ["linear", "convex", "concave", "wide_zero"],
        "robust_admit": 0.9,
        "near_miss_floor": 0.05,
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "legacy.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            r = load_rubric(path)

        # 1. It warns, as a DeprecationWarning, naming both what carried over
        #    and what the specification registry now owns instead.
        dep = [c for c in caught if issubclass(c.category, DeprecationWarning)]
        assert len(dep) == 1
        msg = str(dep[0].message)
        assert "robustness" in msg and "decision_stability" in msg
        for dropped in ("bandwidth_multipliers", "codings"):
            assert dropped in msg, f"{dropped} was dropped without saying so"
        assert "removed in the next release" in msg

        # 2. Every key that still means something carried over, renamed.
        assert r.decision_stability == {"n_draws": 50, "direction_score_sd": 0.3,
                                        "stable_admit": 0.9, "contested_floor": 0.05}
        assert r.specification_sensitivity == {}      # registry supplies defaults
        assert r.robustness["n_runs"] == 50           # legacy block still readable

        # 3. A new-format block wins outright, and does not warn.
        data["decision_stability"] = {"n_draws": 33, "stable_admit": 0.7}
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with _w.catch_warnings(record=True) as caught2:
            _w.simplefilter("always")
            r2 = load_rubric(path)
        assert not [c for c in caught2 if issubclass(c.category, DeprecationWarning)]
        assert r2.decision_stability["n_draws"] == 33

    # 4. The migrated values actually drive the analysis — the point of the
    #    exercise. An operator's edited threshold has to reach the output, not
    #    just the dataclass.
    X, q = _stress_pool(n=80)
    res = decision_stability(X, q, r, k=15)
    assert res["n_draws"] == 50                                   # <- n_runs
    assert res["noise_model"]["direction_score_sd"] == 0.3        # <- score_jitter
    assert res["stability_threshold_observed"]["threshold"] == 0.9  # <- robust_admit
    f = res["inclusion_frequency"]
    assert all(f[i] >= 0.9 for i in res["stable_admits"])
    assert all(0.05 <= f[i] < 0.9 for i in res["contested"])      # <- near_miss_floor
    assert all(0 < f[i] < 0.05 for i in res["rarely_selected"])
    assert res["stability_threshold_observed"]["n_clearing"] == len(res["stable_admits"])

    # 5. A migrated rubric is still an asserted noise model, and still says so.
    assert res["noise_model"]["direction_score_sd_provenance"] == "asserted"
    assert "not empirically calibrated" in res["noise_model"]["caveat"]

    # 6. Specification sensitivity works off a migrated rubric too, using the
    #    registry defaults the old block never had.
    spec = specification_sensitivity(X, q, r, k=15)
    assert spec["n_specifications"] == 12
    assert spec["diagnostics"]["kernel:wide"]["sigma"] > \
           spec["diagnostics"]["reference"]["sigma"] > \
           spec["diagnostics"]["kernel:narrow"]["sigma"]


# --- audit, versioning, interactions ----------------------------------------

def test_audit_never_overwrites_and_separates_confirm_from_override():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        s = Store(d)
        s.record_score_change("A1", "agency", None, 3, 3, "onur")      # confirm
        s.record_score_change("A1", "agency", 3, 3, 2, "cem", "unclear")  # override
        s.record_score_change("A1", "reciprocity", None, None, 4, "cem")  # no proposal
        h = s.history("A1")
        assert len(h) == 3 and [e["action"] for e in h] == ["confirm", "override", "score"]
        assert s.override_rate()["override_rate"] == 0.5
        assert all(e["versions"]["rubric_version"] for e in h)


def test_interactions_are_recorded_but_never_used_in_selection():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        log = InteractionLog(d)
        log.record(Interaction("A", "B", assigned_by="randomised",
                               outcomes={"meeting_occurred": True}))
        assert InteractionLog.USED_IN_SELECTION is False
        assert not log.readiness()["ready_to_learn_a_metric"]
        assert log.readiness()["blocker"]
        try:
            log.record(Interaction("A", "C", outcomes={"vibes": 5}))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an unknown outcome field")
    # Every module on the Stage-C selection path, including any new analysis
    # module. Adding one here is part of adding one at all — the invariant is
    # enumerated by name and silently stops covering what it does not list.
    import exposure_select.robust as rb
    import exposure_select.select as sel
    import exposure_select.sensitivity as sn
    for mod in (sel, rb, sn):
        assert "interactions" not in open(mod.__file__).read(), mod.__name__


def test_queues_partition_work_without_browsing_the_pool():
    p, _ = _scored_pipeline()
    rows = p.table()
    qs = queues(rows)
    assert qs["qualified"] and set(qs["qualified"]) <= {r["id"] for r in rows}
    assert not (set(qs["ambiguous_triage"]) & set(qs["low_priority_hold"]))


# --- reviewer workspace: flag / applicant_status state transitions ----------

def test_flag_toggle_is_audited_as_distinct_from_confirm_and_override():
    """Marking uncertainty is a fourth kind of human action, not a disguised
    score change — it must never contaminate the confirm/override accounting
    invariant 10 relies on."""
    p, r = _pipeline()
    p.stage_b_propose()
    a = p.review_pool()[0]
    assert a.flagged is False
    out = p.set_flag(a, True, "onur", "not sure about this one")
    assert out == {"id": a.id, "flagged": True}
    assert a.flagged is True
    # stage_b_propose already wrote "propose" events for this applicant — the
    # flag must land alongside them, not disturb them.
    flag_events = [e for e in p.store.history(a.id) if e["action"] in ("flag", "unflag")]
    assert [e["action"] for e in flag_events] == ["flag"]
    assert flag_events[0]["reason"] == "not sure about this one"
    assert all(e["action"] == "propose" for e in p.store.history(a.id)
               if e["action"] not in ("flag", "unflag"))

    p.set_flag(a, False, "onur")
    assert a.flagged is False
    flag_events = [e for e in p.store.history(a.id) if e["action"] in ("flag", "unflag")]
    assert [e["action"] for e in flag_events] == ["flag", "unflag"]

    row = next(x for x in p.table() if x["id"] == a.id)
    assert row["flagged"] is False
    assert a.id not in queues(p.table())["needs_deeper_review"]
    p.set_flag(a, True, "onur")
    assert a.id in queues(p.table())["needs_deeper_review"]


def test_applicant_status_matches_the_pool_qualified_set():
    """The workspace shows a live qualification panel computed per applicant.
    It must agree exactly with the real qualified set used at Stage C —
    otherwise the workspace could tell a reviewer one thing while composition
    sees another."""
    p, r = _scored_pipeline()
    pool = p.review_pool()
    qual_ids = {a.id for a in qualified_set(pool, r)["qualified"]}
    for a in pool:
        status = p.applicant_status(a)
        assert status["qualified"] == (a.id in qual_ids)
        if not status["qualified"]:
            assert status["reasons"]


def test_applicant_status_is_composition_free():
    """Same rule as qualified_set itself: evaluating one applicant alone must
    give the identical verdict as evaluating them inside the full pool."""
    p, r = _scored_pipeline()
    pool = p.review_pool()
    for a in pool[:5]:
        alone = qualified_set([a], r)
        assert p.applicant_status(a)["qualified"] == (not alone["blocked"])


def test_unscored_applicant_is_not_qualified_and_names_the_reason():
    p, r = _pipeline()
    p.stage_b_propose()
    a = p.review_pool()[0]
    status = p.applicant_status(a)
    assert status["qualified"] is False
    assert any("unscored" in reason for reason in status["reasons"])


def test_scaling_projection_shape():
    cfg = load_rubric(ROOT / "rubric.yaml").triage
    rows = scaling_projection(cfg, sizes=(150, 1500, 15000))
    assert [r["human_attention_M"] for r in rows] == sorted(
        r["human_attention_M"] for r in rows)
    assert rows[-1]["human_fraction"] < rows[0]["human_fraction"]
    assert all(r.get("dM_dN", 0) < 0.15 for r in rows[1:])


# --- end to end -------------------------------------------------------------

def test_package_imports_from_a_flattened_archive():
    """The archive that reached the reviewer had modules at the root with no
    src/exposure_select/, so `python test_all.py` died on import. Ship-blocking
    even though nothing was wrong with the code."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        flat = Path(d)
        # Source the module list from _bootstrap rather than duplicating it —
        # this test failed once because the copy went stale when three modules
        # were added, which is the same class of bug it exists to catch.
        from _bootstrap import MODULES
        pkg = ROOT / "src" / "exposure_select"
        srcs = (list(pkg.glob("*.py")) if pkg.is_dir()
                else [ROOT / f"{m}.py" for m in MODULES])
        for f in srcs:
            if f.is_file() and f.name not in ("__init__.py", "__main__.py"):
                shutil.copy2(f, flat / f.name)
        shutil.copy2(ROOT / "_bootstrap.py", flat / "_bootstrap.py")
        shutil.copy2(ROOT / "rubric.yaml", flat / "rubric.yaml")
        shutil.copy2(SAMPLE, flat / SAMPLE.name)
        r = subprocess.run(
            [sys.executable, "-c",
             "import sys;sys.path.insert(0,'.');from _bootstrap import ensure_importable;"
             "print(ensure_importable('.'));import exposure_select.select as s;"
             "print('OK', hasattr(s,'select_batch'))"],
            capture_output=True, text=True, cwd=flat)
    assert r.returncode == 0 and "OK True" in r.stdout, r.stderr


def test_web_server_imports_and_routes_are_wired():
    """The interface is what a non-engineer actually touches, so a broken import
    there is a total failure however good the library underneath is."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_serve", ROOT / "serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for route in ("/api/config", "/api/load", "/api/applicant", "/api/score",
                  "/api/queue", "/api/compose", "/api/dashboard", "/api/audit",
                  "/api/reliability", "/api/interaction", "/api/flag",
                  "/api/document_mapping", "/api/calibrate"):
        assert route in mod.ROUTES and callable(mod.ROUTES[route])
    assert (ROOT / "web" / "index.html").is_file()
    assert "document_types" in mod.api_config({})

    # The two analyses must stay distinguishable in the interface, not only in
    # the payload. A count out of the named specifications must never be
    # rendered as a percentage or a progress bar, which is exactly what the
    # retired single number was rendered as.
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "n_draws" in page and "n_runs" not in page
    assert "decision_stability" in page and "specification_sensitivity" in page
    assert "inclusion_probability" not in page
    assert "selected_in" in page and "r.selected_in*100" not in page
    assert 'r.selected_in}</b> of ${r.of}' in page
    for retired in ("robust_admits", "composition_sensitive", "near_misses",
                    "bandwidth_only", "mean_inclusion_probability"):
        assert retired not in page, f"{retired} still rendered by the UI"

    # The mapping-preview endpoint end to end: CSV text in, suggestions out,
    # nothing ingested (no Pipeline involved at all).
    mp = mod.ROUTES["/api/document_mapping"](
        {"csv": SAMPLE.read_text(encoding="utf-8-sig"),
         "filenames": ["A0001-linkedin.pdf", "nobody-recognisable.pdf"]})
    assert len(mp["applicants"]) == 160
    assert len(mp["suggestions"]) == 2
    by_file = {s["filename"]: s for s in mp["suggestions"]}
    assert by_file["A0001-linkedin.pdf"]["suggested_applicant_id"] == "A0001"
    assert by_file["nobody-recognisable.pdf"]["suggested_applicant_id"] is None


def test_calibration_ui_is_wired_and_the_attestation_is_default_off():
    """The attestation checkbox is the one control this whole design depends
    on being trustworthy: blindness of the second rating cannot be inferred
    from the data, so the UI must never default it on, and the endpoint must
    never assume it. Static markup + the request path, not a browser."""
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="calattest"' in page
    assert 'id="calsheets"' in page and 'multiple' in page.split('id="calsheets"')[1][:80]
    assert 'id="calrun"' in page
    assert '/api/calibrate' in page
    # The checkbox markup must not carry a `checked` attribute — this is a
    # crude but direct static guard against the default silently flipping.
    checkbox_tag = page[page.index('id="calattest"') - 40:page.index('id="calattest"') + 20]
    assert "checked" not in checkbox_tag

    # calibrated vs fallback states are both rendered, not just the happy path.
    assert "renderCalibration" in page
    assert "did not activate" in page or "asserted fallback" in page
    assert "measured from reviewer disagreement" in page.lower()

    import importlib.util
    spec = importlib.util.spec_from_file_location("_serve2", ROOT / "serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import inspect
    src = inspect.getsource(mod.api_calibrate)
    assert "attested_independent" in src
    assert 'payload.get("attested_independent")' in src   # defaults falsy, never assumed True


def test_cli_refuses_to_fabricate_directions():
    """With no model and no review sheet there are no directions. The pipeline
    must stop and say so rather than compose a batch out of nothing."""
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, str(ROOT / "run.py"), "run",
                            str(SAMPLE),
                            "--offline", "--no-llm", "-o", d],
                           capture_output=True, text=True, cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 2, f"expected exit 2, got {r.returncode}: {r.stderr[-400:]}"
    assert "does not produce them by design" in r.stderr


def _fake_tier1(apps, rubric, model="", api_key=None):
    """Tier 1 stand-in, so these tests need no API key: model-only scores that
    clear every numeric gate, plus a live artifact — the exact state the CLI
    used to mistake for human review."""
    for i, a in enumerate(apps):
        a.artifacts = [{"url": f"https://example.com/{a.id}", "ok": True,
                        "modality": "code"}]
        prim = rubric.direction_keys[i % len(rubric.direction_keys)]
        a.directions = {k: (4.0 if k == prim else 1.0) for k in rubric.direction_keys}
        a.quality = {k: 3.0 for k in rubric.quality_keys}
        a.score_source = "llm"
    return apps


def _run_cli_with_fake_tier1(argv):
    import contextlib
    import io
    import exposure_select.cli as cli
    real, cli.score_with_model = cli.score_with_model, _fake_tier1
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cli.main(argv)
    finally:
        cli.score_with_model = real
    return code, err.getvalue()


def test_cli_requires_human_confirmation_not_merely_live_links():
    """Regression. The CLI passed bool(a.verified_artifacts) as `human_confirmed`,
    so having a working link counted as being reviewed and a run with a model and
    no review sheet composed a batch from model-only scores. Invariant 5, and the
    one place the machine has to stop and wait for a person."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        code, err = _run_cli_with_fake_tier1(
            ["run", str(SAMPLE), "--offline", "-o", d, "-k", "5"])
        assert code == 2, f"model-only scores reached composition (exit {code})"
        assert "not yet human-confirmed" in err
        assert not (Path(d) / "selection.json").exists()
        assert not (Path(d) / "report.html").exists()
        assert (Path(d) / "review.csv").is_file(), "refused without leaving a sheet"


def test_cli_composes_once_a_reviewer_has_confirmed():
    """The other half of the same invariant: confirmation unblocks composition,
    so the gate cannot be satisfied by refusing everybody."""
    import csv as _csv
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        argv = ["run", str(SAMPLE), "--offline", "-o", d, "-k", "5"]
        assert _run_cli_with_fake_tier1(argv)[0] == 2
        sheet = Path(d) / "review.csv"
        rows = list(_csv.DictReader(sheet.read_text(encoding="utf-8-sig").splitlines()))
        for row in rows:
            row["agency"] = "4"                     # a reviewer moving a score
        with sheet.open("w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        code, err = _run_cli_with_fake_tier1(argv + ["--review", str(sheet)])
        assert code == 0, err[-400:]
        assert (Path(d) / "selection.json").is_file()


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    bad = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns)-bad}/{len(fns)} passed")
    raise SystemExit(1 if bad else 0)
