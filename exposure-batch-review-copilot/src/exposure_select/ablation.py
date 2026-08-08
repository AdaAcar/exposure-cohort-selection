"""Ablations, and a protocol for letting reviewers settle them.

Two kinds of question show up in this pipeline. Some are decidable from the
data — does a learned metric beat a permutation null, does the cohort survive a
change of coding. Others are not. Whether soft normalisation helps is one of
the second kind: it compresses radial magnitude, so genuinely extreme profiles
become less distinguishable from merely unusual ones. Exposure explicitly wants
outliers, so that compression may be removing exactly what they select for — or
it may be stopping one spectacular weirdo from crowding out five good picks.
No amount of internal metric answers that. Their reviewers do.

So: measure what changes (`soft_norm_ablation`), then put the two cohorts in
front of reviewers blind and count (`blind_comparison_sheet`,
`analyse_blind_preferences`).

The blind step matters more than it looks. Reviewers who know which cohort came
from the fancier method will prefer it, and a preference measured that way tells
you nothing. Labels are randomised per reviewer and the mapping is written to a
separate key file that the reviewer never sees.
"""

from __future__ import annotations

import csv
import json
from math import comb
from pathlib import Path

import numpy as np

from .measurement import jaccard
from .select import faultline_strength, select_batch


def soft_norm_ablation(X: np.ndarray, q: np.ndarray, k: int = 25, **kw) -> dict:
    """Select twice — raw whitened geometry vs soft-normalised — and compare.

    `extreme_retention` is the point of the exercise: of the most atypical
    applicants in the qualified pool, how many does each variant actually take?
    """
    X, q = np.asarray(X, float), np.asarray(q, float)
    out = {}
    for name, soft in (("soft_normalised", True), ("raw_whitened", False)):
        sel, trace, meta = select_batch(X, q, k=k, soft_normalise=soft, **kw)
        atyp = meta["atypicality"]
        top = set(np.argsort(-atyp)[:k].tolist())
        out[name] = {
            "selected": sel,
            "mean_q": round(float(q[sel].mean()), 3),
            "min_q": round(float(q[sel].min()), 3),
            "logdet": round(meta["logdet"], 3),
            "mean_atypicality": round(float(atyp[sel].mean()), 3),
            "max_atypicality": round(float(atyp[sel].max()), 3),
            "extreme_retention": round(len(set(sel) & top) / max(k, 1), 3),
            "faultline": faultline_strength(X, sel)["fg"],
            "direction_coverage": int(sum(
                1 for j in range(X.shape[1]) if X[sel, j].max() >= 3)),
        }
    a, b = out["soft_normalised"], out["raw_whitened"]
    out["overlap"] = round(jaccard(a["selected"], b["selected"]), 3)
    out["picks_differing"] = k - len(set(a["selected"]) & set(b["selected"]))
    out["note"] = (
        "Differences this small are unlikely to be worth a reviewer study."
        if out["overlap"] >= 0.9 else
        f"{out['picks_differing']} of {k} picks differ. Run the blind comparison — "
        f"this is a question about what Exposure wants, not about the maths.")
    return out


def blind_comparison_sheet(variants: dict[str, list[int]], applicants, rubric,
                           out_dir, reviewers: list[str], seed: int = 0) -> dict:
    """One anonymised sheet per reviewer, plus a key file they never see.

    Cohort labels are randomised independently per reviewer, so a reviewer who
    guesses the pattern from one sheet learns nothing about another's.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(variants)
    key, written = {}, []

    for reviewer in reviewers:
        labels = list("AB"[:len(names)])
        rng.shuffle(labels)
        mapping = dict(zip(names, labels))
        key[reviewer] = mapping

        path = out_dir / f"blind_{reviewer}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cohort", "applicant", "city", "top_directions", "evidence"])
            for name in names:
                for i in variants[name]:
                    a = applicants[i]
                    top = sorted(((kk, float(vv or 0)) for kk, vv in a.directions.items()),
                                 key=lambda kv: -kv[1])[:3]
                    w.writerow([mapping[name], a.name or a.id, a.city,
                                "; ".join(f"{kk} {vv:.0f}" for kk, vv in top if vv > 0),
                                " | ".join(x["url"] for x in a.verified_artifacts[:2])])
            w.writerow([])
            w.writerow(["ANSWER BELOW — which cohort would you rather run a batch with?"])
            w.writerow(["preferred_cohort", "", "", "", ""])
            w.writerow(["confidence_1_to_5", "", "", "", ""])
            w.writerow(["why_one_line", "", "", "", ""])
        written.append(str(path))

    key_path = out_dir / "blind_key.json"
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    return {"sheets": written, "key": str(key_path),
            "instructions": (
                "Send each reviewer only their own sheet. Do not open the key until "
                "every response is back. Reviewers should not discuss it with each "
                "other before answering.")}


def analyse_blind_preferences(responses: dict[str, str], key_path) -> dict:
    """responses: {reviewer: 'A' or 'B'}. Two-sided exact binomial against 50/50.

    With a handful of reviewers this will rarely be significant, and that is the
    honest result: a 4-2 split is not evidence. Reporting the p-value stops a
    coin flip from being read as a finding.
    """
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    votes: dict[str, int] = {}
    unmatched = []
    for reviewer, label in responses.items():
        mapping = key.get(reviewer)
        if not mapping:
            unmatched.append(reviewer)
            continue
        inverse = {v: k for k, v in mapping.items()}
        variant = inverse.get(str(label).strip().upper())
        if variant is None:
            unmatched.append(reviewer)
            continue
        votes[variant] = votes.get(variant, 0) + 1

    n = sum(votes.values())
    if n == 0:
        return {"votes": votes, "unmatched": unmatched, "verdict": "no usable responses"}
    top = max(votes, key=votes.get)
    x = votes[top]
    tail = sum(comb(n, i) for i in range(x, n + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)

    # A unanimous verdict from a small panel still cannot reach 0.05. Say so
    # before someone reads 3/3 as proof: the floor is 2^(1-n), so six reviewers
    # is the minimum panel that could ever detect anything at all.
    floor = min(1.0, 2 * (1 / 2 ** n))
    underpowered = floor > 0.05
    out = {
        "votes": votes, "n_reviewers": n, "unmatched": unmatched,
        "p_value_two_sided": round(p, 4),
        "smallest_achievable_p": round(floor, 4),
        "underpowered": underpowered,
    }
    if underpowered:
        out["verdict"] = (
            f"{top} preferred {x}/{n}. With {n} reviewers the smallest p this design "
            f"can produce is {floor:.3f}, so no result here can be significant — you "
            f"need at least 6 reviewers. Treat the split as a hint and the written "
            f"reasons as the real output.")
    else:
        out["verdict"] = (
            f"{top} preferred {x}/{n}, p={p:.3f} — not distinguishable from a coin "
            f"flip. Keep the simpler variant." if p > 0.05 else
            f"{top} preferred {x}/{n}, p={p:.3f}. Reviewers can tell the difference "
            f"and they want {top}.")
    return out
