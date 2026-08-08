"""Enrichment: resolve every claimed link and derive deterministic signals.

Design rule that everything downstream depends on: enrichment measures
EVIDENCE EXISTENCE PER MODALITY, never evidence quality in one modality.
A GitHub repo, a live pricing page, an App Store listing and a documented
ad campaign are all worth the same here. Weighting them differently is
what silently deletes whole direction dimensions before the rubric runs.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests

from .rubric import Applicant

UA = {"User-Agent": "exposure-select/1.0"}
TIMEOUT = 12

MONEY_RE = re.compile(
    r"(?:[$€£₺]\s?|\b)(\d[\d.,]*)\s?(k|m|bin|milyon|million|thousand)?\b\s*"
    r"(?:\+\s*)?(mrr|arr|revenue|ciro|aylık|monthly|annual)", re.I)
COUNT_RE = re.compile(r"\b(\d[\d.,]*)\s?(k|m)?\+?\s*(users?|customers?|clients?|"
                      r"subscribers?|followers?|members?|downloads?|kullanıcı|müşteri)", re.I)
YEARS_RE = re.compile(r"\b(\d{1,2})\+?\s*(?:years?|yıl|yr)\b", re.I)
TEAM_RE = re.compile(r"\bteam of\s*(\d{1,3})|(\d{1,3})\s*(?:person|kişilik)\s*(?:team|ekip)", re.I)

_MULT = {"k": 1e3, "bin": 1e3, "thousand": 1e3, "m": 1e6, "milyon": 1e6, "million": 1e6}


def _num(raw: str, suffix: str | None) -> float:
    raw = raw.replace(",", "").rstrip(".")
    try:
        v = float(raw)
    except ValueError:
        return 0.0
    return v * _MULT.get((suffix or "").lower(), 1.0)


class Cache:
    """URL-keyed cache. Rolling review means re-running constantly; without
    this you refetch the whole pool every time a single application lands."""

    def __init__(self, path: str | Path = ".enrich_cache.json"):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key): return self.data.get(key)

    def put(self, key, val):
        self.data[key] = val
        self.path.write_text(json.dumps(self.data))


def fetch_url(url: str, cache: Cache | None = None) -> dict:
    if cache and (hit := cache.get(url)):
        return hit
    art = {"url": url, "ok": False, "status": None, "title": "", "body": "", "kind": "web"}
    try:
        r = requests.get(url, headers=UA, timeout=TIMEOUT, allow_redirects=True)
        art["status"] = r.status_code
        art["ok"] = r.status_code < 400
        if art["ok"]:
            html = r.text[:400_000]
            m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
            art["title"] = re.sub(r"\s+", " ", m.group(1)).strip()[:200] if m else ""
            art["body"] = re.sub(r"<[^>]+>", " ", html)
            art["body"] = re.sub(r"\s+", " ", art["body"])[:20_000]
    except Exception as e:
        art["error"] = str(e)[:120]
    if cache:
        cache.put(url, art)
    return art


def fetch_github(handle_or_url: str, token: str | None = None, cache: Cache | None = None) -> dict:
    handle = re.sub(r"^.*github\.com/", "", (handle_or_url or "").strip().rstrip("/")).split("/")[0]
    if not handle:
        return {}
    key = f"gh::{handle}"
    if cache and (hit := cache.get(key)):
        return hit

    h = dict(UA)
    if token:
        h["Authorization"] = f"Bearer {token}"
    out = {"handle": handle, "ok": False}
    try:
        u = requests.get(f"https://api.github.com/users/{handle}", headers=h, timeout=TIMEOUT)
        if u.status_code == 403:
            out["error"] = "rate limited — set GITHUB_TOKEN"
        elif u.status_code < 400:
            repos = requests.get(
                f"https://api.github.com/users/{handle}/repos",
                headers=h, timeout=TIMEOUT,
                params={"per_page": 100, "sort": "pushed"}).json()
            if isinstance(repos, list):
                originals = [r for r in repos if not r.get("fork")]
                pushes = [r["pushed_at"] for r in repos if r.get("pushed_at")]
                latest = max(pushes) if pushes else None
                age = None
                if latest:
                    age = (datetime.now(timezone.utc) -
                           datetime.fromisoformat(latest.replace("Z", "+00:00"))).days
                out.update(
                    ok=True,
                    original_repos=len(originals),
                    stars_total=sum(r.get("stargazers_count", 0) for r in originals),
                    languages=sorted({r["language"] for r in originals if r.get("language")}),
                    commit_recency_days=age,
                    repo_text=" ".join(
                        f"{r.get('name','')} {r.get('description') or ''} "
                        f"{' '.join(r.get('topics') or [])}" for r in originals[:40]).lower(),
                )
    except Exception as e:
        out["error"] = str(e)[:120]
    if cache:
        cache.put(key, out)
    return out


def derive_signals(app: Applicant) -> dict:
    """Everything a deterministic rule can know. No model involved."""
    corpus = " ".join([app.text] + [a.get("body", "") for a in app.artifacts] +
                      [a.get("title", "") for a in app.artifacts] +
                      [app.signals.get("github", {}).get("repo_text", "")]).lower()
    gh = app.signals.get("github", {}) or {}

    money = max((_num(m.group(1), m.group(2)) for m in MONEY_RE.finditer(corpus)), default=0.0)
    counts = max((_num(m.group(1), m.group(2)) for m in COUNT_RE.finditer(corpus)), default=0.0)
    years = max((int(m.group(1)) for m in YEARS_RE.finditer(corpus)), default=0)
    team = max((int(g) for m in TEAM_RE.finditer(corpus) for g in m.groups() if g), default=0)

    return {
        "corpus": corpus,
        "n_links_claimed": len(app.artifacts),
        "n_links_live": len(app.verified_artifacts),
        "live_ratio": (len(app.verified_artifacts) / len(app.artifacts)) if app.artifacts else 0.0,
        "github_ok": bool(gh.get("ok")),
        "github_original_repos": gh.get("original_repos", 0),
        "github_stars_total": gh.get("stars_total", 0),
        "github_commit_recency_days": gh.get("commit_recency_days"),
        "revenue_claim_magnitude": money,
        "audience_claim": counts,
        "social_follower_count": counts,
        "domain_years_claim": years,
        "org_size_claim": team,
        "pricing_page_present": bool(re.search(r"\b(pricing|plans|subscribe|per month|/mo|fiyat)\b", corpus)),
        "live_product_url": any(a.get("ok") for a in app.artifacts if "github.com" not in a["url"]),
        "appstore_listing": bool(re.search(r"apps\.apple\.com|play\.google\.com", corpus)),
        "producthunt_or_launch_link": bool(re.search(r"producthunt\.com|launched on", corpus)),
        "hf_profile_present": "huggingface.co" in corpus,
        "arxiv_or_paper_link": bool(re.search(r"arxiv\.org|doi\.org|/paper", corpus)),
        "crunchbase_link": "crunchbase.com" in corpus,
        "investor_domain_email": bool(re.search(r"@[a-z0-9-]*(vc|capital|ventures|fund)\.", corpus)),
    }


def enrich(apps: list[Applicant], github_token: str | None = None,
           cache_path: str = ".enrich_cache.json", workers: int = 8,
           offline: bool = False) -> list[Applicant]:
    cache = Cache(cache_path)

    def one(app: Applicant) -> Applicant:
        urls = [u for u in ([app.website] + app.product_urls) if u.startswith("http")]
        if not offline:
            for u in dict.fromkeys(urls):
                app.artifacts.append(fetch_url(u, cache))
            if app.github:
                app.signals["github"] = fetch_github(app.github, github_token, cache)
        else:
            app.artifacts = [{"url": u, "ok": True, "title": "", "body": "", "kind": "web"}
                             for u in dict.fromkeys(urls)]
        app.signals.update(derive_signals(app))
        return app

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, apps))
