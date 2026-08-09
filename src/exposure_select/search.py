"""The search-provider abstraction bounded, claim-driven research issues
queries through.

`SearchProvider` never raises. A provider that fails returns a
`SearchResponse` with `ok=False` and a named error; the claim it was
searching for is then recorded as *not researched*, with the failure named —
see `research.py`. Provider failure is never a finding about a source, and
never a judgement about the applicant: a dead search backend is a fact about
our tooling, and must not end up looking like a fact about the evidence.

`NullSearchProvider` is the default. Research is inert by construction until
an operator both flips `research.enabled` in rubric.yaml AND wires in a real
provider — in Phase 2A there is no real network provider to wire in, so
enabling research today cannot cause a live network call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str = ""
    snippet: str = ""
    rank: int = 0


@dataclass
class SearchResponse:
    hits: list = field(default_factory=list)
    ok: bool = True
    error: str = ""


class SearchProvider:
    name = "base"

    def search(self, query: str, k: int = 3) -> SearchResponse:
        raise NotImplementedError


class NullSearchProvider(SearchProvider):
    """Always succeeds, always finds nothing. This is what every rubric.yaml
    ships with — the research layer is off by construction, not just by a
    config flag somebody could forget to check."""
    name = "null"

    def search(self, query: str, k: int = 3) -> SearchResponse:
        return SearchResponse(hits=[], ok=True)


class MockSearchProvider(SearchProvider):
    """Deterministic, offline, used by tests and nothing else. `fixtures`
    maps a normalised query string to the hits it should return. A query
    with no fixture entry is a genuine miss (`ok=True, hits=[]`), not an
    error — tests need to be able to distinguish "searched and found
    nothing" from "the provider is down" on purpose, which is exactly the
    distinction this module's own callers have to make."""
    name = "mock"

    def __init__(self, fixtures: dict | None = None):
        self.fixtures = fixtures or {}

    def search(self, query: str, k: int = 3) -> SearchResponse:
        hits = self.fixtures.get(normalise_query(query), [])
        return SearchResponse(hits=list(hits[:k]), ok=True)


def normalise_query(q: str) -> str:
    q = (q or "").strip().lower()
    q = re.sub(r"[\"']", "", q)
    q = re.sub(r"\s+", " ", q)
    return q


def make_provider(cfg: dict, fixtures: dict | None = None) -> SearchProvider:
    """Provider-independent factory. In Phase 2A the only real options are
    "null" (default) and "mock" (requires `fixtures` supplied by the caller
    in code — never by config, since fixtures cannot be expressed in
    rubric.yaml). An unrecognised or unusable name falls back to
    NullSearchProvider rather than raising, so a config typo disables
    research instead of crashing a review round."""
    name = (cfg or {}).get("provider", "null")
    if name == "mock" and fixtures is not None:
        return MockSearchProvider(fixtures)
    return NullSearchProvider()
