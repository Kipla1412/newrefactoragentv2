"""Evidence-grounded web search tool for the PHA Domain Expert Agent.

Supports two backends behind a small Strategy protocol (SRP / OCP / DIP):
  - **Tavily API** (preferred when ``TAVILY_API_KEY`` is set and ``tavily`` is
    installed — native domain filtering and relevance scores).
  - **DuckDuckGo (``ddgs``)** (zero-key fallback with authoritative health
    domain ranking).

Safety & reliability:
  - Explicit backend validation (no silent typo fallback).
  - Outgoing PHI guard blocks obvious identifiers (email, SSN, phone, MRN, DOB)
    before any query leaves the process.
  - Async timeout via ``asyncio.wait_for`` so stalled HTTP calls cannot hang
    indefinitely.
  - Structured ``ToolResult`` errors (no ``print()`` or swallowed failures).
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from config.config import Config
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from utils.logging_config import get_logger

logger = get_logger(__name__)

MAX_RESULTS_CAP = 10
DEFAULT_TIMEOUT_SECONDS = 15.0
VALID_BACKENDS = frozenset({"auto", "tavily", "duckduckgo"})

DEFAULT_HEALTH_DOMAINS: tuple[str, ...] = (
    "mayoclinic.org",
    "cdc.gov",
    "who.int",
    "nih.gov",
    "clevelandclinic.org",
    "webmd.com",
    "healthline.com",
)

# Deterministic outgoing-query PHI guards (defense in depth — not exhaustive).
_PHI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone number", re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("MRN", re.compile(r"\b(?:mrn|medical\s+record\s*(?:number|no|#)?)\s*[:=#]?\s*[A-Za-z0-9-]{4,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:dob|date\s+of\s+birth|born\s+on)\s*[:=]?\s*\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", re.I)),
)


@dataclass(frozen=True)
class SearchResult:
    """Normalized search result returned by any backend."""

    title: str
    url: str
    snippet: str
    score: float | None = None
    authoritative: bool = False


class SearchBackend(Protocol):
    """Strategy interface implemented by each web search provider."""

    name: str

    def search(
        self,
        query: str,
        max_results: int,
        include_domains: tuple[str, ...],
    ) -> list[SearchResult]: ...


class WebSearchParams(BaseModel):
    query: str = Field(
        ...,
        description="Search query for medical/health guidelines or literature (do not include patient identifiers).",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=MAX_RESULTS_CAP,
        description="Maximum number of search results to return (1-10).",
    )
    include_domains: list[str] | None = Field(
        default=None,
        description="Optional authoritative domains to prefer/filter (defaults to curated health sources).",
    )


SearchFn = Callable[[str, int], list[dict[str, Any]]]


def detect_phi_in_query(query: str) -> list[str]:
    """Return labels of obvious PHI patterns detected in an outgoing query."""
    return [label for label, pattern in _PHI_PATTERNS if pattern.search(query)]


def _is_authoritative_url(url: str, domains: tuple[str, ...]) -> bool:
    if not url or not domains:
        return False
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    if not host:
        return False
    for domain in domains:
        normalized = domain.lower().lstrip(".").rstrip(".")
        if host == normalized or host.endswith("." + normalized):
            return True
    return False


def _normalize_items(
    raw_items: list[dict[str, Any]],
    max_results: int,
    domains: tuple[str, ...],
) -> list[SearchResult]:
    results: list[SearchResult] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = str(item.get("body") or item.get("content") or item.get("snippet") or "").strip()
        raw_score = item.get("score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) else None
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=snippet,
                score=score,
                authoritative=_is_authoritative_url(url, domains),
            )
        )
    # Prefer authoritative health domains while preserving relative order inside each group.
    results.sort(key=lambda r: (0 if r.authoritative else 1))
    return results[:max_results]


def _default_ddgs_search(query: str, max_results: int) -> list[dict[str, Any]]:
    from ddgs import DDGS

    with DDGS() as client:
        return list(client.text(query, max_results=max_results) or [])


class DuckDuckGoSearchBackend:
    """Zero-key fallback backend powered by ``ddgs``."""

    name = "duckduckgo"

    def __init__(self, search_fn: SearchFn | None = None) -> None:
        self._search_fn = search_fn or _default_ddgs_search

    def search(
        self,
        query: str,
        max_results: int,
        include_domains: tuple[str, ...],
    ) -> list[SearchResult]:
        # Over-fetch slightly so authoritative domains can float to the top.
        fetch_count = min(max_results * 2, MAX_RESULTS_CAP * 2)
        raw = list(self._search_fn(query, fetch_count) or [])
        return _normalize_items(raw, max_results, include_domains)


class TavilySearchBackend:
    """Primary backend powered by Tavily API (reuses client across calls)."""

    name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        search_depth: str = "basic",
        client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Tavily API key is required for backend='tavily'.")
        self._api_key = api_key
        self._search_depth = search_depth
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from tavily import TavilyClient
            except ImportError as exc:
                raise ImportError(
                    "Tavily package not installed. Install with: uv add tavily-python"
                ) from exc
            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    def search(
        self,
        query: str,
        max_results: int,
        include_domains: tuple[str, ...],
    ) -> list[SearchResult]:
        client = self._get_client()
        response = client.search(
            query=query,
            max_results=max_results,
            include_domains=list(include_domains) if include_domains else None,
            search_depth=self._search_depth,
        )
        raw = list((response or {}).get("results") or []) if isinstance(response, dict) else []
        return _normalize_items(raw, max_results, include_domains)


def _tavily_available(api_key: str | None) -> bool:
    if not api_key:
        return False
    try:
        import importlib.util

        return importlib.util.find_spec("tavily") is not None
    except Exception:  # noqa: BLE001 - treat probe error as unavailable
        return False


def _resolve_backend(
    backend: str,
    api_key: str | None,
    search_fn: SearchFn | None,
    tavily_search_depth: str,
) -> SearchBackend:
    normalized = backend.strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported web search backend '{backend}'. "
            f"Expected one of: {', '.join(sorted(VALID_BACKENDS))}."
        )
    if search_fn is not None:
        return DuckDuckGoSearchBackend(search_fn=search_fn)

    resolved_key = api_key or os.environ.get("TAVILY_API_KEY")
    if normalized == "tavily":
        if not resolved_key:
            raise ValueError(
                "TAVILY_API_KEY is required when backend='tavily'. "
                "Set TAVILY_API_KEY or use backend='duckduckgo'/'auto'."
            )
        return TavilySearchBackend(resolved_key, search_depth=tavily_search_depth)
    if normalized == "duckduckgo":
        return DuckDuckGoSearchBackend()
    # "auto": prefer Tavily when both key and package are present, else ddgs.
    if _tavily_available(resolved_key):
        return TavilySearchBackend(resolved_key, search_depth=tavily_search_depth)
    return DuckDuckGoSearchBackend()


class WebSearchTool(Tool):
    """Search authoritative web sources for clinical guidelines and health facts."""

    name = "web_search"
    description = (
        "Search the web for clinical guidelines, peer-reviewed health information, "
        "biomarker reference ranges, and evidence-based wellness recommendations. "
        "Prefers authoritative health sources and rejects queries containing obvious PHI."
    )
    kind = ToolKind.NETWORK
    schema = WebSearchParams

    def __init__(
        self,
        config: Config,
        *,
        backend: str = "auto",
        api_key: str | None = None,
        search_fn: SearchFn | None = None,
        search_backend: SearchBackend | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        default_domains: tuple[str, ...] = DEFAULT_HEALTH_DOMAINS,
        tavily_search_depth: str = "basic",
    ) -> None:
        super().__init__(config)
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds
        self.default_domains = tuple(default_domains)
        self._backend: SearchBackend = (
            search_backend
            if search_backend is not None
            else _resolve_backend(backend, api_key, search_fn, tavily_search_depth)
        )

    @property
    def backend_name(self) -> str:
        return self._backend.name

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = WebSearchParams(**invocation.params)
        query = params.query.strip()
        if not query:
            return ToolResult.error_result(
                "Search query cannot be empty.",
                metadata={"status": "rejected", "found": False},
            )

        phi_hits = detect_phi_in_query(query)
        if phi_hits:
            return ToolResult.error_result(
                "Web search blocked: query appears to contain personal identifier(s): "
                + ", ".join(phi_hits)
                + ". Remove patient identifiers and retry.",
                metadata={"status": "blocked_phi", "phi_types": phi_hits, "found": False},
            )

        domains = (
            tuple(d.strip() for d in params.include_domains if d.strip())
            if params.include_domains is not None
            else self.default_domains
        )

        try:
            results = await asyncio.wait_for(
                asyncio.to_thread(
                    self._backend.search,
                    query,
                    params.max_results,
                    domains,
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Web search timed out after %.1fs (backend=%s)",
                self.timeout_seconds,
                self._backend.name,
            )
            return ToolResult.error_result(
                f"Web search timed out after {self.timeout_seconds}s.",
                metadata={
                    "status": "timeout",
                    "backend": self._backend.name,
                    "query": query,
                    "found": False,
                },
            )
        except Exception as exc:  # noqa: BLE001 - provider/network failures are tool errors
            logger.warning(
                "Web search failed (backend=%s): %s", self._backend.name, exc
            )
            return ToolResult.error_result(
                f"Web search failed: {exc}",
                metadata={
                    "status": "failed",
                    "backend": self._backend.name,
                    "query": query,
                    "found": False,
                },
            )

        if not results:
            return ToolResult.success_result(
                f"No web search results found for '{query}'.",
                metadata={
                    "status": "ok",
                    "backend": self._backend.name,
                    "query": query,
                    "found": False,
                    "count": 0,
                    "results": [],
                },
            )

        serialized: list[dict[str, Any]] = []
        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            badge = " [authoritative]" if item.authoritative else ""
            entry: dict[str, Any] = {
                "title": item.title,
                "url": item.url,
                "snippet": item.snippet,
                "authoritative": item.authoritative,
            }
            if item.score is not None:
                entry["score"] = item.score
            serialized.append(entry)
            lines.append(f"{idx}. {item.title}{badge}\n   URL: {item.url}\n   {item.snippet}")

        return ToolResult.success_result(
            "\n\n".join(lines),
            metadata={
                "status": "ok",
                "backend": self._backend.name,
                "query": query,
                "found": True,
                "count": len(serialized),
                "authoritative_count": sum(1 for r in serialized if r["authoritative"]),
                "results": serialized,
            },
        )
