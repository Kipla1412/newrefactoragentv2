"""Retrieve clinical terminology from FHIR ValueSets via the GraphQL gateway.

A plain async service — not a Tool, not registered in a ToolRegistry, not visible
to the model. The orchestration layer calls it once per consultation, before the
agentic loop.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

from utils.logging_config import get_logger

logger = get_logger(__name__)

ENDPOINT_ENV = "FHIR_GQL_ENDPOINT"
DEFAULT_TIMEOUT = 5.0
MAX_LIMIT = 100
MAX_PAGES = 100
MAX_RETRY_AFTER = 5

EXPAND_QUERY = """
query ExpandValueSet($url: String!, $q: String, $limit: Int!, $offset: Int!) {
  expandTerminologyValueSetByUrl(url: $url, q: $q, limit: $limit, offset: $offset) {
    url
    title
    total
    offset
    concepts {
      code
      display
      system
      definition
      synonyms
    }
  }
}
"""


@dataclass
class RetrievedConcept:
    system: str
    code: str
    display: str
    definition: str | None = None
    synonyms: list[str] = field(default_factory=list)


@dataclass
class ValueSetTerminology:
    url: str
    use: str
    description: str
    status: str = "ok"            # ok | error
    error_kind: str | None = None  # auth | forbidden | invalid_valueset | rate_limited | unavailable | malformed | truncated | config
    title: str | None = None
    total: int = 0
    concepts: list[RetrievedConcept] = field(default_factory=list)


@dataclass
class TerminologyResult:
    value_sets: list[ValueSetTerminology] = field(default_factory=list)


class _PageError(Exception):
    def __init__(self, kind: str, retryable: bool = False, retry_after: float | None = None):
        super().__init__(kind)
        self.kind = kind
        self.retryable = retryable
        self.retry_after = retry_after


def _as_dict(value_set: Any) -> dict[str, Any]:
    """Accept a Pydantic ``ValueSetRef`` as well as a plain mapping."""
    if isinstance(value_set, dict):
        return dict(value_set)
    dump = getattr(value_set, "model_dump", None)
    if callable(dump):
        return dict(dump())
    return dict(vars(value_set))


def _resolve_endpoint(config: Any, override: str | None) -> str | None:
    return (
        override
        or getattr(config, "fhir_gql_endpoint", None)
        or os.environ.get(ENDPOINT_ENV)
    )


def _parse_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise _PageError("malformed")
    errors = body.get("errors")
    if errors:
        first = errors[0] if isinstance(errors, list) and errors else {}
        code = (first.get("extensions") or {}).get("code") if isinstance(first, dict) else None
        if code in (400, 404):
            raise _PageError("invalid_valueset")
        if code == 403:
            raise _PageError("forbidden")
        if code == 422 or code is None:
            raise _PageError("unavailable")
        if isinstance(code, int) and code >= 500:
            raise _PageError("unavailable", retryable=True)
        raise _PageError("unavailable")
    data = body.get("data")
    page = data.get("expandTerminologyValueSetByUrl") if isinstance(data, dict) else None
    if not isinstance(page, dict) or not isinstance(page.get("concepts"), list):
        raise _PageError("malformed")
    return page


async def _fetch_page(
    client: httpx.AsyncClient,
    endpoint: str,
    token: str,
    url: str,
    limit: int,
    offset: int,
    request_id: str | None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if request_id:
        headers["X-Request-ID"] = request_id
    variables = {"url": url, "q": None, "limit": limit, "offset": offset}

    for attempt in range(2):
        try:
            response = await client.post(
                endpoint,
                json={"query": EXPAND_QUERY, "variables": variables},
                headers=headers,
            )
        except httpx.TimeoutException:
            # TimeoutException subclasses TransportError, so it must come first.
            if attempt == 0:
                continue
            raise _PageError("timeout")
        except httpx.TransportError:
            if attempt == 0:
                continue
            raise _PageError("connection")
        except httpx.HTTPError:
            raise _PageError("connection")

        if response.status_code == 401:
            raise _PageError("auth")
        if response.status_code == 403:
            raise _PageError("forbidden")
        if response.status_code == 429:
            if attempt == 0:
                wait = response.headers.get("Retry-After")
                try:
                    delay = min(float(wait), MAX_RETRY_AFTER) if wait else 1.0
                except ValueError:
                    delay = 1.0
                await asyncio.sleep(max(0.0, delay))
                continue
            raise _PageError("rate_limited")
        if 400 <= response.status_code < 500:
            raise _PageError("invalid_valueset" if response.status_code in (400, 404) else "unavailable")
        if response.status_code >= 500:
            if attempt == 0:
                continue
            raise _PageError("unavailable")
        try:
            body = response.json()
        except ValueError:
            raise _PageError("malformed")
        return _parse_body(body)

    raise _PageError("unavailable")


async def _retrieve_one(
    client: httpx.AsyncClient,
    endpoint: str,
    token: str,
    value_set: dict[str, Any],
    request_id: str | None,
) -> ValueSetTerminology:
    url = str(value_set.get("url", ""))
    entry = ValueSetTerminology(
        url=url,
        use=str(value_set.get("use", "")),
        description=str(value_set.get("description", "")),
    )
    started = time.perf_counter()
    offset = 0
    seen_pages: set[tuple[str, ...]] = set()
    try:
        for _ in range(MAX_PAGES):
            page = await _fetch_page(client, endpoint, token, url, MAX_LIMIT, offset, request_id)
            if entry.title is None:
                entry.title = page.get("title")
            total = page.get("total")
            if isinstance(total, int):
                entry.total = total
            concepts = page["concepts"]
            # A server that ignores `offset` (or omits `total`) would otherwise
            # loop forever returning the same page. Detect it and refuse to claim
            # the set was fully retrieved.
            codes_signature = tuple(
                str(item.get("code", "")) for item in concepts if isinstance(item, dict)
            )
            if codes_signature in seen_pages:
                entry.status = "error"
                entry.error_kind = "malformed"
                break
            seen_pages.add(codes_signature)
            for item in concepts:
                if not isinstance(item, dict):
                    continue
                entry.concepts.append(
                    RetrievedConcept(
                        system=str(item.get("system", "")),
                        code=str(item.get("code", "")),
                        display=str(item.get("display", "")),
                        definition=item.get("definition"),
                        synonyms=list(item.get("synonyms") or []),
                    )
                )
            if not concepts:
                break
            offset += len(concepts)
            if isinstance(total, int) and offset >= total:
                break
            if len(concepts) < MAX_LIMIT:
                break
        else:
            # Exhausted MAX_PAGES without reaching the end of the ValueSet.
            entry.status = "error"
            entry.error_kind = "truncated"
            entry.concepts = []
    except _PageError as exc:
        entry.status = "error"
        entry.error_kind = exc.kind
        entry.concepts = []
    except Exception:
        entry.status = "error"
        entry.error_kind = "unavailable"
        entry.concepts = []

    logger.info(
        "terminology value_set=%s status=%s kind=%s concepts=%d elapsed_ms=%.1f request_id=%s",
        entry.url, entry.status, entry.error_kind, len(entry.concepts),
        (time.perf_counter() - started) * 1000.0, request_id,
    )
    return entry


async def retrieve_value_set_terminology(
    value_sets: Iterable[dict[str, Any]] | None,
    auth_token: str | None,
    config: Any = None,
    request_id: str | None = None,
    *,
    endpoint: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    transport: httpx.AsyncBaseTransport | None = None,
) -> TerminologyResult:
    """Retrieve every concept of every supplied ValueSet in one call.

    One ``httpx.AsyncClient`` is shared across all pages and value sets. A failure
    for one ValueSet is recorded on that entry and never discards the others.
    Raises nothing: failures are expressed in each entry's ``status``/``error_kind``.
    """
    items = [_as_dict(v) for v in (value_sets or [])]
    if not items:
        return TerminologyResult([])

    resolved = _resolve_endpoint(config, endpoint)
    if not resolved or not auth_token:
        return TerminologyResult([
            ValueSetTerminology(
                url=str(v.get("url", "")),
                use=str(v.get("use", "")),
                description=str(v.get("description", "")),
                status="error",
                error_kind="config" if not resolved else "auth",
            )
            for v in items
        ])

    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        results = []
        for item in items:
            results.append(await _retrieve_one(client, resolved, auth_token, item, request_id))
    return TerminologyResult(results)
