"""Phase 2 — clinical terminology retrieval service (all HTTP mocked)."""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

from services.clinical_terminology import (
    EXPAND_QUERY,
    MAX_LIMIT,
    TerminologyResult,
    retrieve_value_set_terminology,
)

GW = "https://gateway.test/gql/fhir"
VS = {"url": "https://c.test/vs/orderable", "use": "ServiceRequest.code",
      "description": "Tests and scans"}
VS2 = {"url": "https://c.test/vs/pathology", "use": "Observation.code",
       "description": "Pathology tests"}


def _concept(i: int) -> dict:
    return {"code": f"C{i}", "display": f"Concept {i}", "system": "http://loinc.org",
            "definition": f"def {i}", "synonyms": [f"syn {i}"]}


def _page(url: str, concepts: list, total: int, offset: int = 0, title: str = "Orderable") -> dict:
    return {"data": {"expandTerminologyValueSetByUrl": {
        "url": url, "title": title, "total": total, "offset": offset,
        "concepts": concepts}}}


def _transport(responses):
    """Responses: list of (status, body_dict) or exceptions, consumed in order."""
    queue = list(responses)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body, headers={"Retry-After": "0"})

    transport = httpx.MockTransport(handler)
    transport.seen = seen  # type: ignore[attr-defined]
    return transport


def _call(responses, value_sets=None, token="tok-123"):
    transport = _transport(responses)
    result = asyncio.run(retrieve_value_set_terminology(
        [VS] if value_sets is None else value_sets, token, endpoint=GW, transport=transport))
    return result, transport


# 1
def test_single_value_set_retrieval():
    result, _ = _call([(200, _page(VS["url"], [_concept(0), _concept(1)], 2))])
    entry = result.value_sets[0]
    assert entry.status == "ok" and len(entry.concepts) == 2 and entry.total == 2
    assert entry.title == "Orderable" and entry.use == VS["use"]
    assert entry.concepts[0].system == "http://loinc.org" and entry.concepts[0].synonyms == ["syn 0"]


# 2
def test_multiple_value_sets_retrieval():
    result, _ = _call([
        (200, _page(VS["url"], [_concept(0)], 1)),
        (200, _page(VS2["url"], [_concept(1), _concept(2)], 2)),
    ], value_sets=[VS, VS2])
    assert [e.status for e in result.value_sets] == ["ok", "ok"]
    assert [len(e.concepts) for e in result.value_sets] == [1, 2]
    assert result.value_sets[1].url == VS2["url"]


# 3
def test_empty_value_set_list_returns_empty():
    result = asyncio.run(retrieve_value_set_terminology([], "tok", endpoint=GW))
    assert result.value_sets == []


# 4 + 5
def test_pagination_multiple_pages_and_offsets():
    total = MAX_LIMIT + 5
    first = [_concept(i) for i in range(MAX_LIMIT)]
    second = [_concept(i) for i in range(MAX_LIMIT, total)]
    result, transport = _call([
        (200, _page(VS["url"], first, total, offset=0)),
        (200, _page(VS["url"], second, total, offset=MAX_LIMIT)),
    ])
    assert len(result.value_sets[0].concepts) == total
    import json
    sent = [json.loads(r.content)["variables"]["offset"] for r in transport.seen]
    assert sent == [0, MAX_LIMIT]


def test_max_pages_truncation_marks_error_and_clears_concepts(monkeypatch):
    import services.clinical_terminology as svc
    monkeypatch.setattr(svc, "MAX_PAGES", 2)
    monkeypatch.setattr(svc, "MAX_LIMIT", 2)
    total = 10
    p1 = _page(VS["url"], [_concept(0), _concept(1)], total, offset=0)
    p2 = _page(VS["url"], [_concept(2), _concept(3)], total, offset=2)
    result, transport = _call([(200, p1), (200, p2)])
    entry = result.value_sets[0]
    assert len(transport.seen) == 2
    assert entry.status == "error"
    assert entry.error_kind == "truncated"
    assert entry.concepts == []
    assert entry.total == total


# 6 + 7
def test_graphql_query_variables_and_bearer_token():
    result, transport = _call([(200, _page(VS["url"], [], 0))], token="secret-token")
    import json
    body = json.loads(transport.seen[0].content)
    assert body["query"] == EXPAND_QUERY
    assert body["variables"] == {"url": VS["url"], "q": None, "limit": MAX_LIMIT, "offset": 0}
    assert transport.seen[0].headers["authorization"] == "Bearer secret-token"
    assert result.value_sets[0].status == "ok"


# 8
def test_success_with_zero_concepts():
    result, _ = _call([(200, _page(VS["url"], [], 0))])
    entry = result.value_sets[0]
    assert entry.status == "ok" and entry.concepts == [] and entry.total == 0


# 9
def test_http_401_and_403_are_distinguished():
    result, _ = _call([(401, {"detail": "Token expired"})])
    assert (result.value_sets[0].status, result.value_sets[0].error_kind) == ("error", "auth")
    result2, _ = _call([(403, {"detail": "forbidden"})])
    assert result2.value_sets[0].error_kind == "forbidden"


# 10
@pytest.mark.parametrize("status", [400, 404])
def test_http_4xx_invalid_value_set(status):
    result, _ = _call([(status, {"detail": "bad"})])
    assert result.value_sets[0].error_kind == "invalid_valueset"


# 11
def test_429_retries_then_succeeds():
    result, transport = _call([(429, {}), (200, _page(VS["url"], [_concept(0)], 1))])
    assert result.value_sets[0].status == "ok" and len(transport.seen) == 2


def test_429_twice_fails_rate_limited():
    result, transport = _call([(429, {}), (429, {})])
    assert result.value_sets[0].error_kind == "rate_limited" and len(transport.seen) == 2


# 12
def test_5xx_is_retried_once():
    result, transport = _call([(503, {}), (200, _page(VS["url"], [], 0))])
    assert result.value_sets[0].status == "ok" and len(transport.seen) == 2
    failed, t2 = _call([(503, {}), (503, {})])
    assert failed.value_sets[0].error_kind == "unavailable" and len(t2.seen) == 2


# 13
def test_timeout_is_retried_once():
    result, transport = _call([httpx.ReadTimeout("slow"),
                               (200, _page(VS["url"], [], 0))])
    assert result.value_sets[0].status == "ok" and len(transport.seen) == 2
    failed, _ = _call([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")])
    assert failed.value_sets[0].error_kind == "timeout"


# 14
@pytest.mark.parametrize("gql_code,kind", [(404, "invalid_valueset"), (403, "forbidden"),
                                           (None, "unavailable")])
def test_graphql_errors_with_http_200(gql_code, kind):
    body = {"data": None, "errors": [{"message": "boom", "extensions": {"code": gql_code}}]}
    result, _ = _call([(200, body)])
    assert result.value_sets[0].error_kind == kind


# 15
@pytest.mark.parametrize("body", [[], {"no": "data"}, {"data": {"expandTerminologyValueSetByUrl": {"concepts": "bad"}}}])
def test_malformed_response(body):
    result, _ = _call([(200, body)])
    assert result.value_sets[0].status == "error" and result.value_sets[0].error_kind == "malformed"


# 16
def test_one_value_set_failing_preserves_the_other():
    result, _ = _call([(401, {"detail": "expired"}),
                       (200, _page(VS2["url"], [_concept(0)], 1))], value_sets=[VS, VS2])
    assert result.value_sets[0].error_kind == "auth"
    assert result.value_sets[1].status == "ok" and len(result.value_sets[1].concepts) == 1


# 17
def test_no_token_in_logs(caplog):
    with caplog.at_level(logging.INFO):
        _call([(200, _page(VS["url"], [_concept(0)], 1))], token="super-secret-token")
    text = caplog.text
    assert "super-secret-token" not in text
    assert "Bearer" not in text
    assert VS["url"] in text  # safe metadata is logged


# 18
def test_no_fabricated_concepts_on_failure():
    result, _ = _call([(401, {})])
    entry = result.value_sets[0]
    assert entry.status == "error" and entry.concepts == [] and entry.total == 0


# --- cleanup additions -----------------------------------------------------

from api.routers.schemas import ValueSetRef


def test_accepts_pydantic_value_set_ref():
    ref = ValueSetRef(url=VS["url"], use=VS["use"], description=VS["description"])
    result, _ = _call([(200, _page(VS["url"], [_concept(0)], 1))], value_sets=[ref])
    entry = result.value_sets[0]
    assert entry.status == "ok" and entry.url == VS["url"] and len(entry.concepts) == 1


def _raw_page(concepts, total=None):
    body = {"url": VS["url"], "title": "T", "offset": 0, "concepts": concepts}
    if total is not None:
        body["total"] = total
    return {"data": {"expandTerminologyValueSetByUrl": body}}


def test_repeated_page_without_total_is_detected():
    full = _raw_page([_concept(i) for i in range(MAX_LIMIT)])
    result, transport = _call([(200, full), (200, full), (200, full)])
    entry = result.value_sets[0]
    assert entry.status == "error" and entry.error_kind == "malformed"
    assert len(transport.seen) == 2, "must stop instead of looping"


def test_missing_total_with_short_page_completes():
    result, _ = _call([(200, _raw_page([_concept(0)]))])
    entry = result.value_sets[0]
    assert entry.status == "ok" and len(entry.concepts) == 1 and entry.total == 0


def test_connection_error_is_distinct_from_timeout():
    conn, _ = _call([httpx.ConnectError("refused"), httpx.ConnectError("refused")])
    assert conn.value_sets[0].error_kind == "connection"
    timeout, _ = _call([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")])
    assert timeout.value_sets[0].error_kind == "timeout"
