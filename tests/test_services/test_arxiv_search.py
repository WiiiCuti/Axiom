"""arXiv provider: process-wide gate (single in-flight request, spacing, breaker,
deadline), retry/backoff, query builder, parsing.

No network: every request goes through httpx.MockTransport, and time is a
fake clock whose sleep() advances the clock instead of waiting.
"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from src.services import academic_search
from src.services.academic_search import (
    AcademicSearchService,
    ArxivCircuitOpenError,
    ArxivDeadlineError,
    _arxiv_query_terms,
    _arxiv_search_query,
    _ArxivThrottle,
    _parse_arxiv_feed,
)

_ABSTRACT = "We study nearest-centroid and kernel classifiers on the Phoneme benchmark. " * 4


def _entry(arxiv_id: str, title: str, *, abstract: str = _ABSTRACT, authors=("Ada Lovelace",)) -> str:
    author_xml = "".join(f"<author><name>{name}</name></author>" for name in authors)
    return (
        "<entry>"
        f"<id>http://arxiv.org/abs/{arxiv_id}</id>"
        f"<title>{title}</title>"
        f"<summary>{abstract}</summary>"
        f"{author_xml}"
        "<published>2022-10-07T12:00:00Z</published>"
        "</entry>"
    )


def _feed(*entries: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom">'
        + "".join(entries)
        + "</feed>"
    )


_ONE_ENTRY_FEED = _feed(_entry("2210.03822v1", "Is margin all you need?"))
_EMPTY_FEED = _feed()


class _FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


@pytest.fixture
def fake_time(monkeypatch):
    fake = _FakeTime()
    monkeypatch.setattr(
        academic_search,
        "_ARXIV_THROTTLE",
        _ArxivThrottle(3.0, clock=fake.clock, sleep=fake.sleep),
    )
    return fake


def _service(handler) -> AcademicSearchService:
    return AcademicSearchService(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_concurrent_arxiv_calls_never_overlap_and_wait_3s_after_previous_end(fake_time):
    """Each fake request 'takes' 7s; the next one must start >= previous end + 3s."""
    spans: list[tuple[float, float]] = []
    in_flight = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight
        in_flight += 1
        assert in_flight == 1, "two arXiv requests open at once"
        start = fake_time.now
        await fake_time.sleep(7.0)
        spans.append((start, fake_time.now))
        in_flight -= 1
        return httpx.Response(200, text=_ONE_ENTRY_FEED)

    services = [_service(handler) for _ in range(4)]
    results = await asyncio.gather(
        *(svc._search_arxiv(f"phoneme dataset query{i}", 10) for i, svc in enumerate(services))
    )

    assert all(len(papers) == 1 for papers in results)
    assert len(spans) == 4
    for (_prev_start, prev_end), (next_start, _next_end) in zip(spans, spans[1:]):
        assert next_start >= prev_end + 3.0, spans
    assert spans[-1][0] - spans[0][0] == pytest.approx(3 * (7.0 + 3.0))


async def test_throttle_rebinds_lock_across_event_loops():
    fake = _FakeTime()
    throttle = _ArxivThrottle(3.0, clock=fake.clock, sleep=fake.sleep)

    async def two() -> list[float]:
        starts = []
        for _ in range(2):
            async with throttle.slot(deadline=fake.now + 60) as started:
                starts.append(started)
        return starts

    # Each asyncio.run() is a fresh event loop; run them in worker threads so
    # they never collide with a loop pytest may already be running.
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(asyncio.run, two()).result() == [1000.0, 1003.0]
        assert pool.submit(asyncio.run, two()).result() == [1006.0, 1009.0]


async def test_circuit_breaker_opens_after_consecutive_failures_and_skips_arxiv(fake_time):
    calls = 0
    status = [503]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status[0], text=_ONE_ENTRY_FEED if status[0] == 200 else "busy")

    service = _service(handler)
    with pytest.raises(httpx.HTTPStatusError):
        await service._search_arxiv("phoneme dataset", 10)  # 3 failed attempts -> breaker opens
    assert calls == 3

    with pytest.raises(ArxivCircuitOpenError):
        await service._search_arxiv("phoneme openml", 10)
    assert calls == 3  # skipped without any HTTP request

    fake_time.now += 300.0  # cooldown elapsed
    status[0] = 200
    assert len(await service._search_arxiv("phoneme openml", 10)) == 1
    assert calls == 4


async def test_circuit_breaker_counts_failures_across_concurrent_calls(fake_time):
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    results = await asyncio.gather(
        *(_service(handler)._search_arxiv(f"phoneme query{i}", 10) for i in range(4)),
        return_exceptions=True,
    )

    # 3 consecutive failures open the breaker; nothing returns an empty list.
    assert calls == 3
    assert all(isinstance(result, Exception) for result in results)
    assert any(isinstance(result, ArxivCircuitOpenError) for result in results)


async def test_success_resets_consecutive_failure_count(fake_time):
    responses = [
        httpx.Response(429, text="slow"),
        httpx.Response(429, text="slow"),
        httpx.Response(200, text=_ONE_ENTRY_FEED),
        httpx.Response(429, text="slow"),
        httpx.Response(200, text=_ONE_ENTRY_FEED),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    service = _service(handler)
    assert len(await service._search_arxiv("phoneme dataset", 10)) == 1
    assert len(await service._search_arxiv("phoneme dataset", 10)) == 1  # breaker stayed closed
    assert responses == []


async def test_call_deadline_bounds_retries(fake_time):
    spans: list[tuple[float, float]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        start = fake_time.now
        await fake_time.sleep(25.0)
        spans.append((start, fake_time.now))
        return httpx.Response(503, text="busy")

    t0 = fake_time.now
    with pytest.raises(ArxivDeadlineError) as excinfo:
        await _service(handler)._search_arxiv("phoneme dataset", 10)

    # attempt 1: 0-25s, backoff 5s; attempt 2: 30-55s, backoff 10s -> 65s > 60s deadline.
    assert [(a - t0, b - t0) for a, b in spans] == [(0.0, 25.0), (30.0, 55.0)]
    assert fake_time.now - t0 <= 60.0
    assert isinstance(excinfo.value.__cause__, httpx.HTTPStatusError)


async def test_call_deadline_covers_queue_wait_and_caps_request_timeout(fake_time):
    seen: list[tuple[float, float]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append((fake_time.now, request.extensions["timeout"]["read"]))
        for _ in range(5):  # let the other calls start (and fix their deadlines) at t0
            await asyncio.sleep(0)
        await fake_time.sleep(40.0)
        return httpx.Response(200, text=_ONE_ENTRY_FEED)

    t0 = fake_time.now
    results = await asyncio.gather(
        *(_service(handler)._search_arxiv(f"phoneme query{i}", 10) for i in range(3)),
        return_exceptions=True,
    )

    # call 1: 0-40s; call 2 starts at 43s with only 17s left; call 3 would start at 86s > 60s.
    assert [(start - t0, timeout) for start, timeout in seen] == [(0.0, 20.0), (43.0, 17.0)]
    assert len(results[0]) == 1 and len(results[1]) == 1
    assert isinstance(results[2], ArxivDeadlineError)


async def test_arxiv_retries_406_then_succeeds(fake_time):
    starts: list[float] = []
    responses = [httpx.Response(406, text="Not Acceptable"), httpx.Response(200, text=_ONE_ENTRY_FEED)]

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_time.now)
        return responses.pop(0)

    papers = await _service(handler)._search_arxiv("phoneme dataset", 10)

    assert [paper["paper_id"] for paper in papers] == ["arxiv:2210.03822"]
    assert len(starts) == 2
    assert starts[1] - starts[0] >= 5.0  # backoff, not just the 3s throttle


async def test_arxiv_retries_timeout_then_succeeds(fake_time):
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, text=_ONE_ENTRY_FEED)

    papers = await _service(handler)._search_arxiv("phoneme dataset", 10)

    assert len(papers) == 1
    assert calls == 2


async def test_arxiv_persistent_429_raises_instead_of_returning_empty(fake_time):
    starts: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_time.now)
        return httpx.Response(429, text="slow down")

    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        await _service(handler)._search_arxiv("phoneme dataset", 10)

    assert excinfo.value.response.status_code == 429
    assert len(starts) == academic_search._ARXIV_MAX_ATTEMPTS == 3
    assert all(b - a >= 3.0 for a, b in zip(starts, starts[1:]))


async def test_arxiv_persistent_timeout_raises(fake_time):
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(httpx.ReadTimeout):
        await _service(handler)._search_arxiv("phoneme dataset", 10)


async def test_arxiv_persistent_failure_lands_in_failed_sources(fake_time, monkeypatch):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            return httpx.Response(503, text="busy")
        raise AssertionError(f"unexpected host {request.url.host}")

    service = _service(handler)

    async def no_results(*_args, **_kwargs):
        return []

    monkeypatch.setattr(service, "_search_openalex_with_retry", no_results)
    monkeypatch.setattr(service, "_search_semantic_scholar", no_results)
    monkeypatch.setattr(service.settings, "web_discovery_metadata_enabled", False)

    papers, _warnings, health = await service.search_metadata_all_sources("phoneme dataset", 10)

    assert papers == []
    assert "arxiv" in health["failed_sources"]
    assert "arxiv" not in health["successful_sources"]


async def test_arxiv_honours_retry_after_header(fake_time):
    starts: list[float] = []
    responses = [
        httpx.Response(429, headers={"Retry-After": "12"}, text="slow down"),
        httpx.Response(200, text=_ONE_ENTRY_FEED),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        starts.append(fake_time.now)
        return responses.pop(0)

    papers = await _service(handler)._search_arxiv("phoneme dataset", 10)

    assert len(papers) == 1
    assert starts[1] - starts[0] == pytest.approx(12.0)


async def test_arxiv_non_retryable_status_raises_immediately(fake_time):
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="bad query")

    with pytest.raises(httpx.HTTPStatusError):
        await _service(handler)._search_arxiv("phoneme dataset", 10)
    assert calls == 1


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("phoneme dataset classification", "all:phoneme+AND+all:dataset+AND+all:classification"),
        ("The phoneme and the dataset", "all:phoneme+AND+all:dataset"),
        ("Kernel SVM vs nearest-centroid", "all:kernel+AND+all:svm+AND+all:%22nearest+centroid%22"),
        ("phoneme  PHONEME\tphoneme", "all:phoneme"),
        ("C++ & R: (phoneme) 'openml'?", "all:c+AND+all:r+AND+all:phoneme"),
    ],
)
def test_arxiv_search_query_examples(query, expected):
    assert _arxiv_search_query(query) == expected


def test_arxiv_search_query_rejects_stopword_only_query():
    with pytest.raises(ValueError):
        _arxiv_search_query("the of and vs")


def test_arxiv_search_query_on_live_phoneme_sub_queries():
    sub_queries = [
        "Phoneme dataset classification kernel methods performance",
        "Ensemble models vs nearest-centroid Phoneme dataset",
        "Non-linear decision boundaries Phoneme ELENA benchmark",
        "Comparative classification accuracy Phoneme dataset OpenML",
        "Kernel SVM vs nearest-centroid Phoneme classification",
    ]
    # Same strings as audit/screening_repair_live_vsw7x43s/01_search_input.json (audit/ is untracked).
    audit_input = Path(__file__).resolve().parents[2] / "audit/screening_repair_live_vsw7x43s/01_search_input.json"
    if audit_input.exists():
        assert json.loads(audit_input.read_text())["sub_queries"] == sub_queries
    built = {query: _arxiv_search_query(query) for query in sub_queries}
    assert built == {
        "Phoneme dataset classification kernel methods performance": (
            "all:phoneme+AND+all:dataset+AND+all:classification"
        ),
        "Ensemble models vs nearest-centroid Phoneme dataset": (
            "all:ensemble+AND+all:models+AND+all:%22nearest+centroid%22"
        ),
        "Non-linear decision boundaries Phoneme ELENA benchmark": (
            "all:%22non+linear%22+AND+all:decision+AND+all:boundaries"
        ),
        "Comparative classification accuracy Phoneme dataset OpenML": (
            "all:comparative+AND+all:classification+AND+all:accuracy"
        ),
        "Kernel SVM vs nearest-centroid Phoneme classification": (
            "all:kernel+AND+all:svm+AND+all:%22nearest+centroid%22"
        ),
    }
    # None of the old OR-style encoding survives; at most 3 ANDed clauses.
    assert all(" " not in q and q.count("+AND+") <= 2 for q in built.values())


def test_arxiv_query_terms_for_gold_title():
    assert _arxiv_query_terms(
        "Is margin all you need? An extensive empirical study of active learning on tabular data"
    ) == ["margin", "need", "extensive", "empirical", "study", "active", "learning", "tabular", "data"]


async def test_arxiv_request_url_and_zero_entries_sends_one_request(fake_time):
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert request.headers["Accept"] == "application/atom+xml, application/xml"
        return httpx.Response(200, text=_EMPTY_FEED)

    papers = await _service(handler)._search_arxiv("Phoneme dataset classification kernel methods", 80)

    assert papers == []  # a genuine zero-result feed, not a failure
    assert seen == [
        "https://export.arxiv.org/api/query?search_query=all:phoneme+AND+all:dataset+AND+all:classification"
        "&start=0&max_results=50",
    ]


def test_parse_arxiv_feed_normalizes_and_filters_entries():
    feed = _feed(
        _entry("2210.03822v2", "  Is margin\n  all you need?  ", authors=("Dmitrii Bauer", " ", "Anna Smith")),
        _entry("2101.00001v1", "Too short", abstract="short abstract"),
        _entry("2101.00002v1", "No authors", authors=()),
    )

    entry_count, papers = _parse_arxiv_feed(feed)

    assert entry_count == 3
    assert papers == [
        {
            "paper_id": "arxiv:2210.03822",
            "title": "Is margin all you need?",
            "authors": ["Dmitrii Bauer", "Anna Smith"],
            "year": 2022,
            "doi": "10.48550/arXiv.2210.03822",
            "url": "https://arxiv.org/abs/2210.03822v2",
            "abstract": " ".join(_ABSTRACT.split()),
            "cited_by_count": 0,
            "is_open_access": True,
            "source": "arxiv",
            "pdf_url": "https://arxiv.org/pdf/2210.03822v2.pdf",
            "publication_date": "2022-10-07",
        }
    ]
