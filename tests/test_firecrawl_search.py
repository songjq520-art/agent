# tests/test_firecrawl_search.py（FirecrawlSearchProvider 单元测试，全 mock、零真调用）
# 覆盖：
#   1. 正常响应（data.web 与 data 列表两种形态）经 _normalize_results 归一化、无 Key 无隐私载荷；
#   2. 空结果返回 no_results；
#   3. 429 / 402 抛 QuotaExhausted 并写错误日志；
#   4. 网络错误 / 超时 / HTTP 500 / 非法 JSON / success=False 抛 ToolError 并写错误日志；
#   5. 复用 tools/firecrawl.py 同源串行节流锁与 _throttle；
#   6. 成功/失败调用记账日志（provider、时间、查询词、条数、耗时、错误原因，无凭据）；
#   7. SearchService 第 4 顺位调度：前三家任意一家有结果时绝不触发 Firecrawl；
#      前三家均失败/为空/不可用时才触发 Firecrawl；
#   8. 静默降级：Firecrawl 挂了（429/网络错/意外异常）不崩 SearchService，
#      mock 掉 Firecrawl 后其他后端照常返回结果。

import logging

import pytest
import requests

from tools import firecrawl
from tools.errors import QuotaExhausted, ToolError
from tools.search import (
    FirecrawlSearchProvider,
    SearchOutcome,
    SearchResult,
    SearchService,
    _domain_of,
)


class FakeResponse:
    """requests.Response 的最小替身。"""

    def __init__(self, status_code=200, json_data=None, text="", headers=None):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._json_data is None:
            raise ValueError("no json")
        return self._json_data


class FakeSession:
    """requests.Session 的替身：记录每次 POST 调用并按 handler 响应。"""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, "kwargs": kwargs})
        return self.handler(url, kwargs)


class FakeProvider:
    """可注入的假搜索后端：按剧本返回结果或抛错。"""

    def __init__(self, name, script, available=True, unavailable_reason=None):
        self.name = name
        self._script = list(script)
        self.calls = []
        self._available = available
        self._unavailable_reason = unavailable_reason

    @property
    def available(self):
        return self._available

    @property
    def unavailable_reason(self):
        return self._unavailable_reason

    def search(self, query, max_results=5):
        self.calls.append(query)
        if not self._script:
            return SearchOutcome(query=query, provider=self.name, status="no_results")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok_outcome(query, provider, urls):
    return SearchOutcome(
        query=query,
        provider=provider,
        status="ok",
        results=[
            SearchResult(title=f"t{i}", url=url, snippet=f"s{i}")
            for i, url in enumerate(urls)
        ],
    )


@pytest.fixture(autouse=True)
def _no_sleep_in_throttle(monkeypatch):
    """单测离线零等待：将 firecrawl 节流间隔置 0，并隔离环境变量避免污染无 Key 用例。"""
    monkeypatch.setattr(firecrawl, "_MIN_INTERVAL_SECONDS", 0)
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)


# ---------- 1. 正常响应归一化与无 Key / 无隐私请求体 ----------


def test_firecrawl_search_normal_response_data_web_normalized():
    garbled = "中文标题".encode("utf-8").decode("latin-1")
    payload = {
        "success": True,
        "data": {
            "web": [
                {
                    "title": garbled,
                    "url": "https://docs.python.org/3/library/logging.html",
                    "description": "Python logging module documentation.",
                    "publishedDate": "2026-12-01",
                },
                {
                    "title": "Firecrawl v2 Docs",
                    "url": "https://docs.firecrawl.dev/api-reference/endpoint/search",
                    "description": "Search the web via v2 search.",
                    "markdown": "Full content paragraph 2026-12-02 with 123.45 points.",
                    "metadata": {"publishedTime": "2026-12-02T08:00:00Z"},
                },
                {
                    # 没有 url 的脏条目应被 _normalize_results 丢弃
                    "title": "No URL Item",
                    "description": "should be dropped",
                },
            ]
        },
    }
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(session=session)
    assert provider.available is True
    assert provider.unavailable_reason is None

    outcome = provider.search("python logging", max_results=5)
    assert outcome.status == "ok"
    assert outcome.provider == "firecrawl"
    assert outcome.query == "python logging"
    assert outcome.fetched_at
    assert len(outcome.results) == 2

    first, second = outcome.results
    assert first.title == "中文标题"
    assert first.url == "https://docs.python.org/3/library/logging.html"
    assert _domain_of(first.url) == "docs.python.org"
    assert first.snippet == "Python logging module documentation."
    assert first.published_at == "2026-12-01"
    assert first.extract  # 前 3 条经 _normalize_results 生成 extract

    assert second.title == "Firecrawl v2 Docs"
    assert second.url == "https://docs.firecrawl.dev/api-reference/endpoint/search"
    assert second.published_at == "2026-12-02T08:00:00Z"
    assert "123.45" in second.extract

    # 请求契约：v2/search、无 Key（无 Authorization 头）、只带 query 与 limit（无隐私字段）
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://api.firecrawl.dev/v2/search"
    headers = call["kwargs"].get("headers") or {}
    assert all(k.lower() != "authorization" for k in headers)
    body = call["kwargs"]["json"]
    assert set(body.keys()) == {"query", "limit"}
    assert body["query"] == "python logging"
    assert body["limit"] == 5


def test_firecrawl_search_normal_response_data_list_and_limit():
    payload = {
        "success": True,
        "data": [
            {"title": "R1", "url": "https://a.example.com/1", "description": "desc 1", "date": "2026-12-05"},
            {"title": "R2", "url": "https://b.example.com/2", "description": "desc 2"},
        ],
    }
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(session=session)
    outcome = provider.search("example query", max_results=1)
    assert outcome.status == "ok"
    assert len(outcome.results) == 1
    assert outcome.results[0].url == "https://a.example.com/1"
    assert outcome.results[0].published_at == "2026-12-05"
    assert session.calls[0]["kwargs"]["json"]["limit"] == 1


# ---------- 2. 空结果 ----------


@pytest.mark.parametrize(
    "payload",
    [
        {"success": True, "data": {"web": []}},
        {"success": True, "data": []},
        {"success": True, "data": {}},
    ],
)
def test_firecrawl_search_empty_results(payload):
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(session=session)
    outcome = provider.search("不存在的查询词")
    assert outcome.status == "no_results"
    assert outcome.provider == "firecrawl"
    assert outcome.results == []


# ---------- 3. 429 / 402 QuotaExhausted 与日志 ----------


@pytest.mark.parametrize("status_code", [429, 402])
def test_firecrawl_search_quota_exhausted_and_logs(status_code, caplog):
    session = FakeSession(
        lambda url, kw: FakeResponse(status_code, {"error": "rate limit"})
    )
    provider = FirecrawlSearchProvider(session=session)
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        with pytest.raises(QuotaExhausted) as exc:
            provider.search("rate limit test")
    assert exc.value.provider == "firecrawl"
    assert exc.value.status == status_code
    assert any(
        "provider=firecrawl" in rec.message and "QuotaExhausted" in rec.message
        for rec in caplog.records
    )


# ---------- 4. 网络错误 / 超时 / HTTP 500 / 非法 JSON / success=False ----------


def test_firecrawl_search_network_timeout_http_and_bad_json_raise_and_log(caplog):
    def _timeout(url, kw):
        raise requests.Timeout("connect timed out")

    def _conn_err(url, kw):
        raise requests.ConnectionError("dns failed")

    cases = [
        FakeSession(_timeout),
        FakeSession(_conn_err),
        FakeSession(lambda url, kw: FakeResponse(500, {"error": "server boom"})),
        FakeSession(lambda url, kw: FakeResponse(200, None, text="not-json")),
        FakeSession(lambda url, kw: FakeResponse(200, {"success": False, "error": "blocked"})),
    ]
    for session in cases:
        caplog.clear()
        provider = FirecrawlSearchProvider(session=session)
        with caplog.at_level(logging.WARNING, logger="tools.search"):
            with pytest.raises(ToolError):
                provider.search("fault test")
        assert any(
            "provider=firecrawl" in rec.message and "ToolError" in rec.message
            for rec in caplog.records
        )


def test_firecrawl_search_empty_query_rejected():
    session = FakeSession(lambda url, kw: FakeResponse(200, {"success": True, "data": []}))
    provider = FirecrawlSearchProvider(session=session)
    with pytest.raises(ToolError):
        provider.search("   ")
    assert session.calls == []


# ---------- 5. 节流复用验证（走 tools/firecrawl.py 同一把锁与 _throttle） ----------


def test_firecrawl_search_reuses_firecrawl_lock_and_throttle(monkeypatch):
    events = []
    orig_throttle = firecrawl._throttle

    def _spy_throttle():
        # _throttle 必须在持有 firecrawl._lock 期间被调用（与 scrape 口径一致）
        assert firecrawl._lock.locked() is True
        events.append("throttle")
        orig_throttle()

    monkeypatch.setattr(firecrawl, "_throttle", _spy_throttle)

    def _handler(url, kw):
        assert firecrawl._lock.locked() is True
        events.append("post")
        return FakeResponse(
            200,
            {"success": True, "data": {"web": [{"title": "T", "url": "https://x.com", "description": "d"}]}},
        )

    provider = FirecrawlSearchProvider(session=FakeSession(_handler))
    outcome = provider.search("throttle check")
    assert outcome.status == "ok"
    assert events == ["throttle", "post"]
    # 调用结束后锁必须释放，不阻塞后续 scrape/search
    assert firecrawl._lock.locked() is False


# ---------- 6. 日志字段与无凭据校验 ----------


def test_firecrawl_search_logs_metrics_without_secrets(caplog):
    session = FakeSession(
        lambda url, kw: FakeResponse(
            200,
            {
                "success": True,
                "data": {"web": [{"title": "A", "url": "https://a.com/1", "description": "d"}]},
            },
        )
    )
    provider = FirecrawlSearchProvider(session=session)
    with caplog.at_level(logging.INFO, logger="tools.search"):
        provider.search("open public query")
    info_msgs = [rec.message for rec in caplog.records if rec.levelno == logging.INFO]
    assert info_msgs
    msg = info_msgs[-1]
    assert "provider=firecrawl" in msg
    assert "time=" in msg
    assert "open public query" in msg
    assert "results=1" in msg
    assert "elapsed_ms=" in msg
    assert "Bearer" not in msg and "api_key" not in msg.lower()


# ---------- 7. SearchService 调度：严格第 4 顺位 ----------


@pytest.mark.parametrize("kind", ["normal", "structured"])
def test_scheduler_never_calls_firecrawl_when_anysearch_succeeds(kind):
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", [_ok_outcome("q", "anysearch", ["https://a.com/1"])]),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    outcome = service.search("q", kind=kind)
    assert outcome.status == "ok"
    assert outcome.provider == "anysearch"
    assert fc.calls == []


def test_scheduler_never_calls_firecrawl_when_tavily_succeeds():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", [ToolError("anysearch down")]),
        tavily=FakeProvider("tavily", [_ok_outcome("q", "tavily", ["https://t.com/1"])]),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    outcome = service.search("q")
    assert outcome.status == "ok"
    assert outcome.provider == "tavily"
    assert fc.calls == []


def test_scheduler_never_calls_firecrawl_when_parallel_succeeds():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", [ToolError("anysearch down")]),
        tavily=FakeProvider("tavily", [], available=False, unavailable_reason="未配置 TAVILY_API_KEY"),
        parallel=FakeProvider("parallel", [_ok_outcome("q", "parallel", ["https://p.com/1"])]),
        firecrawl=fc,
    )
    outcome = service.search("q")
    assert outcome.status == "ok"
    assert outcome.provider == "parallel"
    assert fc.calls == []


def test_scheduler_triggers_firecrawl_fourth_when_first_three_fail():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", [QuotaExhausted("anysearch", 402, "quota")]),
        tavily=FakeProvider("tavily", [ToolError("tavily down")]),
        parallel=FakeProvider("parallel", [QuotaExhausted("parallel", 429, "limit")]),
        firecrawl=fc,
    )
    outcome = service.search("q")
    assert outcome.status == "ok"
    assert outcome.provider == "firecrawl"
    assert fc.calls == ["q"]
    assert [a["provider"] for a in outcome.attempts] == [
        "anysearch",
        "tavily",
        "parallel",
        "firecrawl",
    ]
    assert outcome.attempts[-1]["status"] == "ok"


def test_scheduler_triggers_firecrawl_fourth_when_first_three_empty():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", []),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    outcome = service.search("q")
    assert outcome.status == "ok"
    assert outcome.provider == "firecrawl"
    assert fc.calls == ["q"]


# ---------- 8. 静默降级与降级演示 ----------


@pytest.mark.parametrize(
    "exc",
    [
        QuotaExhausted("firecrawl", 429, "firecrawl 额度用完了（HTTP 429）"),
        ToolError("firecrawl 搜索请求失败：timeout"),
        RuntimeError("unexpected firecrawl error"),
    ],
)
def test_scheduler_silent_degrade_when_firecrawl_fails(exc, caplog):
    fc = FakeProvider("firecrawl", [exc])
    service = SearchService(
        anysearch=FakeProvider("anysearch", []),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        outcome = service.search("q")
    # 不抛错中断 SearchService，如实返回失败包络并记录 firecrawl 原因
    assert outcome.status == "failed"
    assert outcome.results == []
    fc_attempts = [a for a in outcome.attempts if a["provider"] == "firecrawl"]
    assert len(fc_attempts) == 1
    assert fc_attempts[0]["status"] == "failed"
    assert fc_attempts[0]["reason"]
    if isinstance(exc, RuntimeError):
        assert any(
            "provider=firecrawl" in rec.getMessage() and "RuntimeError" in rec.getMessage()
            for rec in caplog.records
        )


def test_degrade_demo_mock_firecrawl_broken_other_providers_still_return_results():
    """降级演示：mock 掉 Firecrawl 抛错时，SearchService 仍照常用其他后端正常出结果。"""
    broken_fc = FakeProvider(
        "firecrawl", [QuotaExhausted("firecrawl", 429, "rate limited")]
    )
    service = SearchService(
        anysearch=FakeProvider("anysearch", [ToolError("anysearch down")]),
        tavily=FakeProvider("tavily", [_ok_outcome("q", "tavily", ["https://t.com/1", "https://t.com/2"])]),
        parallel=FakeProvider("parallel", []),
        firecrawl=broken_fc,
    )
    outcome = service.search("q")
    assert outcome.status == "ok"
    assert outcome.provider == "tavily"
    assert len(outcome.results) == 2
    assert broken_fc.calls == []


def test_scheduler_force_provider_firecrawl():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    anysearch = FakeProvider("anysearch", [_ok_outcome("q", "anysearch", ["https://a.com/1"])])
    service = SearchService(
        anysearch=anysearch,
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    outcome = service.search("q", force_provider="firecrawl")
    assert outcome.status == "ok"
    assert outcome.provider == "firecrawl"
    assert anysearch.calls == []
    assert fc.calls == ["q"]


# ---------- 9. FIRECRAWL_API_KEY 鉴权头与不泄钥校验 ----------


def test_firecrawl_search_sends_bearer_header_when_env_key_set(monkeypatch, caplog):
    fake_key = "fc-fake-env-key-001"
    monkeypatch.setenv("FIRECRAWL_API_KEY", fake_key)
    payload = {
        "success": True,
        "data": {"web": [{"title": "T", "url": "https://docs.firecrawl.dev/1", "description": "d"}]},
    }
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(session=session)
    with caplog.at_level(logging.INFO, logger="tools.search"):
        outcome = provider.search("with key query", max_results=3)

    assert outcome.status == "ok"
    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["url"] == "https://api.firecrawl.dev/v2/search"
    headers = call["kwargs"]["headers"]
    assert headers == {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {fake_key}",
    }
    assert call["kwargs"]["json"] == {"query": "with key query", "limit": 3}
    assert fake_key not in caplog.text
    assert "Bearer" not in caplog.text


def test_firecrawl_search_explicit_api_key_overrides_env(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-fake-env-ignored")
    payload = {
        "success": True,
        "data": [{"title": "T", "url": "https://a.example.com/1", "description": "d"}],
    }
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(api_key="fc-fake-explicit-002", session=session)
    outcome = provider.search("explicit key query")

    assert outcome.status == "ok"
    headers = session.calls[0]["kwargs"]["headers"]
    assert headers["Authorization"] == "Bearer fc-fake-explicit-002"


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_firecrawl_search_omits_authorization_header_when_no_key(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    else:
        monkeypatch.setenv("FIRECRAWL_API_KEY", env_value)
    payload = {
        "success": True,
        "data": {"web": [{"title": "T", "url": "https://a.example.com/1", "description": "d"}]},
    }
    session = FakeSession(lambda url, kw: FakeResponse(200, payload))
    provider = FirecrawlSearchProvider(session=session)
    outcome = provider.search("keyless query")

    assert outcome.status == "ok"
    headers = session.calls[0]["kwargs"]["headers"]
    assert headers == {"Content-Type": "application/json"}
    assert all(k.lower() != "authorization" for k in headers)


@pytest.mark.parametrize(
    "case_name,expected_exc",
    [
        ("http_403", ToolError),
        ("http_500", ToolError),
        ("http_429", QuotaExhausted),
        ("network_error", ToolError),
        ("network_error_echoes_key", ToolError),
        ("success_false_echoes_key", ToolError),
    ],
)
def test_firecrawl_search_error_paths_never_leak_api_key(monkeypatch, caplog, case_name, expected_exc):
    fake_key = "fc-fake-secret-do-not-leak-999"
    monkeypatch.setenv("FIRECRAWL_API_KEY", fake_key)

    def _handler(url, kw):
        if case_name == "http_403":
            return FakeResponse(403, {"error": f"forbidden for {fake_key}"})
        if case_name == "http_500":
            return FakeResponse(500, {"error": "internal server error"})
        if case_name == "http_429":
            return FakeResponse(429, {"error": "rate limit"})
        if case_name == "network_error":
            raise requests.ConnectionError("proxy connection refused")
        if case_name == "network_error_echoes_key":
            raise requests.ConnectionError(f"failed with Bearer {fake_key}")
        if case_name == "success_false_echoes_key":
            return FakeResponse(200, {"success": False, "error": f"invalid key {fake_key}"})
        raise AssertionError(f"unknown case: {case_name}")

    provider = FirecrawlSearchProvider(session=FakeSession(_handler))
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        with pytest.raises(expected_exc) as exc_info:
            provider.search("fault with key")

    err_text = exc_info.value.message if isinstance(exc_info.value, QuotaExhausted) else str(exc_info.value)
    assert fake_key not in err_text
    assert fake_key not in str(exc_info.value)
    assert caplog.records
    for rec in caplog.records:
        assert fake_key not in rec.getMessage()
        assert "Bearer" not in rec.getMessage()


def test_scheduler_firecrawl_error_with_key_never_leaks_in_outcome_or_logs(monkeypatch, caplog):
    fake_key = "fc-fake-scheduler-secret-888"
    monkeypatch.setenv("FIRECRAWL_API_KEY", fake_key)
    fc_provider = FirecrawlSearchProvider(
        session=FakeSession(lambda url, kw: FakeResponse(403, {"error": "forbidden"}))
    )
    service = SearchService(
        anysearch=FakeProvider("anysearch", []),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc_provider,
    )
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        outcome = service.search("q")

    assert outcome.status == "failed"
    assert fake_key not in (outcome.error or "")
    assert fake_key not in str(outcome.attempts)
    assert fake_key not in caplog.text


# ---------- 10. 自审补强：异常边界、锁释放、共享节流、畸形载荷与交叉验证 ----------


@pytest.mark.parametrize("failing_provider", ["anysearch", "tavily", "parallel"])
def test_scheduler_does_not_swallow_unexpected_exception_from_first_three(failing_provider):
    """第 4 顺位的非预期异常吞咽仅限 firecrawl，前三家抛非预期异常必须原样透出。"""
    providers = {
        "anysearch": FakeProvider("anysearch", []),
        "tavily": FakeProvider("tavily", []),
        "parallel": FakeProvider("parallel", []),
        "firecrawl": FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])]),
    }
    providers[failing_provider] = FakeProvider(
        failing_provider, [RuntimeError(f"{failing_provider} unexpected bug")]
    )
    service = SearchService(**providers)
    with pytest.raises(RuntimeError, match=f"{failing_provider} unexpected bug"):
        service.search("q")
    assert providers["firecrawl"].calls == []


def test_firecrawl_search_releases_lock_on_post_and_throttle_exceptions(monkeypatch):
    def _boom_post(url, kw):
        assert firecrawl._lock.locked() is True
        raise requests.Timeout("timed out inside lock")

    provider = FirecrawlSearchProvider(session=FakeSession(_boom_post))
    with pytest.raises(ToolError):
        provider.search("lock release post error")
    assert firecrawl._lock.locked() is False

    def _boom_throttle():
        assert firecrawl._lock.locked() is True
        raise RuntimeError("throttle interrupted")

    monkeypatch.setattr(firecrawl, "_throttle", _boom_throttle)
    with pytest.raises(RuntimeError, match="throttle interrupted"):
        provider.search("lock release throttle error")
    assert firecrawl._lock.locked() is False


def test_firecrawl_search_and_scrape_share_throttle_interval(monkeypatch):
    """验证 scrape 与 FirecrawlSearchProvider.search 共享同一 _last_call_at 节流窗口。"""
    clock = [100.0]
    sleeps = []

    def _fake_monotonic():
        return clock[0]

    def _fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(firecrawl, "_MIN_INTERVAL_SECONDS", 3.0)
    monkeypatch.setattr(firecrawl, "_last_call_at", 0.0)
    monkeypatch.setattr(firecrawl.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(firecrawl.time, "sleep", _fake_sleep)
    monkeypatch.setattr(
        firecrawl.requests,
        "post",
        lambda *a, **kw: FakeResponse(
            200,
            {"success": True, "data": {"markdown": "hello body", "metadata": {"title": "Doc"}}},
        ),
    )

    scraped = firecrawl.scrape("https://example.com/page")
    assert scraped["markdown"] == "hello body"
    assert sleeps == []

    # 1 秒后发起 search，应与 scrape 共享 _last_call_at，补睡 2.0 秒
    clock[0] += 1.0
    search_session = FakeSession(
        lambda url, kw: FakeResponse(
            200, {"success": True, "data": {"web": [{"title": "T", "url": "https://example.com/r"}]}}
        )
    )
    outcome = FirecrawlSearchProvider(session=search_session).search("shared throttle")
    assert outcome.status == "ok"
    assert sleeps == [pytest.approx(2.0)]
    assert firecrawl._lock.locked() is False


def test_firecrawl_search_malformed_and_variant_payloads():
    # 含 \xa0 尾字节的 UTF-8 双重编码乱码（"你" = E4 BD A0），确保不被误 strip 损坏
    mojibake_ni = "你好".encode("utf-8").decode("latin-1")
    payload = {
        "success": True,
        "data": {
            "web": [
                None,
                "not-a-dict",
                {"url": "   ", "title": "blank url"},
                {"url": 12345, "title": "non-str url"},
                {"url": "https://valid.example.com/1", "title": 999, "description": ["bad"]},
            ],
            "results": [
                {"link": "https://valid.example.com/2", "title": mojibake_ni, "text": "from results"},
            ],
            "news": [
                {"metadata": {"sourceURL": "https://valid.example.com/3", "title": "News Title"}, "snippet": "news"},
            ],
        },
    }
    provider = FirecrawlSearchProvider(session=FakeSession(lambda u, kw: FakeResponse(200, payload)))
    outcome = provider.search("variant payload", max_results=5)
    assert outcome.status == "ok"
    assert [r.url for r in outcome.results] == [
        "https://valid.example.com/1",
        "https://valid.example.com/2",
        "https://valid.example.com/3",
    ]
    assert outcome.results[0].title == "https://valid.example.com/1"
    assert outcome.results[1].title == "你好"
    assert outcome.results[2].title == "News Title"

    # 顶层 results 分支
    top_results = {"results": [{"url": "https://top.example.com/1", "title": "Top"}]}
    outcome_top = FirecrawlSearchProvider(
        session=FakeSession(lambda u, kw: FakeResponse(200, top_results))
    ).search("top results")
    assert outcome_top.status == "ok"
    assert outcome_top.results[0].url == "https://top.example.com/1"

    # 顶层为原始类型 / 非列表 data 均静默返回 no_results
    for weird in ({"success": True, "data": "oops"}, {"success": True, "data": {"web": "bad"}}, "raw-str", 42):
        weird_out = FirecrawlSearchProvider(
            session=FakeSession(lambda u, kw, w=weird: FakeResponse(200, w))
        ).search("weird payload")
        assert weird_out.status == "no_results"
        assert weird_out.results == []


def test_firecrawl_redacts_key_across_200_char_boundary_and_unexpected_exc(monkeypatch, caplog):
    fake_key = "fc-fake-boundary-secret-7777"
    monkeypatch.setenv("FIRECRAWL_API_KEY", fake_key)
    padded_payload = {"success": False, "detail": ("x" * 185) + fake_key + " tail"}
    provider = FirecrawlSearchProvider(
        session=FakeSession(lambda u, kw: FakeResponse(200, padded_payload))
    )
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        with pytest.raises(ToolError) as exc_info:
            provider.search("boundary redact")
    assert fake_key not in str(exc_info.value)
    assert "fc-fake-boundary" not in str(exc_info.value)
    assert fake_key not in caplog.text

    # SearchService 捕获 firecrawl 意外异常时同样脱敏
    caplog.clear()

    class _ExplodingFirecrawl(FirecrawlSearchProvider):
        def search(self, query, max_results=5):
            raise RuntimeError(f"unexpected boom with Bearer {self.api_key}")

    service = SearchService(
        anysearch=FakeProvider("anysearch", []),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=_ExplodingFirecrawl(api_key=fake_key),
    )
    with caplog.at_level(logging.WARNING, logger="tools.search"):
        outcome = service.search("q")
    assert outcome.status == "failed"
    assert fake_key not in (outcome.error or "")
    assert fake_key not in str(outcome.attempts)
    assert fake_key not in caplog.text
    assert "Bearer" not in caplog.text


def test_scheduler_cross_check_with_firecrawl_winner_is_safe():
    fc = FakeProvider("firecrawl", [_ok_outcome("q", "firecrawl", ["https://fc.com/1"])])
    service = SearchService(
        anysearch=FakeProvider("anysearch", []),
        tavily=FakeProvider("tavily", []),
        parallel=FakeProvider("parallel", []),
        firecrawl=fc,
    )
    outcome = service.search("q", cross_check=True)
    assert outcome.status == "ok"
    assert outcome.provider == "firecrawl"
    assert len(outcome.results) == 1
