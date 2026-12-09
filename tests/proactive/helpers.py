# tests/proactive/helpers.py
# 全 mock 测试夹具与双保险熔断守卫（Fail-Fast Guard）：
# 任何测试若意外尝试真实 HTTP（LLM）或真实 QQ 发送，立即抛 RuntimeError 熔断。
# 注：不使用 tests/proactive/conftest.py 命名，避免覆盖顶层 tests/conftest.py。

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

SHANGHAI_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


class FakeClock:
    """可控时钟，支持冻结与推进时间（Asia/Shanghai）。"""

    def __init__(self, dt: datetime | None = None):
        if dt is None:
            dt = datetime(2026, 12, 9, 19, 30, 0, tzinfo=SHANGHAI_TZ)
        elif dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI_TZ)
        self._now = dt

    def now(self) -> datetime:
        return self._now

    def timestamp(self) -> float:
        return self._now.timestamp()

    def advance(self, **kwargs) -> datetime:
        self._now = self._now + timedelta(**kwargs)
        return self._now

    def set(self, dt: datetime) -> None:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI_TZ)
        self._now = dt


class MockModelClient:
    """全 mock 模型客户端，记录全部入参与调用次数，绝不联网。"""

    def __init__(self, responses=None, default_usage=None, default_cost=0.0005):
        self._responses = list(responses or [])
        self._default_usage = default_usage or {
            "prompt_tokens": 500,
            "completion_tokens": 120,
            "total_tokens": 620,
        }
        self._default_cost = default_cost
        self.calls = []

    def complete(self, *, messages, model, max_tokens=500, purpose="主动消息判断", caller=""):
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "max_tokens": max_tokens,
                "purpose": purpose,
                "caller": caller,
            }
        )
        if not self._responses:
            return {
                "text": '{"action": "silent", "topic": "", "reason": "当前无特别需要打扰的事由"}',
                "usage": dict(self._default_usage),
                "cost_usd": self._default_cost,
                "model": model,
            }
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(messages=messages, model=model, max_tokens=max_tokens)
        result = dict(item)
        result.setdefault("usage", dict(self._default_usage))
        result.setdefault("cost_usd", self._default_cost)
        result.setdefault("model", model)
        return result


class MockQQChannel:
    """全 mock QQ 发送通道，支持配置前 N 次失败以测重试，绝不发真消息。"""

    def __init__(self, fail_times=0, error_message="QQ gateway timeout"):
        self._fail_remaining = fail_times
        self._error_message = error_message
        self.sent = []
        self.attempts = 0

    def send_text(self, recipient_id: str, text: str):
        self.attempts += 1
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise RuntimeError(self._error_message)
        self.sent.append({"recipient_id": recipient_id, "text": text})
        return {"ok": True, "recipient_id": recipient_id}


@pytest.fixture(autouse=True)
def _block_real_network_and_qq(monkeypatch, tmp_path):
    """全局熔断守卫：测试期间禁止任何真实 HTTP POST 或真实 QQ 发送。"""
    import requests
    from channels.qq.adapter import QQDoor

    def _forbid_http(*args, **kwargs):
        raise RuntimeError("Forbidden real LLM/HTTP call in test")

    def _forbid_qq_send(*args, **kwargs):
        raise RuntimeError("Forbidden real QQ send in test")

    monkeypatch.setattr(requests, "post", _forbid_http)
    monkeypatch.setattr(requests, "get", _forbid_http)
    monkeypatch.setattr(QQDoor, "send", _forbid_qq_send)
    # 隔离持久账本路径，绝不污染真实 logs/llm_calls.jsonl
    monkeypatch.setenv("SHIER_LLM_CALLS_PATH", str(tmp_path / "llm_calls.jsonl"))


@pytest.fixture()
def proactive_dir(tmp_path) -> Path:
    d = tmp_path / "data" / "proactive"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture()
def ledger_path(tmp_path) -> Path:
    return tmp_path / "llm_calls.jsonl"
