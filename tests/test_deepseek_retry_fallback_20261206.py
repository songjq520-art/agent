# tests/test_deepseek_retry_fallback_20261206.py（A+B 第 5 包·杂项 1）
# 聊天路重试＋降级兜底：providers/deepseek.py 以前 requests.post 无重试、
# 无降级，网络抖一下就直接抛 RuntimeError。这组测试钉住新行为：
#   - 网络异常 / 5xx 有限重试（1 次首发 + 2 次重试），4xx 不重试；
#   - 满血（deepseek-v4-pro）重试耗尽后自动降 flash 再试一轮；
#   - 都失败才抛 ProviderUnavailableError（RuntimeError 子类），
#     错误信息能区分「服务商不可用」；
#   - 记账只记真正成功的那一笔，模型按实际用的记，不重复不漏记。
# 全部用假 post 计数，不联网。

from unittest.mock import Mock, patch

import pytest
import requests

import providers.deepseek as deepseek_mod
from providers.deepseek import DeepSeekProvider, ProviderUnavailableError


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """退避在测试里归零，别让用例真睡。"""
    monkeypatch.setattr(deepseek_mod, "_RETRY_BACKOFF_SECONDS", 0.0)


def _ok_response(text="你好"):
    resp = Mock()
    resp.json.return_value = {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    resp.raise_for_status.return_value = None
    return resp


def _http_error(status):
    resp = Mock()
    resp.status_code = status
    return requests.HTTPError(f"{status} 错误", response=resp)


def test_chat_retries_on_connection_error_then_succeeds():
    """网络异常重试：第 3 次成功就返回，post 一共调 3 次。"""
    provider = DeepSeekProvider(api_key="sk-test")
    with patch(
        "providers.deepseek.requests.post",
        side_effect=[
            requests.ConnectionError("连不上"),
            requests.ConnectionError("连不上"),
            _ok_response(),
        ],
    ) as mock_post:
        result = provider.chat("你好")
    assert result["text"] == "你好"
    assert mock_post.call_count == 3


def test_chat_retries_on_5xx_then_succeeds():
    """5xx 重试：前两次 503，第三次成功。"""
    provider = DeepSeekProvider(api_key="sk-test")
    bad = Mock()
    bad.raise_for_status.side_effect = _http_error(503)
    with patch(
        "providers.deepseek.requests.post",
        side_effect=[bad, bad, _ok_response()],
    ) as mock_post:
        result = provider.chat("你好")
    assert result["text"] == "你好"
    assert mock_post.call_count == 3


def test_chat_does_not_retry_on_4xx():
    """4xx 不重试：400 直接抛普通 RuntimeError，post 只调 1 次。"""
    provider = DeepSeekProvider(api_key="sk-test")
    bad = Mock()
    bad.raise_for_status.side_effect = _http_error(400)
    with patch("providers.deepseek.requests.post", return_value=bad) as mock_post:
        with pytest.raises(RuntimeError) as excinfo:
            provider.chat("你好")
    assert not isinstance(excinfo.value, ProviderUnavailableError)
    assert mock_post.call_count == 1


def test_chat_unavailable_after_retries_exhausted():
    """flash 本身重试耗尽：抛 ProviderUnavailableError，信息带「服务商不可用」。"""
    provider = DeepSeekProvider(api_key="sk-test")  # 默认 flash
    with patch(
        "providers.deepseek.requests.post",
        side_effect=requests.ConnectionError("连不上"),
    ) as mock_post:
        with pytest.raises(ProviderUnavailableError, match="服务商不可用"):
            provider.chat("你好")
    # 1 次首发 + 2 次重试，不再多打。
    assert mock_post.call_count == 3


def test_chat_pro_falls_back_to_flash_and_accounts_flash_once():
    """满血重试耗尽 → 降 flash 再试一轮；记账只记成功的 flash 那一笔。"""
    provider = DeepSeekProvider(api_key="sk-test", model="deepseek-v4-pro")
    recorded = []
    with patch(
        "providers.deepseek.requests.post",
        side_effect=[
            requests.ConnectionError("连不上"),
            requests.ConnectionError("连不上"),
            requests.ConnectionError("连不上"),
            _ok_response("降级回答"),
        ],
    ) as mock_post, patch(
        "providers.deepseek.accounting.record_call",
        side_effect=lambda **kw: recorded.append(kw),
    ):
        result = provider.chat("难问题")
    assert result["text"] == "降级回答"
    assert result["model"] == "deepseek-flash"
    models_sent = [c.kwargs["json"]["model"] for c in mock_post.call_args_list]
    assert models_sent == ["deepseek-v4-pro"] * 3 + ["deepseek-flash"]
    # 记账：只有最终成功的一笔，模型记实际用的 flash。
    assert len(recorded) == 1
    assert recorded[0]["model"] == "deepseek-flash"


def test_chat_pro_and_flash_both_down_raise_unavailable():
    """满血和 flash 都打不通：抛 ProviderUnavailableError，总尝试 3+3 次。"""
    provider = DeepSeekProvider(api_key="sk-test", model="deepseek-v4-pro")
    with patch(
        "providers.deepseek.requests.post",
        side_effect=requests.ConnectionError("连不上"),
    ) as mock_post:
        with pytest.raises(ProviderUnavailableError, match="服务商不可用"):
            provider.chat("难问题")
    assert mock_post.call_count == 6


def test_chat_with_tools_retries_once_then_succeeds():
    """工具路同样有重试：第一次断、第二次成功，工具调用原样返回。"""
    provider = DeepSeekProvider(api_key="sk-test")
    ok = Mock()
    ok.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    ok.raise_for_status.return_value = None
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
    with patch(
        "providers.deepseek.requests.post",
        side_effect=[requests.Timeout("超时"), ok],
    ) as mock_post:
        result = provider.chat_with_tools(
            [{"role": "user", "content": "测一下"}], tools
        )
    assert mock_post.call_count == 2
    assert result["tool_calls"][0]["function"]["name"] == "ping"
