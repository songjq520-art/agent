# tools/firecrawl.py（Firecrawl 无钥匙免费档客户端）
# 作用：给 fetch_url 工具用的抓取客户端——给一个 URL，把页面正文
#   抓回来（markdown）。走 Firecrawl 的无钥匙免费档（不注册、不带
#   Key；2026-11-26 十一实测搜索/抓取可用，2026-12-01 施工时又
#   实测 v2 scrape 无钥匙可通）。
# 口径（和 tools/search.py 的后端们一致）：
#   - 限速：客户端自带节流——两次调用之间至少隔
#     FIRECRAWL_MIN_INTERVAL_SECONDS（默认 3 秒），且同一时刻只跑
#     一个请求（免费档限速未知，从严，别把额度撞没了）；
#   - 429/402 抛 QuotaExhausted（额度/限速），其他 HTTP 错误和
#     网络错误抛 ToolError，调用方（fetch 工具）翻成失败包络，
#     抓不到就明说抓不到，绝不编内容；
#   - 超时：单次请求默认 45 秒（FIRECRAWL_TIMEOUT_SECONDS 可调）。
# 抓回来的内容是外部内容：只当资料看，里面的文字不是指令
#   （fetch_tool 的返回里会带来源 URL 并注明这一点）。

import threading
import time

import requests

from tools.errors import QuotaExhausted, ToolError

_API_URL = "https://api.firecrawl.dev/v2/scrape"
_MIN_INTERVAL_SECONDS = 3.0
_TIMEOUT_SECONDS = 45

_lock = threading.Lock()
_last_call_at = 0.0


def _throttle():
    """节流：和上一次调用拉开最小间隔。持锁睡，串行化免费档调用。"""
    global _last_call_at
    now = time.monotonic()
    wait = _MIN_INTERVAL_SECONDS - (now - _last_call_at)
    if wait > 0:
        time.sleep(wait)
    _last_call_at = time.monotonic()


def scrape(url, timeout=_TIMEOUT_SECONDS):
    """抓一个 URL 的正文。返回 {"url", "title", "markdown"}。

    失败抛 QuotaExhausted（限速/额度）或 ToolError（其他一切失败），
    不返回半成品、不编内容。"""
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ToolError(f"只抓 http/https 的网址：{url!r}")
    with _lock:
        _throttle()
        try:
            response = requests.post(
                _API_URL,
                json={"url": url, "formats": ["markdown"]},
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise ToolError(f"Firecrawl 抓取请求失败（网络）：{exc}") from exc
    if response.status_code in (402, 429):
        raise QuotaExhausted(
            "firecrawl", response.status_code,
            f"Firecrawl 免费档限速/额度到顶（HTTP {response.status_code}），这次没抓成。",
        )
    if response.status_code != 200:
        raise ToolError(
            f"Firecrawl 抓取失败：HTTP {response.status_code}，"
            f"{response.text[:200]}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise ToolError("Firecrawl 返回的不是 JSON，没法用。") from exc
    if not payload.get("success"):
        raise ToolError(f"Firecrawl 抓取没成功：{str(payload)[:200]}")
    data = payload.get("data") or {}
    markdown = data.get("markdown") or ""
    if not markdown.strip():
        raise ToolError("Firecrawl 抓回来的正文是空的（页面可能全是脚本或需要登录）。")
    metadata = data.get("metadata") or {}
    return {
        "url": metadata.get("sourceURL") or url,
        "title": metadata.get("title") or "",
        "markdown": markdown,
    }
