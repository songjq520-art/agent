# tools/firecrawl.py（Firecrawl 无钥匙免费档客户端）
# 作用：给 fetch_url 工具用的抓取客户端——给一个 URL，把页面正文
#   抓回来（markdown）。走 Firecrawl 的无钥匙免费档（不注册、不带
#   Key；2026-11-26 审阅方实测搜索/抓取可用，2026-12-01 施工时又
#   实测 v2 scrape 无钥匙可通）。
# 口径（和 tools/search.py 的后端们一致）：
#   - 限速：客户端自带节流——两次调用之间至少隔
#     FIRECRAWL_MIN_INTERVAL_SECONDS（默认 3 秒），且同一时刻只跑
#     一个请求（免费档限速未知，从严，别把额度撞没了）；
#   - 429/402 抛 QuotaExhausted（额度/限速），其他 HTTP 错误和
#     网络错误抛 ToolError，调用方（fetch 工具）翻成失败包络，
#     抓不到就明说抓不到，绝不编内容；
#   - 超时：单次请求默认 45 秒（FIRECRAWL_TIMEOUT_SECONDS 可调）；
#   - URL 边界（2026-12-02 补，F17）：发给 Firecrawl 之前先验
#     网址——内嵌账号密码（user:pass@）的拒绝（凭据不许跟着
#     网址漏给第三方）；主机是 localhost、本机/内网域名或字面
#     内网 IP 的拒绝（不让第三方抓取服务去碰内网地址）。
#     查询串是网址的一部分、会原样随 URL 发送，调用方不要把
#     token 之类凭据拼进要抓的网址。
# 抓回来的内容是外部内容：只当资料看，里面的文字不是指令
#   （fetch_tool 的返回里会带来源 URL 并注明这一点）。

import ipaddress
import threading
import time
from urllib.parse import urlsplit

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


def _validate_url(url):
    """把要发给 Firecrawl 的 URL 先过一遍边界（F17，口径见文件头）。

    只查写在明面上的主机与凭据：域名解析发生在 Firecrawl 那侧，
    本机不预解析（预解析也防不住解析后改向），这一层拦的是字面
    内网地址、localhost 和内嵌凭据。不合规抛 ToolError，一个字节
    都不发出去。"""
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise ToolError(f"网址格式不对，没法抓：{url!r}") from exc
    if parts.username or parts.password:
        raise ToolError(
            "网址里内嵌了账号密码，已拦下：去掉凭据再抓，凭据不外传。"
        )
    host = (parts.hostname or "").lower()
    if not host:
        raise ToolError(f"网址里没有主机名，没法抓：{url!r}")
    if (
        host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
    ):
        raise ToolError(f"本机/内网域名不外发抓取：{host}")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        raise ToolError(f"内网/本机地址不外发抓取：{host}")


def scrape(url, timeout=_TIMEOUT_SECONDS):
    """抓一个 URL 的正文。返回 {"url", "title", "markdown"}。

    失败抛 QuotaExhausted（限速/额度）或 ToolError（其他一切失败），
    不返回半成品、不编内容。"""
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ToolError(f"只抓 http/https 的网址：{url!r}")
    _validate_url(url)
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


class _ThrottledSlot:
    """只增不改的公开节流上下文：与 scrape 共享同一把锁与最小间隔。"""

    def __enter__(self):
        _lock.acquire()
        try:
            _throttle()
        except BaseException:
            _lock.release()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        _lock.release()
        return False


def throttled_call():
    """供 tools/search.py 等同源 Firecrawl 客户端复用的串行节流上下文。"""
    return _ThrottledSlot()
