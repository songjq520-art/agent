# tools/mcp/client.py（通用 MCP 客户端）
# 按公开 MCP 协议实现：JSON-RPC 2.0，initialize →
# notifications/initialized → tools/list / tools/call。
# 两种传输分两个类（不塞一个类里）：
#   - StdioTransport：子进程 stdin/stdout 逐行 JSON-RPC；
#     stderr 直接丢弃（混进 stdout 会污染协议流，服务器的日志
#     不该从协议通道里读）。请求串行（锁），逐行读到 id 对上的
#     响应为止，中间的通知跳过。子进程环境默认强制 UTF-8
#     （PYTHONIOENCODING/PYTHONUTF8）：客户端按 UTF-8 写管道，
#     Python 服务器在中文 Windows 上不强制就按 GBK 读 stdin，
#     中文参数会乱码；显式配置过的值不覆盖。
#   - HttpTransport：streamable HTTP，响应认纯 JSON 和 SSE
#     两种（解析办法沿用 tools/search.py 里 Parallel 客户端的
#     实测口径），带 Mcp-Session-Id 会话头。
# 客户端只管协议：发现工具、调工具、原样返回 result；结果怎么
# 映射成十二的工具包络是 bridge.py 的事。
# 服务器挂了/超时/协议出错一律抛 ToolError，调用方（bridge）
# 把它翻成“工具不可用”的明确失败，不拖垮主流程。

import json
import os
import subprocess
import threading

import requests

from tools.errors import ToolError

PROTOCOL_VERSION = "2025-03-26"
_CLIENT_INFO = {"name": "twelve-mcp-client", "version": "0.1.0"}


class StdioTransport:
    """stdio 传输：拉起子进程，逐行 JSON-RPC。"""

    def __init__(self, command, args, env, timeout=60):
        self._timeout = timeout
        full_env = dict(os.environ)
        full_env.update(env or {})
        # 默认给子进程强制 UTF-8（理由见文件头）；setdefault
        # 是“先到先得”：进程环境或服务器配置已显式给了值，
        # 就用显式值，不许默认覆盖。
        full_env.setdefault("PYTHONIOENCODING", "utf-8")
        full_env.setdefault("PYTHONUTF8", "1")
        try:
            self._proc = subprocess.Popen(
                [command, *(args or [])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=full_env,
            )
        except OSError as exc:
            raise ToolError(f"MCP 服务器进程拉不起来：{command}：{exc}") from exc
        self._lock = threading.RLock()
        self._next_id = 0

    def request(self, method, params=None):
        with self._lock:
            if self._proc.poll() is not None:
                raise ToolError("MCP 服务器进程已经退出。")
            self._next_id += 1
            request_id = self._next_id
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method,
                         "params": params or {}})
            while True:
                line = self._read_line()
                if line is None:
                    raise ToolError("MCP 服务器进程退出了，没等到响应。")
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # 不是 JSON 的一行（服务器杂音）跳过
                if not isinstance(message, dict) or message.get("id") != request_id:
                    continue  # 通知或别人的响应，跳过
                if "error" in message:
                    error = message["error"] or {}
                    raise ToolError(
                        f"MCP 服务器报错：{error.get('message', error)}"
                    )
                return message.get("result")

    def notify(self, method, params=None):
        with self._lock:
            try:
                self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})
            except ToolError:
                pass  # 通知发不出去不算失败

    def _write(self, payload):
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise ToolError(f"给 MCP 服务器写请求失败：{exc}") from exc

    def _read_line(self):
        # 同步逐行读：请求是串行的，读到对上 id 的响应就返回。
        # 超时靠上层工具网关的 timeout 兜底（子进程是守护对象，
        # 进程退出时 readline 自然返回空）。
        try:
            return self._proc.stdout.readline()
        except (OSError, ValueError):
            return None

    def close(self):
        proc = self._proc
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except OSError:
            pass


class HttpTransport:
    """streamable HTTP 传输：POST JSON-RPC，响应认 JSON / SSE。"""

    def __init__(self, url, env, timeout=60):
        self._url = url
        self._timeout = timeout
        self._session = requests.Session()
        self._session_id = None
        self._lock = threading.RLock()
        self._next_id = 0
        # env 在 HTTP 场景下只取 Authorization 一类头？第一版不
        # 从 env 拼头（防把密钥拼错地方），env 对 http 传输忽略，
        # 需要带令牌的服务器以后单独设计。

    def _headers(self):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    @staticmethod
    def _parse_sse_event(event_lines):
        parts = []
        for line in event_lines:
            if line.startswith("data:"):
                parts.append(line[5:].lstrip(" "))
            elif line.startswith(("event:", "id:", "retry:", ":")):
                continue
            else:
                parts.append(line)
        return "\n".join(parts)

    def _parse_response(self, response):
        content_type = response.headers.get("Content-Type", "") if response.headers else ""
        text = response.text or ""
        is_sse = (
            "text/event-stream" in content_type
            or "\ndata:" in text
            or text.startswith("data:")
        )
        if not is_sse:
            try:
                return response.json()
            except ValueError as exc:
                raise ToolError("MCP 服务器返回了无法解析的响应") from exc
        events = []
        current = []
        for line in text.splitlines():
            if line.strip() == "":
                if current:
                    events.append(current)
                    current = []
            else:
                current.append(line)
        if current:
            events.append(current)
        for event_lines in reversed(events):
            payload = self._parse_sse_event(event_lines)
            if not payload.strip():
                continue
            for strict in (True, False):
                try:
                    parsed = json.loads(payload, strict=strict)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                    return parsed
                break
        raise ToolError("MCP 服务器返回了无法解析的 SSE 响应")

    def _post(self, payload):
        try:
            response = self._session.post(
                self._url, json=payload, headers=self._headers(),
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise ToolError(f"MCP 服务器请求失败：{exc}") from exc
        if response.status_code >= 400:
            raise ToolError(f"MCP 服务器请求失败（HTTP {response.status_code}）")
        session_id = (response.headers or {}).get("Mcp-Session-Id") or (
            response.headers or {}
        ).get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        return response

    def request(self, method, params=None):
        with self._lock:
            self._next_id += 1
            payload = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
            if params is not None:
                payload["params"] = params
            parsed = self._parse_response(self._post(payload))
            if isinstance(parsed, dict) and "error" in parsed:
                error = parsed["error"]
                raise ToolError(f"MCP 服务器报错：{error.get('message', error)}")
            return parsed.get("result") if isinstance(parsed, dict) else None

    def notify(self, method, params=None):
        with self._lock:
            try:
                self._post({"jsonrpc": "2.0", "method": method, "params": params or {}})
            except ToolError:
                pass

    def close(self):
        try:
            self._session.close()
        except Exception:
            pass


class MCPClient:
    """一台 MCP 服务器的客户端：握手、发现、调用。"""

    def __init__(self, server):
        self.server_name = server["name"]
        self._timeout = server.get("timeout", 60)
        env = dict(server.get("env") or {})
        for name in server.get("env_from") or []:
            if name in os.environ:
                env[name] = os.environ[name]
        if server["transport"] == "stdio":
            self._transport = StdioTransport(
                server["command"], server.get("args") or [], env,
                timeout=self._timeout,
            )
        else:
            self._transport = HttpTransport(
                server["url"], env, timeout=self._timeout
            )
        self._initialized = False

    def initialize(self):
        if self._initialized:
            return
        self._transport.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": _CLIENT_INFO,
        })
        self._transport.notify("notifications/initialized")
        self._initialized = True

    def list_tools(self):
        """发现工具：返回 [{name, description, inputSchema}]。"""
        self.initialize()
        tools = []
        cursor = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = self._transport.request("tools/list", params)
            if not isinstance(result, dict):
                raise ToolError("MCP 服务器的 tools/list 返回不对。")
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name, arguments):
        """调一个工具，返回 MCP 的原始 result（映射在 bridge 做）。"""
        self.initialize()
        result = self._transport.request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )
        if not isinstance(result, dict):
            raise ToolError(f"MCP 工具 {name} 返回了空结果。")
        return result

    def close(self):
        try:
            self._transport.close()
        except Exception:
            pass
