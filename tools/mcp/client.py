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
#     读响应走后台读行线程＋队列，request() 带截止时间等：
#     timeout 是真超时——旧实现在请求线程里 readline() 阻塞读，
#     服务器不回话就永久堵死（letter36 评审 F9）。
#     子进程环境只给最小白名单＋mcp.json 显式 env/env_from：
#     宿主的 API Key/密钥一律不随 os.environ 全量继承（F10，
#     与 tools/commands.py 的 clean_env() 同一条哲学、与
#     config.py 文件头“用 env_from 显式取”的口径一致）。
#   - HttpTransport：streamable HTTP，响应认纯 JSON 和 SSE
#     两种（解析办法沿用 tools/search.py 里 Parallel 客户端的
#     实测口径），带 Mcp-Session-Id 会话头。
# 客户端只管协议：发现工具、调工具、原样返回 result；结果怎么
# 映射成十二的工具包络是 bridge.py 的事。
# 服务器挂了/超时/协议出错一律抛 ToolError，调用方（bridge）
# 把它翻成“工具不可用”的明确失败，不拖垮主流程。

import json
import os
import queue
import subprocess
import threading
import time

import requests

from tools.errors import ToolError

PROTOCOL_VERSION = "2025-03-26"
_CLIENT_INFO = {"name": "twelve-mcp-client", "version": "0.1.0"}

# 子进程最小环境白名单（F10）：只给“把进程跑起来”必需的，
# 宿主的 Key/密钥一律不传——和 tools/commands.py 的
# _ENV_ALLOWLIST 是同一份口径。要给服务器传值，只许走
# mcp.json 里显式的 env（字面量）/ env_from（点名取哪几个）。
_MINIMAL_ENV_KEYS = (
    "PATH", "SystemRoot", "SYSTEMROOT", "windir", "ComSpec", "PATHEXT",
    "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL",
    "USER", "LOGNAME",
)

_READ_TIMEOUT = object()  # _read_line 的“等超时了”哨兵


class StdioTransport:
    """stdio 传输：拉起子进程，逐行 JSON-RPC。"""

    def __init__(self, command, args, env, timeout=60):
        self._timeout = timeout
        child_env = {
            key: os.environ[key]
            for key in _MINIMAL_ENV_KEYS
            if key in os.environ
        }
        child_env.update(env or {})
        # 默认给子进程强制 UTF-8（理由见文件头）；setdefault
        # 是“先到先得”：服务器配置已显式给了值，就用显式值，
        # 不许默认覆盖。
        child_env.setdefault("PYTHONIOENCODING", "utf-8")
        child_env.setdefault("PYTHONUTF8", "1")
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
                env=child_env,
            )
        except OSError as exc:
            raise ToolError(f"MCP 服务器进程拉不起来：{command}：{exc}") from exc
        self._lock = threading.RLock()
        self._next_id = 0
        self._lines = queue.Queue()
        self._reader = threading.Thread(
            target=self._pump, name="mcp-stdio-reader", daemon=True
        )
        self._reader.start()

    def _pump(self):
        """后台读行线程：把子进程 stdout 逐行塞进队列，读完
        （进程退出/管道关闭）放一个 None 当结束标记。request()
        在队列上带截止时间等，timeout 才落得了地（F9）。"""
        try:
            for line in self._proc.stdout:
                self._lines.put(line)
        except Exception:  # noqa: BLE001 - 管道关了/进程没了都算读完
            pass
        finally:
            self._lines.put(None)

    def request(self, method, params=None):
        with self._lock:
            if self._proc.poll() is not None:
                raise ToolError("MCP 服务器进程已经退出。")
            self._next_id += 1
            request_id = self._next_id
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method,
                         "params": params or {}})
            deadline = time.monotonic() + self._timeout
            while True:
                line = self._read_line(deadline)
                if line is _READ_TIMEOUT:
                    # 超时后协议状态已不可信（迟到的响应会被误认成
                    # 下一个请求的响应），关掉子进程：后续调用明确
                    # 失败，reload 能重连（F9）。
                    self.close()
                    raise ToolError(
                        f"MCP 服务器 {self._timeout:g} 秒没响应，超时。"
                    )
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

    def _read_line(self, deadline):
        # 在读行队列上等到截止时间：等到一行返回行，进程读完
        # 返回 None（队列里的结束标记），等超时返回 _READ_TIMEOUT。
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _READ_TIMEOUT
        try:
            return self._lines.get(timeout=remaining)
        except queue.Empty:
            return _READ_TIMEOUT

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
            request_id = self._next_id
            payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
            if params is not None:
                payload["params"] = params
            parsed = self._parse_response(self._post(payload))
            if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                # 响应编号必须和请求对上（F13，与 stdio 传输同一
                # 口径）：对不上的响应不是回给这条请求的——串话
                # 或服务器畸形——弃用并报错，不许冒充本次结果。
                response_id = parsed.get("id")
                if response_id is None or str(response_id) != str(request_id):
                    raise ToolError(
                        "MCP 服务器响应编号与请求对不上（请求 "
                        f"{request_id}，响应 {response_id!r}），已弃用这条响应。"
                    )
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
