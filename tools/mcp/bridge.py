# tools/mcp/bridge.py（外部 MCP 工具 ↔ 十二工具注册表的桥 + 管理器）
# 做的事：
#   1. 结果映射（双向，各只有这一处实现，别散落）：
#      - map_mcp_result：MCP 的 {content, isError, structuredContent}
#        → 十二的 {ok, data, error} 包络；
#      - map_internal_result：反方向，给 server.py 用。
#   2. 登记：连上服务器 → tools/list → 每个外部工具以
#      mcp__<服务器>__<工具> 的命名空间登记进注册表（source 标
#      "mcp:<服务器>"），执行函数转发 tools/call。执行仍走工具
#      网关的 execute（登记/校验/确认/审计一道不少）——bridge
#      只负责把函数接上，绝不绕过网关直调。
#   3. 权限元数据：MCP 协议本身不带风险等级，这些字段按
#      mcp.json 里的人工标注走；没标注的一律从严默认——
#      medium、要确认、不可重跑、按有副作用处理。逐个放宽是
#      人在配置里显式写的事，标错等于绕过确认，所以默认不许松。
#   4. MCPManager：加载/热加载/降级。
#      - load()：读配置，连每台 enabled 的服务器并登记其工具；
#        某台连不上/配置坏，只把那台标成 error 记进 status，
#        其余照常，绝不抛出去拖垮主流程；
#      - reload()：先按来源注销全部 MCP 工具、关掉旧连接，再
#        重新读配置连一遍——显式热加载入口；
#      - start_watcher()：守护线程盯 mcp.json 的 mtime，变了
#        自动 reload（真热加载：改配置不用重启服务）。口径：
#        已经发给模型的任务用当时的工具定义快照，reload 只
#        影响之后的新任务（同 tool_registry.unregister_tools）。
#        快照是真快照（2026-12-02 补，F14）：agent_loop 每个
#        任务开始时取注册表快照（snapshot_registry），定义从
#        快照出、网关执行按快照查——旧任务调同名工具跑的还是
#        它那一代的实现，不会被 reload 后的新实现拐走。
#      - 服务器中途挂了：它的工具调用会明确失败（error 里写清
#        哪台服务器什么问题），下次 reload 可恢复。

import json
import logging
import threading
import time
from pathlib import Path

from tools.errors import ToolError
from tools.mcp.client import MCPClient
from tools.mcp.config import default_config_path, load_servers
from tools.tool_registry import register_tool, unregister_tools

logger = logging.getLogger(__name__)

# 外部工具没在 mcp.json 里标注时的从严默认。
_DEFAULT_META = {
    "risk_level": "medium",
    "needs_confirmation": True,
    "replay_safe": False,
    "side_effect_free": False,
}


def map_mcp_result(result):
    """MCP tools/call 的 result → 十二的 {ok, data, error} 包络。"""
    content = result.get("content") or []
    texts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            texts.append(item.get("text") or "")
        else:
            texts.append(json.dumps(item, ensure_ascii=False, default=str))
    joined = "\n".join(texts)
    if result.get("isError"):
        return {"ok": False, "data": None, "error": joined or "MCP 工具报错（没给内容）。"}
    structured = result.get("structuredContent")
    if structured is not None:
        return {"ok": True, "data": structured, "error": None}
    if joined:
        try:
            return {"ok": True, "data": json.loads(joined), "error": None}
        except ValueError:
            return {"ok": True, "data": joined, "error": None}
    return {"ok": True, "data": None, "error": None}


def map_internal_result(envelope):
    """十二的 {ok, data, error} 包络 → MCP tools/call 的 result。"""
    if not envelope.get("ok"):
        return {
            "content": [{"type": "text", "text": str(envelope.get("error") or "工具失败。")}],
            "isError": True,
        }
    data = envelope.get("data")
    result = {
        "content": [{
            "type": "text",
            "text": data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str),
        }],
        "isError": False,
    }
    if isinstance(data, dict):
        result["structuredContent"] = data
    return result


def _meta_for(server, tool_name):
    """一台服务器上一个工具的权限元数据：配置标注优先，缺的用从严默认。"""
    meta = dict(_DEFAULT_META)
    override = (server.get("tools") or {}).get(tool_name) or {}
    for key in _DEFAULT_META:
        if key in override:
            meta[key] = override[key]
    if meta["risk_level"] not in ("low", "medium", "high"):
        meta["risk_level"] = "medium"
    meta["needs_confirmation"] = bool(meta["needs_confirmation"])
    meta["replay_safe"] = bool(meta["replay_safe"])
    meta["side_effect_free"] = bool(meta["side_effect_free"])
    return meta


class MCPManager:
    """MCP 接入管理器：持有配置、连接和登记状态。进程级单例
    （web/server.py 启动时建并 set_mcp_manager）。"""

    def __init__(self, config_path=None):
        self.config_path = Path(config_path) if config_path else default_config_path()
        self._clients = {}       # 服务器名 -> MCPClient
        self._status = {}        # 服务器名 -> {"state": ..., "detail": ...}
        self._lock = threading.RLock()
        self._watcher = None
        self._stop = threading.Event()
        self._last_mtime = None

    # ---------- 状态 ----------

    def status(self):
        with self._lock:
            return {
                name: dict(info) for name, info in self._status.items()
            }

    # ---------- 加载 / 热加载 ----------

    def load(self):
        """读配置并连接全部 enabled 服务器。单台失败只标 error。"""
        with self._lock:
            self._teardown_all()
            try:
                servers = load_servers(self.config_path)
            except ValueError as exc:
                self._status = {"(config)": {"state": "error", "detail": str(exc)}}
                logger.warning("MCP 配置读不了：%s", exc)
                return self.status()
            for server in servers:
                name = server["name"]
                if "error" in server:
                    self._status[name] = {"state": "error", "detail": server["error"]}
                    continue
                if not server["enabled"]:
                    self._status[name] = {"state": "disabled", "detail": "mcp.json 里 enabled=false。"}
                    continue
                try:
                    self._connect_and_register(server)
                except Exception as exc:  # noqa: BLE001 - 单台意外不许跳过后续服务器（F11）
                    self._status[name] = {
                        "state": "error", "detail": f"加载出错：{exc}",
                    }
                    logger.warning("MCP 服务器 %s 加载出错。", name, exc_info=True)
            self._remember_mtime()
            return self.status()

    def reload(self):
        """显式热加载：注销全部 MCP 工具、断开重连、重新登记。"""
        logger.info("MCP 热加载：重新读 %s", self.config_path)
        return self.load()

    def _connect_and_register(self, server):
        name = server["name"]
        client = None
        try:
            client = MCPClient(server)
            tools = client.list_tools()
        except ToolError as exc:
            if client is not None:
                client.close()  # 握手失败也要关，子进程不许漏（F12）
            self._status[name] = {"state": "error", "detail": str(exc)}
            logger.warning("MCP 服务器 %s 连不上：%s", name, exc)
            return
        except Exception as exc:  # noqa: BLE001 - 单台崩不许拖垮加载
            if client is not None:
                client.close()
            self._status[name] = {"state": "error", "detail": f"连接出错：{exc}"}
            logger.warning("MCP 服务器 %s 连接出错。", name, exc_info=True)
            return
        self._clients[name] = client
        allowlist = server.get("tools_allowlist")
        registered = []
        failed = []
        for tool in tools:
            tool_name = tool.get("name")
            if not tool_name:
                continue
            if allowlist is not None and tool_name not in allowlist:
                continue
            try:
                self._register_external_tool(server, client, tool)
            except Exception as exc:  # noqa: BLE001 - 单个工具登记失败只跳过它（F11）
                # 如重名 ValueError：一台畸形服务器不许打断整次
                # 加载、不许让 status 半更新——失败记进 detail。
                failed.append(tool_name)
                logger.warning(
                    "MCP 服务器 %s 的工具 %s 登记失败：%s",
                    name, tool_name, exc,
                )
                continue
            registered.append(tool_name)
        detail = (
            f"已登记 {len(registered)} 个工具："
            f"{', '.join(registered) or '（无）'}"
        )
        if failed:
            detail += f"；{len(failed)} 个登记失败：{', '.join(failed)}"
        self._status[name] = {
            "state": "error" if failed and not registered else "ok",
            "detail": detail,
            "tools": registered,
        }

    def _register_external_tool(self, server, client, tool):
        server_name = server["name"]
        tool_name = tool["name"]
        registered_name = f"mcp__{server_name}__{tool_name}"
        meta = _meta_for(server, tool_name)
        schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        timeout = server.get("timeout", 60)

        def _call(args, _client=client, _tool=tool_name, _server=server_name):
            try:
                result = _client.call_tool(_tool, args or {})
            except ToolError as exc:
                return {
                    "ok": False,
                    "data": None,
                    "error": f"MCP 服务器 {_server} 的工具 {_tool} 不可用：{exc}",
                }
            return map_mcp_result(result)

        register_tool(
            name=registered_name,
            description=(
                f"[外部 MCP 工具，来自服务器 {server_name}] "
                + (tool.get("description") or tool_name)
            ),
            parameters=schema,
            output="MCP 工具的返回（文本或结构化内容）。",
            risk_level=meta["risk_level"],
            needs_confirmation=meta["needs_confirmation"],
            tier2=False,
            replay_safe=meta["replay_safe"],
            side_effect_free=meta["side_effect_free"],
            timeout=int(timeout) + 30,
            source=f"mcp:{server_name}",
        )(_call)

    def _teardown_all(self):
        for name, client in list(self._clients.items()):
            try:
                unregister_tools(f"mcp:{name}")
            except ValueError:
                pass
            client.close()
        self._clients = {}
        self._status = {}

    def shutdown(self):
        self._stop.set()
        with self._lock:
            self._teardown_all()

    # ---------- 配置热盯 ----------

    def _remember_mtime(self):
        try:
            self._last_mtime = self.config_path.stat().st_mtime
        except OSError:
            self._last_mtime = None

    def start_watcher(self, interval=30):
        """起守护线程盯 mcp.json 的 mtime，变了自动 reload。"""
        if self._watcher is not None and self._watcher.is_alive():
            return
        self._stop.clear()

        def _watch():
            while not self._stop.wait(max(5.0, float(interval))):
                try:
                    mtime = self.config_path.stat().st_mtime
                except OSError:
                    mtime = None
                if mtime != self._last_mtime:
                    self._last_mtime = mtime
                    try:
                        self.reload()
                    except Exception:
                        logger.warning("MCP 自动热加载出错，下一轮再试。", exc_info=True)

        self._watcher = threading.Thread(
            target=_watch, name="mcp-config-watcher", daemon=True
        )
        self._watcher.start()


# ---------- 进程级单例 ----------

_MANAGER = None
_MANAGER_LOCK = threading.Lock()


def set_mcp_manager(manager):
    global _MANAGER
    with _MANAGER_LOCK:
        _MANAGER = manager
    return manager


def get_mcp_manager():
    return _MANAGER
