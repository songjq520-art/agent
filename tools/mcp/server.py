# tools/mcp/server.py（把十二的工具以 MCP 协议暴露出去：stdio）
# 作用：外部 MCP 客户端（别的 Agent、IDE 等）能发现并调用十二
#   已登记的工具。实现 initialize / ping / tools/list /
#   tools/call，传输先做 stdio（逐行 JSON-RPC）。
#   启动：python -m tools.mcp.server
# 暴露口径（第一版，从严；2026-12-02 补 F15 第三道门）：
#   - 只暴露 low 风险、不需确认、无副作用（纯只读）的工具——
#     确认类工具在 MCP 场景里没有 BOOS 点确认卡的通道，硬暴露
#     等于绕过确认，所以不列、调也拒；有副作用的工具哪怕 low、
#     不确认也不暴露（F15：「只暴露只读」要有代码层保证，不能
#     只靠当前内置工具恰好都只读）；
#   - 外部 MCP 工具（source 以 "mcp:" 开头的）不再往外转暴露，
#     防套娃和来源混乱；
#   - tools/call 一律转 ToolGateway.execute()：参数校验、禁令、
#     审计与内部调用完全一致，确认/拒绝决定翻成 MCP 的 isError。
# 环境变量 SHIER_MCP_SERVER_TOOLS 可逗号分隔额外指定要暴露的
#   工具名（仍须满足 low + 不确认 + 无副作用，指定了不合规的也不暴露）。

import json
import logging
import os
import sys

from tools.mcp.bridge import map_internal_result
from tools.mcp.client import PROTOCOL_VERSION
from tools.tool_registry import list_tools

logger = logging.getLogger(__name__)

_SERVER_INFO = {"name": "twelve-tools", "version": "0.1.0"}


def exposed_tools():
    """当前可对外暴露的工具登记列表（口径见文件头）。"""
    extra = {
        name.strip()
        for name in os.environ.get("SHIER_MCP_SERVER_TOOLS", "").split(",")
        if name.strip()
    }
    exposed = []
    for tool in list_tools():
        if str(tool.get("source", "builtin")).startswith("mcp:"):
            continue
        if tool["risk_level"] != "low" or tool["needs_confirmation"]:
            continue
        if not tool.get("side_effect_free"):
            continue
        if extra and tool["name"] not in extra:
            continue
        exposed.append(tool)
    return exposed


class MCPServer:
    """stdio MCP 服务器：handle() 处理一条 JSON-RPC 消息，
    返回响应字典（通知返回 None）。"""

    def __init__(self, gateway=None):
        self._gateway = gateway

    def _get_gateway(self):
        if self._gateway is None:
            from tools.tool_gateway import ToolGateway

            self._gateway = ToolGateway()
        return self._gateway

    def handle(self, message):
        if not isinstance(message, dict):
            return self._error(None, -32600, "请求不是 JSON 对象。")
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            # 畸形消息（params 给了 list 等）：回协议错误，不许让它
            # 在 _call_tool 里抛 AttributeError 中断整个服务（F16）。
            if request_id is None:
                return None
            return self._error(request_id, -32602, "params 必须是对象（字典）。")
        if method == "initialize":
            return self._result(request_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": _SERVER_INFO,
            })
        if method == "ping":
            return self._result(request_id, {})
        if method == "tools/list":
            tools = [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "inputSchema": tool["parameters"],
                }
                for tool in exposed_tools()
            ]
            return self._result(request_id, {"tools": tools})
        if method == "tools/call":
            return self._result(request_id, self._call_tool(params))
        if request_id is None:
            return None  # 通知（如 notifications/initialized）：不用回
        return self._error(request_id, -32601, f"不支持的方法：{method}")

    def _call_tool(self, params):
        name = params.get("name") or ""
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return {
                "content": [{
                    "type": "text",
                    "text": "arguments 必须是对象（字典）。",
                }],
                "isError": True,
            }
        exposed = {tool["name"] for tool in exposed_tools()}
        if name not in exposed:
            return {
                "content": [{
                    "type": "text",
                    "text": f"工具 {name} 不对外暴露（只暴露 low 风险、不需确认、无副作用的工具）。",
                }],
                "isError": True,
            }
        outcome = self._get_gateway().execute(
            name, arguments, task_id="mcp-server"
        )
        if outcome.get("decision") == "needs_approval":
            return {
                "content": [{
                    "type": "text",
                    "text": "该工具需要 BOOS 确认，MCP 通道不执行。",
                }],
                "isError": True,
            }
        if outcome.get("decision") != "ok":
            return {
                "content": [{
                    "type": "text",
                    "text": outcome.get("reason") or "工具调用被拒绝。",
                }],
                "isError": True,
            }
        return map_internal_result(outcome.get("result") or {})

    @staticmethod
    def _result(request_id, result):
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id, code, message):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def serve_stdio(self, stdin=None, stdout=None):
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        # stdio 协议口径是 UTF-8：Windows 默认按区域代码页（中文
        # 系统是 GBK）编解码，工具描述里只要有 GBK 装不下的字符
        # （如 U+2212），写应答就会 UnicodeEncodeError 把服务带
        # 崩（2026-12-03 笔记本真实小测实测）。真流能重配就重配
        # 成 UTF-8；测试注入的假流没有 reconfigure，自动跳过。
        for stream in (stdin, stdout):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                try:
                    reconfigure(encoding="utf-8")
                except Exception:  # noqa: BLE001 - 重配失败不许带崩服务
                    pass
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue
            try:
                response = self.handle(message)
            except Exception:  # noqa: BLE001 - 一条消息崩了不许中断整个循环（F16）
                logger.warning("MCP server 处理消息出错，跳过这条。", exc_info=True)
                request_id = (
                    message.get("id") if isinstance(message, dict) else None
                )
                if request_id is None:
                    continue
                response = self._error(request_id, -32603, "处理这条消息时出错。")
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()


def main():
    # 工具登记是惰性的：先把内置工具都登记上，暴露清单才完整。
    from tools.agent_loop import AgentLoop  # noqa: F401 - 触发登记导入链

    from tools.calc_tool import register_calc_tools
    from tools.fetch_tool import register_fetch_tool
    from tools.memory_tool import register_memory_tools
    from tools.reach_tool import register_reach_tools
    from tools.search_tool import register_search_tool
    from tools.ticket_tool import register_ticket_tools

    register_search_tool()
    register_memory_tools()
    register_calc_tools()
    register_fetch_tool()
    register_reach_tools()
    register_ticket_tools()
    MCPServer().serve_stdio()


if __name__ == "__main__":
    main()
