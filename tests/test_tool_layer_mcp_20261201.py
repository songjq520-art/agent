# tests/test_tool_layer_mcp_20261201.py（工具层＋MCP 块定向测试）
# 覆盖 2026-12-01 工具层＋MCP 块的七件：
#   件1 注册表按来源管理；件2 文件/终端上架；件3 search_memories；
#   件4（任务编号 3）通用定时器；件5（任务编号 4）MCP 接入层
#   （含假 stdio 服务器端到端）；件6（任务编号 5）fetch_url；
#   顺带 A 判官配置化；顺带 B 管理命令；外加搜索链路顺序改对。
# 全部离线：网络出口（Firecrawl、MCP HTTP）都用替身，不真调。

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from tools.audit import AuditLog
from tools.tool_gateway import ToolGateway
from tools.tool_registry import (
    get_tool,
    list_tools,
    register_tool,
    unregister_tools,
)


@pytest.fixture()
def gateway(tmp_path):
    return ToolGateway(audit_log=AuditLog(tmp_path / "audit.log"))


def _register_all():
    from tools.calc_tool import register_calc_tools
    from tools.command_tool import register_command_tools
    from tools.fetch_tool import register_fetch_tool
    from tools.file_tool import register_file_tools
    from tools.memory_tool import register_memory_tools
    from tools.search_tool import register_search_tool
    from tools.timer_tool import register_timer_tools

    register_search_tool()
    register_memory_tools()
    register_calc_tools()
    register_file_tools()
    register_command_tools()
    register_timer_tools()
    register_fetch_tool()


# ---------- 件 1：注册表按来源 ----------

def test_registry_source_unregister_roundtrip():
    name = "source_probe_tool"
    if get_tool(name) is None:
        register_tool(
            name=name, description="探针", parameters={"type": "object", "properties": {}},
            output="", risk_level="low", needs_confirmation=False,
            source="mcp:probe",
        )(lambda args: {"ok": True, "data": {}, "error": None})
    assert get_tool(name)["source"] == "mcp:probe"
    assert [t["name"] for t in list_tools(source="mcp:probe")] == [name]
    removed = unregister_tools("mcp:probe")
    assert removed == [name]
    assert get_tool(name) is None
    assert unregister_tools("mcp:probe") == []


def test_registry_refuses_unregister_builtin():
    with pytest.raises(ValueError):
        unregister_tools("builtin")


# ---------- 件 2：文件工具上架 ----------

@pytest.fixture()
def workspace_env(tmp_path, monkeypatch):
    _register_all()
    monkeypatch.setenv("TWELVE_WORKSPACE", str(tmp_path))
    (tmp_path / "hello.txt").write_text("第一行\n第二行\n", encoding="utf-8")
    return tmp_path


def test_file_read_tools_via_gateway(gateway, workspace_env):
    out = gateway.execute("read_file", {"path": "hello.txt"})
    assert out["decision"] == "ok"
    assert out["result"]["ok"] is True
    assert out["result"]["data"]["total_lines"] == 2
    out = gateway.execute("list_files", {"path": "."})
    names = [e["name"] for e in out["result"]["data"]["entries"]]
    assert "hello.txt" in names
    out = gateway.execute("file_info", {"path": "hello.txt"})
    assert out["result"]["data"]["exists"] is True


def test_file_read_escape_and_env_blocked(gateway, workspace_env, tmp_path):
    out = gateway.execute("read_file", {"path": "../secret.txt"})
    assert out["result"]["ok"] is False  # 越界拒绝，不给内容
    (tmp_path / ".env").write_text("KEY=abc", encoding="utf-8")
    out = gateway.execute("read_file", {"path": ".env"})
    assert out["result"]["ok"] is False  # .env 只写不读


def test_file_write_needs_approval_then_writes(gateway, workspace_env):
    out = gateway.execute("write_file", {"path": "note.txt", "content": "你好"})
    assert out["decision"] == "needs_approval"  # 没确认不执行
    assert not (workspace_env / "note.txt").exists()
    out = gateway.execute(
        "write_file", {"path": "note.txt", "content": "你好"}, confirmed=True
    )
    assert out["result"]["ok"] is True
    assert (workspace_env / "note.txt").read_text(encoding="utf-8") == "你好"
    # 审计里查得到这次写（Workspace 的审计落在工作区 .audit）。
    audit = workspace_env / ".audit" / "audit.log"
    assert audit.is_file() and "write" in audit.read_text(encoding="utf-8")


def test_file_delete_goes_to_trash(gateway, workspace_env):
    out = gateway.execute("delete_file", {"path": "hello.txt"}, confirmed=True)
    assert out["result"]["ok"] is True
    assert not (workspace_env / "hello.txt").exists()
    trash = list((workspace_env / ".trash").glob("hello.txt_*"))
    assert len(trash) == 1  # 默认进回收站，能找回


# ---------- 件 2：终端工具上架 ----------

def test_command_tier2_rejected_without_approval_card(gateway, workspace_env):
    out = gateway.execute("run_command", {"argv": ["rm", "-rf", "/"]})
    assert out["decision"] == "rejected"  # precheck 硬拒，不建确认卡
    assert out["approval"] is None


def test_command_needs_approval_then_runs(gateway, workspace_env):
    args = {"argv": [sys.executable, "-c", "print('hi-from-tool')"]}
    out = gateway.execute("run_command", args)
    assert out["decision"] == "needs_approval"
    out = gateway.execute("run_command", args, confirmed=True)
    assert out["result"]["ok"] is True
    assert out["result"]["data"]["returncode"] == 0
    assert "hi-from-tool" in out["result"]["data"]["stdout"]


# ---------- 件 3：search_memories ----------

class _FakeStore:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=5, reinforce=False, **kwargs):
        self.calls.append({"query": query, "top_k": top_k, "reinforce": reinforce})
        return [{
            "id": "m1", "text": "BOOS 每天定投 5 块买万家纳指",
            "score": 0.9, "source": "semantic", "confirmed": True,
            "metadata": {}, "decay_weight": 1.0, "is_history": False,
        }]


def test_search_memories_tool(gateway):
    _register_all()
    from tools.memory_tool import bound_memory_store

    store = _FakeStore()
    with bound_memory_store(store):
        out = gateway.execute("search_memories", {"query": "定投"})
    assert out["result"]["ok"] is True
    data = out["result"]["data"]
    assert data["count"] == 1
    assert data["memories"][0]["id"] == "m1"
    # 口径：模型主动查不强化（reinforce=False），top_k 默认 5。
    assert store.calls[0]["reinforce"] is False
    assert store.calls[0]["top_k"] == 5


# ---------- 件 4：通用定时器 ----------

@pytest.fixture()
def timer_service(tmp_path, gateway):
    from tools.timers import TimerService, set_timer_service

    service = TimerService(
        tmp_path / "timers.json", gateway=gateway, autostart=False
    )
    set_timer_service(service)
    yield service
    set_timer_service(None)


def test_timer_remind_fires_and_persists(gateway, tmp_path, timer_service):
    _register_all()
    out = gateway.execute("create_timer", {
        "title": "喝水提醒", "run_at": "2000-01-01T00:00:00+00:00",
        "message": "该喝水了",
    })
    assert out["result"]["ok"] is True
    timer_id = out["result"]["data"]["id"]
    fired = timer_service.run_due(now=time.time())
    assert len(fired) == 1 and fired[0]["ok"] is True
    out = gateway.execute("list_timers", {})
    timers = {t["id"]: t for t in out["result"]["data"]["timers"]}
    assert timers[timer_id]["status"] == "done"
    assert timers[timer_id]["last_result"]["kind"] == "remind"
    # 落盘可恢复：新实例读同一个状态文件，记录还在。
    from tools.timers import TimerService

    again = TimerService(tmp_path / "timers.json", autostart=False)
    assert again.list()[0]["status"] == "done"


def test_timer_tool_payload_safe_subset_only(gateway, timer_service):
    _register_all()
    # 会改东西的工具（add_memory）挂不上。
    out = gateway.execute("create_timer", {
        "title": "坏定时器", "run_at": "2000-01-01T00:00:00+00:00",
        "tool_name": "add_memory", "tool_args": {"text": "x"},
    })
    assert out["result"]["ok"] is False
    # 只读工具（calculate）可以挂，到点真的执行。
    out = gateway.execute("create_timer", {
        "title": "算一算", "run_at": "2000-01-01T00:00:00+00:00",
        "tool_name": "calculate", "tool_args": {"expression": "1+2"},
    })
    assert out["result"]["ok"] is True
    fired = timer_service.run_due(now=time.time())
    tool_fired = [f for f in fired if f.get("kind") == "tool"]
    assert len(tool_fired) == 1 and tool_fired[0]["ok"] is True


def test_timer_pause_resume_cancel(gateway, timer_service):
    _register_all()
    out = gateway.execute("create_timer", {
        "title": "以后的提醒", "run_at": "2999-01-01T00:00:00+00:00",
    })
    timer_id = out["result"]["data"]["id"]
    assert gateway.execute("pause_timer", {"timer_id": timer_id})["result"]["data"]["status"] == "paused"
    assert timer_service.run_due(now=time.time() + 10**10) == []  # 暂停不触发
    assert gateway.execute("resume_timer", {"timer_id": timer_id})["result"]["data"]["status"] == "active"
    assert gateway.execute("cancel_timer", {"timer_id": timer_id})["result"]["data"]["status"] == "cancelled"
    out = gateway.execute("cancel_timer", {"timer_id": "nope"})
    assert out["result"]["ok"] is False


# ---------- 件 5：fetch_url（替身，不真调） ----------

def test_fetch_url_maps_and_truncates(gateway, monkeypatch):
    _register_all()
    from tools import fetch_tool

    monkeypatch.setattr(
        fetch_tool.firecrawl, "scrape",
        lambda url: {"url": url, "title": "标题", "markdown": "正" * 5000},
    )
    out = gateway.execute("fetch_url", {"url": "https://example.com", "max_chars": 1000})
    assert out["result"]["ok"] is True
    data = out["result"]["data"]
    assert data["title"] == "标题"
    assert len(data["content"]) == 1000 and data["truncated"] is True
    assert data["url"] == "https://example.com"


def test_fetch_url_failure_is_honest(gateway, monkeypatch):
    _register_all()
    from tools import fetch_tool
    from tools.errors import QuotaExhausted, ToolError

    def _quota(url):
        raise QuotaExhausted("firecrawl", 429, "限速了")

    monkeypatch.setattr(fetch_tool.firecrawl, "scrape", _quota)
    out = gateway.execute("fetch_url", {"url": "https://example.com"})
    assert out["result"]["ok"] is False and "限速" in out["result"]["error"]

    def _boom(url):
        raise ToolError("网络不通")

    monkeypatch.setattr(fetch_tool.firecrawl, "scrape", _boom)
    out = gateway.execute("fetch_url", {"url": "https://example.com"})
    assert out["result"]["ok"] is False and "网络不通" in out["result"]["error"]


# ---------- 件 6：MCP 接入层 ----------

_FAKE_SERVER = r'''
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    if method == "initialize":
        result = {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake", "version": "0"}}
    elif method == "tools/list":
        result = {"tools": [{
            "name": "echo",
            "description": "回声",
            "inputSchema": {"type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"]},
        }]}
    elif method == "tools/call":
        text = (msg.get("params") or {}).get("arguments", {}).get("text", "")
        result = {"content": [{"type": "text", "text": json.dumps({"echoed": text})}],
                  "isError": False}
    elif rid is None:
        continue
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n")
    sys.stdout.flush()
'''


@pytest.fixture()
def mcp_manager(tmp_path):
    from tools.mcp.bridge import MCPManager

    server_py = tmp_path / "fake_server.py"
    server_py.write_text(_FAKE_SERVER, encoding="utf-8")
    config = {"servers": [{
        "name": "fake", "enabled": True, "transport": "stdio",
        "command": sys.executable, "args": [str(server_py)], "timeout": 30,
    }]}
    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manager = MCPManager(config_path=config_path)
    yield manager
    manager.shutdown()


def test_mcp_bridge_end_to_end(gateway, mcp_manager):
    status = mcp_manager.load()
    assert status["fake"]["state"] == "ok"
    tool = get_tool("mcp__fake__echo")
    assert tool is not None and tool["source"] == "mcp:fake"
    # 没标注的外部工具从严默认：medium + 要确认。
    assert tool["risk_level"] == "medium" and tool["needs_confirmation"] is True
    out = gateway.execute("mcp__fake__echo", {"text": "你好"})
    assert out["decision"] == "needs_approval"
    out = gateway.execute("mcp__fake__echo", {"text": "你好"}, confirmed=True)
    assert out["result"]["ok"] is True
    assert out["result"]["data"] == {"echoed": "你好"}  # 文本 JSON 被解析回结构
    # 热加载：reload 后工具还在、还能调。
    mcp_manager.reload()
    assert get_tool("mcp__fake__echo") is not None
    mcp_manager.shutdown()
    assert get_tool("mcp__fake__echo") is None  # 注销干净


def test_mcp_config_bad_command_is_error_entry(tmp_path):
    from tools.mcp.config import load_servers

    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps({"servers": [
        {"name": "bad", "command": "curl", "args": ["http://x"]},
        {"name": "ok", "command": "python", "args": ["-m", "x"], "enabled": False},
    ]}), encoding="utf-8")
    servers = load_servers(config_path)
    by_name = {s["name"]: s for s in servers}
    assert "error" in by_name["bad"]  # curl 不在允许名单：标错，不拖垮整份配置
    assert "error" not in by_name["ok"]
    assert load_servers(tmp_path / "missing.json") == []


def test_mcp_config_windows_exe_names_match_allowlist(tmp_path):
    # 沙盒实测 bug：Windows 上解释器文件名带 .exe（全路径更常见），
    # 旧代码拿 python.exe 直接比对名单 → 不在名单、整台服务器被拒。
    # 归一后应通过；名单外程序带 .exe 也必须照样拒。
    from tools.mcp.config import load_servers

    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps({"servers": [
        {"name": "pyexe", "command": "python.exe",
         "args": ["-m", "x"], "enabled": False},
        {"name": "pyfull", "command": "C:\\Python312\\python.exe",
         "args": ["-m", "x"], "enabled": False},
        {"name": "ps", "command": "powershell.exe",
         "args": [], "enabled": False},
        {"name": "evil", "command": "evil.exe",
         "args": [], "enabled": False},
    ]}), encoding="utf-8")
    servers = load_servers(config_path)
    by_name = {s["name"]: s for s in servers}
    assert "error" not in by_name["pyexe"]   # 剥 .exe 后就是 python
    assert "error" not in by_name["pyfull"]  # 全路径同理
    assert "error" in by_name["ps"]          # 名单外，带 .exe 也拒
    assert "error" in by_name["evil"]


def test_stdio_transport_forces_utf8_env(monkeypatch):
    # 沙盒实测 bug：客户端按 UTF-8 写管道，但没给子进程强制 UTF-8，
    # Python 服务器在中文 Windows 上按 GBK 读 stdin，中文参数乱码。
    # 默认应注入 PYTHONIOENCODING/PYTHONUTF8；显式配置不许覆盖。
    from tools.mcp import client

    captured = {}

    class _FakeProc:
        stdin = None
        stdout = None

        def poll(self):
            return None

    def _fake_popen(argv, **kwargs):
        captured["env"] = kwargs.get("env") or {}
        return _FakeProc()

    monkeypatch.setattr(client.subprocess, "Popen", _fake_popen)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)

    client.StdioTransport("python", ["-m", "x"], {})
    assert captured["env"]["PYTHONIOENCODING"] == "utf-8"
    assert captured["env"]["PYTHONUTF8"] == "1"

    client.StdioTransport("python", ["-m", "x"], {
        "PYTHONIOENCODING": "gbk", "PYTHONUTF8": "0",
    })
    assert captured["env"]["PYTHONIOENCODING"] == "gbk"  # 显式配置优先
    assert captured["env"]["PYTHONUTF8"] == "0"


def test_mcp_result_mapping():
    from tools.mcp.bridge import map_internal_result, map_mcp_result

    assert map_mcp_result({"content": [{"type": "text", "text": "纯文本"}], "isError": False})["data"] == "纯文本"
    err = map_mcp_result({"content": [{"type": "text", "text": "炸了"}], "isError": True})
    assert err["ok"] is False and err["error"] == "炸了"
    structured = map_mcp_result({"content": [], "structuredContent": {"a": 1}, "isError": False})
    assert structured["data"] == {"a": 1}
    back = map_internal_result({"ok": True, "data": {"a": 1}, "error": None})
    assert back["structuredContent"] == {"a": 1} and back["isError"] is False
    back = map_internal_result({"ok": False, "data": None, "error": "不行"})
    assert back["isError"] is True


def test_mcp_server_exposes_only_safe_tools(gateway):
    _register_all()
    from tools.mcp.server import MCPServer

    server = MCPServer(gateway=gateway)
    listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = [t["name"] for t in listed["result"]["tools"]]
    assert "calculate" in names and "search" in names
    assert "add_memory" not in names  # medium 不暴露
    assert "delete_memory" not in names  # 要确认的不暴露
    called = server.handle({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "calculate", "arguments": {"expression": "2*3"}},
    })
    assert called["result"]["isError"] is False
    assert "6" in called["result"]["content"][0]["text"]
    refused = server.handle({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "delete_memory", "arguments": {"anchor_text": "x"}},
    })
    assert refused["result"]["isError"] is True


# ---------- 顺带 A：判官配置化 ----------

def test_organizing_judge_config_matches_router_constants():
    import config
    from memory import model_router

    assert model_router.PRIMARY_MODEL == config.ORGANIZING_JUDGE["primary_model"]
    assert model_router.FALLBACK_MODEL == config.ORGANIZING_JUDGE["fallback_model"]
    assert model_router.FAILURES_TO_FALLBACK == config.ORGANIZING_JUDGE["failures_to_fallback"]
    assert model_router.ORGANIZE_MONTHLY_CAP_USD == config.ORGANIZING_JUDGE["monthly_cap_usd"]


# ---------- 顺带 B：管理命令 ----------

def _load_manage():
    path = Path(__file__).resolve().parent.parent / "manage.py"
    spec = importlib.util.spec_from_file_location("manage_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manage_logs_and_status_without_server(capsys, tmp_path, monkeypatch):
    manage = _load_manage()
    monkeypatch.setattr(manage, "AGENT_LOG", tmp_path / "agent.log")
    monkeypatch.setattr(manage, "AUDIT_LOG", tmp_path / "audit.log")
    (tmp_path / "agent.log").write_text("第一行\n第二行\n", encoding="utf-8")

    class _Args:
        lines = 1
        audit = False
        main_only = False

    assert manage.cmd_logs(_Args()) == 0
    out = capsys.readouterr().out
    assert "第二行" in out and "没有这个日志文件" in out  # 审计文件不存在如实说


# ---------- 搜索链路顺序改对（BOOS 2026-12-01 定） ----------

def test_search_chain_order_is_anysearch_tavily_parallel():
    from tools.search import _CHAINS, _CROSS_CHECK_PARTNER

    assert _CHAINS["normal"] == ["anysearch", "tavily", "parallel"]
    assert _CHAINS["structured"] == ["anysearch", "tavily", "parallel"]
    # 主力 AnySearch 的交叉验证搭档是 Tavily（验证位）。
    assert _CROSS_CHECK_PARTNER["anysearch"] == "tavily"
