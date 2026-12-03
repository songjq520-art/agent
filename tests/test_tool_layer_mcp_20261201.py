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
import threading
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


# ---------- letter36 贵妃评审必须项修复（2026-12-01） ----------
# 每条按贵妃探针（P 编号）场景构造：旧代码先败、新代码过。

def test_trash_env_copy_not_readable(gateway, workspace_env):
    # F1（P21）：.env 删进回收站后改了名（.env_<时间戳>），旧代码按
    # 名字精确匹配认不出是 .env，read_file 能把原文读回，击穿只写不读。
    out = gateway.execute(
        "write_file", {"path": ".env", "content": "FAKE_KEY=not_a_real_key"},
        confirmed=True,
    )
    assert out["result"]["ok"] is True
    out = gateway.execute("delete_file", {"path": ".env"}, confirmed=True)
    assert out["result"]["ok"] is True
    trash = list((workspace_env / ".trash").glob(".env_*"))
    assert len(trash) == 1
    rel = f".trash/{trash[0].name}"
    out = gateway.execute("read_file", {"path": rel})
    assert out["result"]["ok"] is False  # 回收站里的 .env 副本照样不许读
    # 普通文件进回收站后仍可读（别误伤找回功能）。
    out = gateway.execute("delete_file", {"path": "hello.txt"}, confirmed=True)
    assert out["result"]["ok"] is True
    trash = list((workspace_env / ".trash").glob("hello.txt_*"))
    out = gateway.execute("read_file", {"path": f".trash/{trash[0].name}"})
    assert out["result"]["ok"] is True


class _CountingGateway:
    """假网关：记录 execute 调用次数，可选挂钩（在执行中干点别的）。"""

    def __init__(self, sleep=0.0, on_execute=None):
        self.calls = []
        self._sleep = sleep
        self._on_execute = on_execute

    def execute(self, tool_name, args, task_id=None):
        self.calls.append(tool_name)
        if self._on_execute is not None:
            self._on_execute(len(self.calls))
        if self._sleep:
            time.sleep(self._sleep)
        return {"decision": "ok",
                "result": {"ok": True, "data": 3, "error": None}}


def _make_tool_timer(service, title="算一算"):
    return service.create(
        title=title, run_at=time.time() - 1,
        payload={"type": "tool", "tool_name": "calculate",
                 "args": {"expression": "1+2"}},
    )


def test_timer_concurrent_run_due_fires_once(tmp_path):
    # F2（P03）：两个 tick 同时发现同一条到期定时器，旧代码各执行一次。
    _register_all()
    from tools.timers import TimerService

    stub = _CountingGateway(sleep=0.5)
    service = TimerService(tmp_path / "t.json", gateway=stub, autostart=False)
    _make_tool_timer(service)
    results = {}

    def _tick(key):
        results[key] = service.run_due()

    first = threading.Thread(target=_tick, args=("a",))
    second = threading.Thread(target=_tick, args=("b",))
    first.start()
    time.sleep(0.1)  # 让第一个 tick 先进入执行（占住 0.5 秒）
    second.start()
    first.join()
    second.join()
    assert len(stub.calls) == 1  # 同一条只许触发一次


def test_timer_cancel_queued_during_fire_skips(tmp_path):
    # F3（P04）：第一条触发执行期间把第二条取消，旧代码第二条照样执行。
    _register_all()
    from tools.timers import TimerService

    holder = {}

    def _cancel_second(call_no):
        if call_no == 1:
            holder["service"].cancel(holder["second_id"])

    stub = _CountingGateway(on_execute=_cancel_second)
    service = TimerService(tmp_path / "t.json", gateway=stub, autostart=False)
    holder["service"] = service
    _make_tool_timer(service, title="第一条")
    second = _make_tool_timer(service, title="第二条")
    holder["second_id"] = second["id"]
    fired = service.run_due()
    assert len(stub.calls) == 1  # 第二条被取消后不许再执行
    by_id = {t["id"]: t for t in service.list()}
    assert by_id[second["id"]]["status"] == "cancelled"  # 不是 done
    skipped = [f for f in fired if f["timer_id"] == second["id"]]
    assert skipped and skipped[0].get("kind") == "skipped"


def test_timer_create_save_failure_raises(tmp_path, monkeypatch):
    # F4（P06）：落盘失败时旧代码 create() 仍返回 active，重启静默丢任务。
    from tools import timers as timers_mod
    from tools.timers import TimerService

    service = TimerService(tmp_path / "t.json", autostart=False)

    def _boom(src, dst):
        raise OSError("磁盘满了（探针注入）")

    monkeypatch.setattr(timers_mod.os, "replace", _boom)
    with pytest.raises(ValueError):
        service.create(title="存不下去", run_at=time.time() + 60,
                       payload={"type": "remind", "message": "x"})
    assert service.list() == []  # 没落盘的不能留在内存里假装建好了


def test_timer_corrupt_state_quarantined(tmp_path):
    # F5（P05）：坏状态文件旧代码静默当空，下一次保存直接覆盖、不可恢复。
    from tools.timers import TimerService

    state = tmp_path / "t.json"
    state.write_text("{broken", encoding="utf-8")
    service = TimerService(state, autostart=False)
    assert service.list() == []
    assert not state.exists()  # 原文件被隔离，不再是状态文件本身
    quarantined = list(tmp_path.glob("t.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{broken"  # 原内容还在
    # 隔离后服务照常可用：新建能落盘、能恢复。
    service.create(title="新的", run_at=time.time() + 60,
                   payload={"type": "remind", "message": "y"})
    again = TimerService(state, autostart=False)
    assert len(again.list()) == 1


def test_timer_bad_record_does_not_block_others(tmp_path):
    # F6（P07）：一条缺 status 的坏记录旧代码抛 KeyError，全部到期任务不跑。
    from tools.timers import TimerService

    state = tmp_path / "t.json"
    good = {
        "id": "good1", "title": "正常提醒", "run_at": time.time() - 5,
        "run_at_iso": "2000-01-01T00:00:00+00:00", "repeat_seconds": None,
        "payload": {"type": "remind", "message": "喝水"},
        "status": "active", "created_at": "2000-01-01T00:00:00+00:00",
        "last_run_at": None, "last_result": None, "history": [],
    }
    state.write_text(json.dumps({"version": 1, "timers": [{}, good]}),
                     encoding="utf-8")
    service = TimerService(state, autostart=False)
    fired = service.run_due()  # 不许抛异常
    assert [f["timer_id"] for f in fired] == ["good1"]
    assert fired[0]["ok"] is True


def test_timer_tool_payload_uses_context_factory(gateway, tmp_path):
    # F7（P08）：tool 载荷在触发线程（空上下文）读不到 ContextVar 绑的
    # 记忆库，search_memories 恒报“记忆库没启用”。宿主给服务一个
    # context_factory（进触发时绑回绑定），载荷就能正常跑。
    _register_all()
    from tools.memory_tool import bound_memory_store
    from tools.timers import TimerService

    store = _FakeStore()
    service = TimerService(
        tmp_path / "t.json", gateway=gateway, autostart=False,
        context_factory=lambda: bound_memory_store(store),
    )
    service.create(
        title="查记忆", run_at=time.time() - 1,
        payload={"type": "tool", "tool_name": "search_memories",
                 "args": {"query": "定投"}},
    )
    holder = {}

    def _tick():  # 模拟守护线程：新线程、空上下文
        holder["fired"] = service.run_due()

    thread = threading.Thread(target=_tick)
    thread.start()
    thread.join()
    fired = holder["fired"]
    assert len(fired) == 1 and fired[0]["ok"] is True
    assert fired[0]["data_summary"]["count"] == 1


def test_stdio_transport_timeout(tmp_path):
    # F9（P01）：stdio 超时旧代码是死参数——服务器不回话，请求线程
    # 一直堵到服务器退出为止。新代码必须在 timeout 附近就抛错。
    from tools.errors import ToolError
    from tools.mcp.client import StdioTransport

    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        "import sys, time\nsys.stdin.readline()\ntime.sleep(6)\n",
        encoding="utf-8",
    )
    transport = StdioTransport(sys.executable, [str(sleeper)], {}, timeout=0.5)
    started = time.monotonic()
    try:
        with pytest.raises(ToolError):
            transport.request("initialize", {})
    finally:
        transport.close()
    assert time.monotonic() - started < 3  # 0.5 秒超时，不许堵满 6 秒


def test_stdio_transport_env_is_minimal(monkeypatch):
    # F10（P02）：旧代码子进程继承宿主全部环境变量，外部 MCP 服务器
    # 能读到宿主的全部 API Key。新代码只给最小环境＋显式 env/env_from。
    from tools.mcp import client

    monkeypatch.setenv("SHIER_TEST_SENTINEL_KEY", "should-not-leak")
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
    client.StdioTransport("python", ["-m", "x"], {})
    assert "SHIER_TEST_SENTINEL_KEY" not in captured["env"]  # 宿主密钥不外泄
    client.StdioTransport("python", ["-m", "x"], {"MY_FLAG": "1"})
    assert captured["env"]["MY_FLAG"] == "1"  # 显式 env 照常给
    # env_from 是显式点名取，才给。
    server = {
        "name": "probe", "transport": "stdio", "command": "python",
        "args": ["-m", "x"], "env": {}, "env_from": ["SHIER_TEST_SENTINEL_KEY"],
        "timeout": 5,
    }
    client.MCPClient(server)
    assert captured["env"]["SHIER_TEST_SENTINEL_KEY"] == "should-not-leak"


def test_mcp_bridge_bad_tool_registration_isolated(tmp_path):
    # F11（P09）：一台服务器返回重名工具，旧代码 register_tool 的
    # ValueError 从 load() 冒出，后续服务器全跳过、已登记的残留。
    _register_all()
    from tools.mcp.bridge import MCPManager

    dup_server = tmp_path / "dup_server.py"
    dup_server.write_text(_FAKE_SERVER.replace(
        '"name": "echo",', '"name": "same",'
    ).replace(
        'result = {"tools": [{',
        'result = {"tools": [{"name": "same", "description": "重名一",'
        ' "inputSchema": {"type": "object", "properties": {}}}, {',
    ), encoding="utf-8")
    good_py = tmp_path / "good_server.py"
    good_py.write_text(_FAKE_SERVER, encoding="utf-8")
    config = {"servers": [
        {"name": "badtools", "enabled": True, "transport": "stdio",
         "command": sys.executable, "args": [str(dup_server)], "timeout": 30},
        {"name": "fake", "enabled": True, "transport": "stdio",
         "command": sys.executable, "args": [str(good_py)], "timeout": 30},
    ]}
    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manager = MCPManager(config_path=config_path)
    try:
        status = manager.load()  # 不许抛
        assert status["fake"]["state"] == "ok"  # 后面的好服务器照常加载
        assert get_tool("mcp__fake__echo") is not None
        assert "badtools" in status  # 坏台有状态记录，不许静默消失
        assert get_tool("mcp__badtools__same") is not None  # 登记成的那个留着
    finally:
        manager.shutdown()


def test_mcp_bridge_handshake_failure_closes_client(tmp_path, monkeypatch):
    # F12（P10）：握手失败时旧代码不关 client，stdio 子进程泄漏。
    from tools.errors import ToolError
    from tools.mcp import bridge

    class _FakeClient:
        closed = False

        def __init__(self, server):
            pass

        def list_tools(self):
            raise ToolError("握手失败（探针）")

        def close(self):
            type(self).closed = True

    monkeypatch.setattr(bridge, "MCPClient", _FakeClient)
    config = {"servers": [{
        "name": "bad", "enabled": True, "transport": "stdio",
        "command": "python", "args": ["-m", "x"], "timeout": 5,
    }]}
    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manager = bridge.MCPManager(config_path=config_path)
    status = manager.load()
    assert status["bad"]["state"] == "error"
    assert _FakeClient.closed is True  # 失败也要关，不许漏进程


def test_mcp_server_malformed_params_does_not_kill_loop(gateway):
    # F16（P16）：params 给 list 旧代码抛 AttributeError 中断整个
    # serve_stdio 循环，后续消息全不处理。新代码要回错误响应并继续。
    _register_all()
    import io

    from tools.mcp.server import MCPServer

    server = MCPServer(gateway=gateway)
    bad = server.handle({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": [1],
    })
    assert bad is not None and "error" in bad and bad["id"] == 7
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": [1]}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}) + "\n"
    )
    stdout = io.StringIO()
    server.serve_stdio(stdin=stdin, stdout=stdout)  # 不许抛
    lines = [json.loads(x) for x in stdout.getvalue().splitlines() if x.strip()]
    assert any(x.get("id") == 99 and "result" in x for x in lines)  # ping 照常回


def test_organizing_judge_config_rejects_bad_env(monkeypatch):
    # F18（P17）：旧代码环境变量只转类型不校验范围——空主力模型、
    # 阈值 0、月上限 NaN 都能设进去（NaN 会让超预算提醒永不触发）。
    import config

    monkeypatch.setenv("SHIER_ORGANIZER_PRIMARY_MODEL", "")
    with pytest.raises(ValueError):
        config._organizing_judge_config()
    monkeypatch.delenv("SHIER_ORGANIZER_PRIMARY_MODEL")
    monkeypatch.setenv("SHIER_ORGANIZER_FAILURES_TO_FALLBACK", "0")
    with pytest.raises(ValueError):
        config._organizing_judge_config()
    monkeypatch.delenv("SHIER_ORGANIZER_FAILURES_TO_FALLBACK")
    monkeypatch.setenv("SHIER_ORGANIZER_MONTHLY_CAP_USD", "NaN")
    with pytest.raises(ValueError):
        config._organizing_judge_config()
    monkeypatch.setenv("SHIER_ORGANIZER_MONTHLY_CAP_USD", "inf")
    with pytest.raises(ValueError):
        config._organizing_judge_config()
    # 合法值照常读：显式设的值原样生效。
    monkeypatch.setenv("SHIER_ORGANIZER_MONTHLY_CAP_USD", "2.5")
    monkeypatch.setenv("SHIER_ORGANIZER_FAILURES_TO_FALLBACK", "5")
    cfg = config._organizing_judge_config()
    assert cfg["monthly_cap_usd"] == 2.5 and cfg["failures_to_fallback"] == 5


def test_gateway_schema_union_type_and_items(gateway):
    # 未编号（P12）：合法 JSON Schema 联合类型 "type":["string","null"]
    # 旧代码 _SCHEMA_TYPES.get(list) 抛 TypeError 崩网关；数组 items
    # 子 schema 完全不校验，元素类型不对也放行。
    from tools.tool_gateway import validate_args

    schema = {
        "type": "object",
        "properties": {"text": {"type": ["string", "null"]}},
        "required": ["text"],
    }
    assert validate_args({"text": None}, schema) == ""
    assert validate_args({"text": "你好"}, schema) == ""
    assert validate_args({"text": 123}, schema) != ""
    items_schema = {
        "type": "object",
        "properties": {
            "nums": {"type": "array", "items": {"type": "integer"}},
        },
    }
    assert validate_args({"nums": [1, 2]}, items_schema) == ""
    assert validate_args({"nums": [1, "x"]}, items_schema) != ""
    # 经网关执行也不许崩：登记一个带联合类型 schema 的工具实调一次。
    name = "union_probe_tool"
    register_tool(
        name=name, description="探针", parameters=schema, output="",
        risk_level="low", needs_confirmation=False, source="mcp:probe",
    )(lambda args: {"ok": True, "data": {"got": args.get("text")}, "error": None})
    try:
        out = gateway.execute(name, {"text": None})
        assert out["decision"] == "ok" and out["result"]["ok"] is True
    finally:
        unregister_tools("mcp:probe")


# ---------- 补修（2026-12-02，BOOS 点名先修）：F15 / F17 ----------

def test_mcp_server_hides_side_effect_tools(gateway):
    _register_all()
    from tools.mcp.server import MCPServer

    src = "test:f15"
    try:
        if get_tool("probe_side_effect") is None:
            register_tool(
                name="probe_side_effect", description="有副作用的探针",
                parameters={"type": "object", "properties": {}}, output="",
                risk_level="low", needs_confirmation=False,
                side_effect_free=False, source=src,
            )(lambda args: {"ok": True, "data": {}, "error": None})
        if get_tool("probe_pure_read") is None:
            register_tool(
                name="probe_pure_read", description="纯只读探针",
                parameters={"type": "object", "properties": {}}, output="",
                risk_level="low", needs_confirmation=False,
                side_effect_free=True, source=src,
            )(lambda args: {"ok": True, "data": {"v": 1}, "error": None})
        server = MCPServer(gateway=gateway)
        listed = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = [t["name"] for t in listed["result"]["tools"]]
        assert "probe_pure_read" in names
        assert "probe_side_effect" not in names  # F15：有副作用不暴露
        refused = server.handle({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "probe_side_effect", "arguments": {}},
        })
        assert refused["result"]["isError"] is True
    finally:
        unregister_tools(src)


def test_firecrawl_rejects_credentialed_and_internal_urls(monkeypatch):
    from tools import firecrawl
    from tools.errors import ToolError

    calls = []
    monkeypatch.setattr(
        firecrawl.requests, "post",
        lambda *a, **k: calls.append((a, k)),
    )
    for bad in (
        "http://user:pass@example.com/private",
        "https://user@example.com/",
        "http://127.0.0.1:8000/admin",
        "http://192.168.1.1/router",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost:3000/",
        "http://nas.local/files",
    ):
        with pytest.raises(ToolError):
            firecrawl.scrape(bad)
    assert calls == []  # 一个都没发出去


def test_firecrawl_public_url_still_scrapes(monkeypatch):
    from tools import firecrawl

    monkeypatch.setattr(firecrawl, "_MIN_INTERVAL_SECONDS", 0)

    class _Resp:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {
                "success": True,
                "data": {
                    "markdown": "正文",
                    "metadata": {"sourceURL": "https://example.com/", "title": "t"},
                },
            }

    seen = {}

    def _post(url, json=None, timeout=None):
        seen["body"] = json
        return _Resp()

    monkeypatch.setattr(firecrawl.requests, "post", _post)
    out = firecrawl.scrape("https://example.com/article?x=1")
    assert out["markdown"] == "正文"
    assert seen["body"]["url"] == "https://example.com/article?x=1"


# ---------- 补修（2026-12-02 第二批）：F8 / F13 / F14 ----------

def test_timer_two_instances_do_not_overwrite(tmp_path):
    from tools.timers import TimerService

    path = tmp_path / "timers.json"
    svc_a = TimerService(path, autostart=False)
    svc_b = TimerService(path, autostart=False)
    svc_a.create("甲的定时器", 1893456000, {"type": "remind", "message": "a"})
    svc_b.create("乙的定时器", 1893456000, {"type": "remind", "message": "b"})
    # 盘上两条都在：后写的 B 没有把先写的 A 冲掉（F8）。
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    titles = {t["title"] for t in on_disk["timers"]}
    assert titles == {"甲的定时器", "乙的定时器"}
    # 新起一个实例恢复，两条都读得到。
    svc_c = TimerService(path, autostart=False)
    assert {t["title"] for t in svc_c.list()} == {"甲的定时器", "乙的定时器"}
    # B 保存后自己的视图也并上了 A 的那条。
    assert {t["title"] for t in svc_b.list()} == {"甲的定时器", "乙的定时器"}


def test_http_transport_rejects_mismatched_response_id(monkeypatch):
    from tools.errors import ToolError
    from tools.mcp.client import HttpTransport

    transport = HttpTransport("http://127.0.0.1:1/mcp", {})
    monkeypatch.setattr(transport, "_post", lambda payload: object())
    # 编号对不上（请求 1、响应 999）：弃用并报错，不许冒充结果（F13）。
    monkeypatch.setattr(
        transport, "_parse_response",
        lambda response: {"id": 999, "result": {"ok": True}},
    )
    with pytest.raises(ToolError):
        transport.request("tools/list")
    # 没有编号的响应同样不认。
    monkeypatch.setattr(
        transport, "_parse_response",
        lambda response: {"result": {"ok": True}},
    )
    with pytest.raises(ToolError):
        transport.request("tools/list")
    # 编号对得上（字符串形式也认）：正常返回 result。
    monkeypatch.setattr(
        transport, "_parse_response",
        lambda response: {"id": "3", "result": {"tools": []}},
    )
    assert transport.request("tools/list") == {"tools": []}


def test_registry_snapshot_pins_tool_version(gateway):
    from tools.tool_registry import snapshot_registry, tool_definitions

    src = "test:f14"
    name = "probe_versioned_tool"
    try:
        if get_tool(name) is None:
            register_tool(
                name=name, description="old",
                parameters={"type": "object", "properties": {}}, output="",
                risk_level="low", needs_confirmation=False,
                side_effect_free=True, source=src,
            )(lambda args: {"ok": True, "data": "old", "error": None})
        snapshot = snapshot_registry()
        defs = tool_definitions(snapshot)
        assert [d["function"]["description"] for d in defs if d["function"]["name"] == name] == ["old"]
        # 模拟热加载：注销旧的、同名登记新的实现。
        unregister_tools(src)
        register_tool(
            name=name, description="new",
            parameters={"type": "object", "properties": {}}, output="",
            risk_level="low", needs_confirmation=False,
            side_effect_free=True, source=src,
        )(lambda args: {"ok": True, "data": "new", "error": None})
        # 带快照执行：跑的还是旧实现，和模型手里的定义同一代（F14）。
        pinned = gateway.execute(name, {}, registry_snapshot=snapshot)
        assert pinned["decision"] == "ok" and pinned["result"]["data"] == "old"
        # 不带快照：按当前登记表，跑新实现。
        live = gateway.execute(name, {})
        assert live["decision"] == "ok" and live["result"]["data"] == "new"
        live_defs = tool_definitions()
        assert [d["function"]["description"] for d in live_defs if d["function"]["name"] == name] == ["new"]
    finally:
        unregister_tools(src)


def test_mcp_server_stdio_survives_gbk_stdio_encoding():
    """回归（2026-12-03 笔记本真实小测抓到的）：Windows 中文系统
    stdio 默认 GBK，工具描述里的 U+2212 等字符让 serve_stdio 写
    应答时 UnicodeEncodeError 把服务带崩。用 PYTHONIOENCODING=gbk
    在任何平台复现该环境：修复后服务把 stdio 重配成 UTF-8，
    initialize 与 tools/list 必须正常回、进程不许崩。"""
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "gbk"
    proc = subprocess.Popen(
        [sys.executable, "-m", "tools.mcp.server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, cwd=repo_root, env=env,
    )
    try:
        proc.stdin.write(
            b'{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}\n'
        )
        proc.stdin.write(
            b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n'
        )
        proc.stdin.write(
            b'{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}\n'
        )
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        list_line = proc.stdout.readline()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    err = proc.stderr.read().decode("utf-8", "replace")
    assert "UnicodeEncodeError" not in err
    init = json.loads(init_line.decode("utf-8"))
    assert init["id"] == 1
    listed = json.loads(list_line.decode("utf-8"))
    names = [t["name"] for t in listed["result"]["tools"]]
    assert "calculate" in names and "search" in names
