# tests/test_computer_investigation_20261216.py
# 隔离合成测试：复现并验收十二电脑只读排查九层根治（2026-12-16 工单）。
# 全部使用 tmp_path 虚构程序（NebulaSync / QuartzWorker / LoomDaemon / KestrelAgent）
# 与离线 mock provider，零真机路径、零真日志、零付费调用。

import copy
import json

import pytest

from providers.deepseek import DeepSeekProvider
from tasks.task_store import TaskStore
from tools.agent_loop import AgentLoop
from tools.audit import AuditLog
from tools.matter_approval import MatterApprovalStore
from tools.tool_gateway import ToolGateway
from tools.tool_registry import get_tool


def _tool_call(call_id, name, args):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _tool_resp(text="", tool_calls=None, reasoning=None, cost=0.001):
    return {
        "text": text,
        "tool_calls": tool_calls or [],
        "reasoning_content": reasoning,
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        "cost_usd": cost,
        "model": "deepseek-flash",
    }


class _ScriptedProvider:
    def __init__(self, model="deepseek-flash", script=None, final_script=None,
                 strict_reasoning_check=False):
        self.model = model
        self.script = list(script or [])
        self.final_script = list(final_script or [])
        self.tool_calls_log = []
        self.final_calls_log = []
        self.strict_reasoning_check = strict_reasoning_check

    def chat(self, prompt, ledger="chat", task_id=None, trace_id=None, thinking=None):
        return {"text": "translated", "usage": None, "cost_usd": 0.0, "model": self.model}

    def chat_with_tools(self, messages, tools, thinking="disabled", ledger="tool",
                        task_id=None, trace_id=None):
        if self.strict_reasoning_check and thinking == "enabled":
            DeepSeekProvider._check_reasoning_complete(messages)
        self.tool_calls_log.append(
            {
                "messages": copy.deepcopy(messages),
                "thinking": thinking,
                "tools": [t["function"]["name"] for t in (tools or [])],
            }
        )
        if not self.script:
            raise AssertionError("剧本已耗尽，模型仍继续请求工具")
        return dict(self.script.pop(0))

    def chat_messages(self, messages, ledger="chat", task_id=None, trace_id=None,
                      thinking=None, model=None, max_tokens=None):
        self.final_calls_log.append(
            {
                "messages": copy.deepcopy(messages),
                "thinking": thinking,
                "model": model,
                "max_tokens": max_tokens,
            }
        )
        if self.final_script:
            return dict(self.final_script.pop(0))
        return {"text": "兜底回答。", "usage": None, "cost_usd": 0.001, "model": self.model}


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.setenv("TWELVE_WORKSPACE", str(ws))
    store = TaskStore(file_path=str(tmp_path / "tasks.json"))
    audit = AuditLog(str(tmp_path / "audit.log"))
    matter_store = MatterApprovalStore(str(tmp_path / "matter_approvals.json"))
    gateway = ToolGateway(audit_log=audit, matter_store=matter_store)
    return {
        "tmp_path": tmp_path,
        "ws": ws,
        "store": store,
        "audit": audit,
        "matter_store": matter_store,
        "gateway": gateway,
    }


def test_repro_shallow_stop_after_finding_bin_without_checking_sibling_logs(env):
    """复现 1：程序在 bin、日志在同级 logs，模型找到 bin 就想停下反问，门禁必须拦住。"""
    app_root = env["tmp_path"] / "outside_apps" / "NebulaSync"
    bin_dir = app_root / "bin"
    logs_dir = app_root / "logs"
    bin_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)
    exe = bin_dir / "nebulasync.exe"
    exe.write_text("binary-placeholder", encoding="utf-8")
    log_file = logs_dir / "service.log"
    log_file.write_text("2026-12-16 ERROR: bind port 9443 failed\n", encoding="utf-8")

    # 仅测试门禁与状态时，让模型先通过 inspect_path_info 看 bin，然后企图直接交差；
    # 门禁提醒后，模型再查看父目录/同级 logs 并请求受控只读读取。
    provider = _ScriptedProvider(script=[
        _tool_resp(
            reasoning="先查已知目录。",
            tool_calls=[_tool_call("c1", "inspect_path_info", {"path": str(bin_dir), "include_siblings": False})],
        ),
        _tool_resp(
            reasoning="先停下。",
            text="我在 NebulaSync/bin 只看到可执行文件，暂时没找到日志，要我继续查还是告诉我日志在哪？",
        ),
        _tool_resp(
            reasoning="退到上一层看同级目录。",
            tool_calls=[_tool_call("c2", "inspect_path_info", {"path": str(app_root), "include_siblings": True})],
        ),
        _tool_resp(
            reasoning="发现同级 logs 目录，申请受控只读读取。",
            tool_calls=[_tool_call("c3", "inspect_read_external", {
                "action": "read_tail",
                "path": str(log_file),
                "scope_root": str(app_root),
            })],
        ),
        _tool_resp(
            reasoning="已经读到日志报错。",
            text=f"已在 {log_file} 查到报错：ERROR: bind port 9443 failed。",
        ),
    ])

    loop = AgentLoop(provider, gateway=env["gateway"], task_store=env["store"], search_service=object())
    out = loop.run("帮我查一下 NebulaSync 的日志报错")
    # 停在受控只读确认卡上（而不是在只看 bin 时提前结束！）
    assert out["mode"] == "waiting_approval", out
    assert out["approval"]["tool"] == "inspect_read_external"
    resolved = env["gateway"].resolve_approval(
        env["store"], out["task"]["task_id"], out["approval"]["approval_id"], "confirm"
    )
    assert resolved["decision"] == "ok"
    resumed = loop.run("帮我查一下 NebulaSync 的日志报错", resume_task=resolved["task"], pending_tool_result=resolved["result"])
    assert resumed["mode"] == "done"
    assert "bind port 9443 failed" in resumed["reply"]
    assert len(provider.tool_calls_log) >= 4


def test_repro_outside_workspace_structured_error_and_controlled_readonly_tool(env):
    """复现 2：文件工具对工作区外路径应返回结构化 OUTSIDE_WORKSPACE，且存在受控只读工具。"""
    outside_log = env["tmp_path"] / "outside_apps" / "QuartzWorker" / "logs" / "worker.log"
    outside_log.parent.mkdir(parents=True)
    outside_log.write_text("WARN: queue lag 120ms\n", encoding="utf-8")

    # 确保工具已注册
    AgentLoop(_ScriptedProvider(), gateway=env["gateway"], task_store=env["store"], search_service=object())
    out = env["gateway"].execute("read_file", {"path": str(outside_log)})
    assert out["decision"] == "ok"
    assert out["result"]["ok"] is False
    assert out["result"].get("error_code") == "OUTSIDE_WORKSPACE"

    assert get_tool("inspect_read_external") is not None


def test_repro_early_quit_blocked_when_no_logs_until_two_distinct_methods(env):
    """复现 3：真没有日志时，只查 1 个位置/1 种方法就说找不到会被硬门禁拦下。"""
    app_root = env["tmp_path"] / "outside_apps" / "QuartzWorker"
    (app_root / "bin").mkdir(parents=True)

    provider = _ScriptedProvider(script=[
        _tool_resp(
            reasoning="先看工作区文件。",
            tool_calls=[_tool_call("c1", "list_files", {"path": "."})],
        ),
        _tool_resp(
            reasoning="直接说没找到。",
            text="没有找到 QuartzWorker 的日志。",
        ),
        _tool_resp(
            reasoning="按提醒换第二种实质不同的方法查进程和启动任务。",
            tool_calls=[_tool_call("c2", "inspect_processes_and_tasks", {"query": "QuartzWorker"})],
        ),
        _tool_resp(
            reasoning="再查安装根目录元数据。",
            tool_calls=[_tool_call("c3", "inspect_path_info", {"path": str(app_root), "include_siblings": True})],
        ),
        _tool_resp(
            reasoning="确实没有日志，给出证据清单。",
            text=f"已用两种方法排查 QuartzWorker（{app_root}）：1) list_files 查工作区无日志；2) inspect_processes_and_tasks 与 inspect_path_info 查安装目录，仍未见日志目录；未覆盖系统事件日志。",
        ),
    ])

    loop = AgentLoop(provider, gateway=env["gateway"], task_store=env["store"], search_service=object())
    out = loop.run("帮我查一下 QuartzWorker 的日志在哪")
    assert out["mode"] == "done"
    assert out["tool_calls"] >= 2
    assert "QuartzWorker" in out["reply"]


def test_repro_followup_version_query_completes_without_card(env):
    """复现 4：查版本号等低风险只读元数据查询，走窄只读工具不弹确认卡。"""
    app_dir = env["tmp_path"] / "outside_apps" / "LoomDaemon"
    (app_dir / "bin").mkdir(parents=True)
    exe = app_dir / "bin" / "loomd.exe"
    exe.write_text("exe", encoding="utf-8")
    (app_dir / "VERSION").write_text("3.4.1\n", encoding="utf-8")

    provider = _ScriptedProvider(script=[
        _tool_resp(
            reasoning="用只读版本元信息工具查版本号。",
            tool_calls=[_tool_call("c1", "inspect_app_version", {"target": str(exe)})],
        ),
        _tool_resp(
            reasoning="拿到版本。",
            text="LoomDaemon 当前版本为 3.4.1。",
        ),
    ])
    loop = AgentLoop(provider, gateway=env["gateway"], task_store=env["store"], search_service=object())
    assert get_tool("inspect_app_version") is not None
    out = loop.run(f"帮我查一下 {exe} 的版本号")
    assert out["mode"] == "done"
    assert out["task"]["tool_calls"][0]["status"] == "ok"
    assert "3.4.1" in out["reply"]


def test_repro_investigation_enables_thinking_without_breaking_plain_history(env):
    """复现 5：电脑排查工具轮启用 thinking='enabled'，且带普通历史时不触发缺 reasoning_content 报错。"""
    app_dir = env["tmp_path"] / "outside_apps" / "KestrelAgent"
    (app_dir / "logs").mkdir(parents=True)
    log_file = app_dir / "logs" / "app.log"
    log_file.write_text("OK started\n", encoding="utf-8")

    provider = _ScriptedProvider(
        strict_reasoning_check=True,
        script=[
            _tool_resp(
                reasoning="思考后决定先查看目录元数据。",
                tool_calls=[_tool_call("c1", "inspect_path_info", {"path": str(app_dir), "include_siblings": True})],
            ),
            _tool_resp(
                reasoning="再申请读日志。",
                tool_calls=[_tool_call("c2", "inspect_read_external", {
                    "action": "read_tail", "path": str(log_file), "scope_root": str(app_dir),
                })],
            ),
            _tool_resp(
                reasoning="完成。",
                text="KestrelAgent 日志正常：OK started。",
            ),
        ],
    )
    history = [
        {"role": "user", "content": f"KestrelAgent 装在 {app_dir}"},
        {"role": "assistant", "content": "好的，我记住这个安装线索。"},
    ]
    loop = AgentLoop(provider, gateway=env["gateway"], task_store=env["store"], search_service=object())
    out = loop.run("帮我查一下 KestrelAgent 的日志", history=history)
    assert out["mode"] == "waiting_approval"
    assert provider.tool_calls_log[0]["thinking"] == "enabled"
    # 旧历史线索没有被吞掉
    assert any(
        str(app_dir) in (m.get("content") or "")
        for m in provider.tool_calls_log[0]["messages"]
    )
