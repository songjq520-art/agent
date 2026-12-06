# tests/test_matter_approval_20261206.py（按事确认测试）
# 作用：验 2026-12-06 BOOS 拍板的新规矩——确认从「按步确认」改成
#   「按事确认」：
#   ① 同一事项内，BOOS 点过一张卡之后，后续步骤（尤其只读探测）
#      不再重复建卡，直接执行；
#   ② 超范围/写删围栏外仍然拦（照旧建卡）；
#   ③ 不可逆（删记忆、彻底删文件）/对外发送（git push、上传类
#      命令）/外部 MCP 工具仍然拦。
# 全部离线：网关、任务存储、事项批准存储都指向 tmp_path 临时文件，
# 不调真实 API、不碰真实数据。测试工具名以 test_matter_ 开头，
# 登记只在模块导入时做一次。

import pytest

from tasks.task_store import TaskStore, make_task
from tools.audit import AuditLog
from tools.matter_approval import MatterApprovalStore, requires_fresh_confirmation
from tools.tool_gateway import ToolGateway
from tools.tool_registry import get_tool, register_tool

_PROBE_CALLS = []
_WRITE_CALLS = []


def _probe_fn(args):
    _PROBE_CALLS.append(dict(args))
    return {"ok": True, "data": {"probed": args.get("target")}, "error": None}


def _write_fn(args):
    _WRITE_CALLS.append(dict(args))
    return {"ok": True, "data": {"written": args.get("path")}, "error": None}


if get_tool("test_matter_probe") is None:
    register_tool(
        name="test_matter_probe",
        description="测试用的只读探测工具（要确认）。",
        parameters={
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
        },
        output="成功时 data 是 {probed}。",
        risk_level="medium",
        needs_confirmation=True,
        tier2=False,
        replay_safe=True,
        side_effect_free=True,
        timeout=60,
    )(_probe_fn)

if get_tool("test_matter_write") is None:
    register_tool(
        name="test_matter_write",
        description="测试用的围栏内写工具（要确认）。",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        output="成功时 data 是 {written}。",
        risk_level="medium",
        needs_confirmation=True,
        tier2=False,
        replay_safe=False,
        side_effect_free=False,
        timeout=60,
    )(_write_fn)


@pytest.fixture
def store(tmp_path):
    return TaskStore(file_path=str(tmp_path / "tasks.json"))


@pytest.fixture
def matter_store(tmp_path):
    return MatterApprovalStore(str(tmp_path / "matter_approvals.json"))


@pytest.fixture
def gateway(tmp_path, matter_store):
    return ToolGateway(
        audit_log=AuditLog(str(tmp_path / "audit.log")),
        matter_store=matter_store,
    )


def _confirm_first_card(store, gateway, tool_name, args, scope, call_id="call_1"):
    """走一遍完整的第一张卡：execute 建卡 → 存任务 → BOOS 点确认。
    返回 (task, resolved)。"""
    task = make_task(goal="测试事项", model="deepseek-flash")
    outcome = gateway.execute(
        tool_name, args,
        task_id=task["task_id"], trace_id=task["trace_id"],
        tool_call_id=call_id, matter_scope=scope,
    )
    assert outcome["decision"] == "needs_approval", outcome
    task["approval"] = outcome["approval"]
    task["status"] = "WAITING_APPROVAL"
    task["matter_scope"] = scope
    store.save(task)
    resolved = gateway.resolve_approval(
        store, task["task_id"], outcome["approval"]["approval_id"], "confirm",
    )
    assert resolved["decision"] == "ok", resolved
    return task, resolved


# ---------- ① 同一事项内第二步不再重复确认 ----------

def test_second_step_in_same_matter_skips_card(store, gateway, matter_store):
    """BOOS 点了第一张卡之后：同一作用域的第二步只读探测直接
    执行、不再建卡；围栏内的写步骤同样算事项内步骤。"""
    _PROBE_CALLS.clear()
    _WRITE_CALLS.clear()
    scope = "conv:matter-1"
    _confirm_first_card(store, gateway, "test_matter_probe", {"target": "第一步"}, scope)
    assert matter_store.has_grant(scope)
    assert _PROBE_CALLS == [{"target": "第一步"}]

    # 第二步：同样的探测，不同参数——不再建卡，直接执行。
    second = gateway.execute(
        "test_matter_probe", {"target": "第二步"},
        task_id="task-x", tool_call_id="call_2", matter_scope=scope,
    )
    assert second["decision"] == "ok", second
    assert second["matter_grant"] is True
    assert _PROBE_CALLS[-1] == {"target": "第二步"}

    # 围栏内的写步骤：也算事项内后续步骤，不再建卡。
    third = gateway.execute(
        "test_matter_write", {"path": "notes/a.txt"},
        task_id="task-x", tool_call_id="call_3", matter_scope=scope,
    )
    assert third["decision"] == "ok", third
    assert third["matter_grant"] is True
    assert _WRITE_CALLS == [{"path": "notes/a.txt"}]


def test_grant_does_not_leak_to_other_matter(store, gateway):
    """批准是按事项/对话作用域的：换一个作用域，照旧建卡。"""
    _PROBE_CALLS.clear()
    _confirm_first_card(
        store, gateway, "test_matter_probe", {"target": "x"}, "conv:matter-a",
    )
    other = gateway.execute(
        "test_matter_probe", {"target": "y"},
        task_id="task-y", tool_call_id="call_9", matter_scope="conv:matter-b",
    )
    assert other["decision"] == "needs_approval"
    assert _PROBE_CALLS == [{"target": "x"}]


def test_grant_survives_store_reopen(tmp_path, matter_store):
    """批准落盘：换一个存储实例（模拟服务重启）还认得出。"""
    matter_store.grant("conv:persist", note="approved via test_matter_probe")
    reopened = MatterApprovalStore(str(tmp_path / "matter_approvals.json"))
    assert reopened.has_grant("conv:persist")
    assert reopened.get("conv:persist")["note"] == "approved via test_matter_probe"


# ---------- ② 超范围 / 写删围栏外仍拦 ----------

def test_outside_fence_write_still_cards(store, gateway, matter_store, tmp_path, monkeypatch):
    """有了事项批准，写/删工作区外路径的命令仍然单独建卡。"""
    monkeypatch.setenv("TWELVE_WORKSPACE", str(tmp_path / "ws"))
    matter_store.grant("conv:fence")
    from tools.command_tool import register_command_tools

    register_command_tools()
    outcome = gateway.execute(
        "run_command", {"argv": ["rm", "/tmp/outside_fence_probe.txt"]},
        task_id="task-f", tool_call_id="call_f", matter_scope="conv:fence",
    )
    assert outcome["decision"] == "needs_approval", outcome
    # 对照：围栏外的只读探测（python 读一眼）算事项内步骤，判定为不需再问。
    assert requires_fresh_confirmation(
        {"name": "run_command", "source": "builtin"},
        {"argv": ["python", "-c", "print(open('/tmp/outside_fence_probe.txt').read())"]},
        workspace_root=str(tmp_path / "ws"),
    ) is None


def test_git_push_and_upload_still_card(store, gateway, matter_store):
    """对外发送：git push、带上传参数的 curl，有了批准仍单独确认
    （分类层判定）。"""
    matter_store.grant("conv:send")
    ws = "/workspace/root"
    assert requires_fresh_confirmation(
        {"name": "run_command", "source": "builtin"},
        {"argv": ["git", "push", "origin", "main"]},
        workspace_root=ws,
    )
    assert requires_fresh_confirmation(
        {"name": "run_command", "source": "builtin"},
        {"argv": ["curl", "-d", "a=b", "https://example.com"]},
        workspace_root=ws,
    )
    # 对照：普通只读命令不属于例外。
    assert requires_fresh_confirmation(
        {"name": "run_command", "source": "builtin"},
        {"argv": ["git", "status"]},
        workspace_root=ws,
    ) is None


# ---------- ③ 不可逆 / 外部工具仍拦 ----------

def test_irreversible_and_external_still_need_fresh_confirmation():
    """删记忆、彻底删文件、外部 MCP 工具：永远单独确认。"""
    assert requires_fresh_confirmation(
        {"name": "delete_memory", "source": "builtin"}, {},
    )
    assert requires_fresh_confirmation(
        {"name": "delete_memories", "source": "builtin"}, {},
    )
    assert requires_fresh_confirmation(
        {"name": "delete_file", "source": "builtin"},
        {"path": "a.txt", "permanent": True},
    )
    # 对照：进回收站的删（能找回）不算不可逆。
    assert requires_fresh_confirmation(
        {"name": "delete_file", "source": "builtin"},
        {"path": "a.txt", "permanent": False},
    ) is None
    assert requires_fresh_confirmation(
        {"name": "some_external_tool", "source": "mcp:whatever"}, {},
    )
    # 对照：普通围栏内写不属于例外。
    assert requires_fresh_confirmation(
        {"name": "write_file", "source": "builtin"}, {"path": "a.txt"},
    ) is None


def test_permanent_delete_still_cards_with_grant(store, gateway, matter_store, tmp_path, monkeypatch):
    """网关层实证：有了事项批准，彻底删文件仍然建卡、不执行。"""
    monkeypatch.setenv("TWELVE_WORKSPACE", str(tmp_path / "ws"))
    (tmp_path / "ws").mkdir()
    target = tmp_path / "ws" / "gone.txt"
    target.write_text("x", encoding="utf-8")
    matter_store.grant("conv:perm")
    from tools.file_tool import register_file_tools

    register_file_tools()
    outcome = gateway.execute(
        "delete_file", {"path": "gone.txt", "permanent": True},
        task_id="task-p", tool_call_id="call_p", matter_scope="conv:perm",
    )
    assert outcome["decision"] == "needs_approval", outcome
    assert target.exists()  # 没执行，文件还在
