# tools/ticket_tool.py（任务工单工具登记层）
# 作用：把 tasks/ticket_store.py 的 TicketStore 登记成模型工具
#   （create_task / list_tasks / get_task / update_task_status /
#   add_task_note / claim_task / release_task），Paperclip
#   借鉴②③，2026-12-02。
# 口径（和 timer_tool 同款）：
#   - 存储绑定：进程级单例；状态文件可用环境变量
#     SHIER_TICKETS_STATE 指定，没指定放仓库 tasks/tickets.json；
#   - 读工具（list_tasks / get_task）：low、不确认、无副作用；
#   - 写工具（建单/改状态/备注/认领/释放）：low、不确认、如实标
#     side_effect_free=False、replay_safe=False——它们只动工单
#     本身，不动真实业务数据，所以不用确认卡，但重跑会重复
#     建单/重复备注，不许当只读放行；
#   - MCP server 暴露面只认 low＋不确认＋无副作用，写工具天然
#     进不去暴露面（server.py 的 exposed_tools 把关），只有
#     list_tasks / get_task 会被对外暴露。

import os
import threading
from pathlib import Path

from tasks.ticket_store import TicketStore
from tools.tool_registry import get_tool, register_tool

_REGISTERED = False
_STORE = None
_STORE_LOCK = threading.Lock()


def set_ticket_store(store):
    """显式绑定工单存储（web 启动/测试时用），返回绑好的存储。"""
    global _STORE
    with _STORE_LOCK:
        _STORE = store
    return store


def ensure_default_ticket_store():
    """没显式绑定时懒建进程级默认存储：状态文件在环境变量
    SHIER_TICKETS_STATE 指定的位置，没指定就放仓库 tasks/
    tickets.json。显式绑定的永远优先。"""
    global _STORE
    with _STORE_LOCK:
        if _STORE is not None:
            return _STORE
        state_path = os.environ.get("SHIER_TICKETS_STATE")
        if not state_path:
            state_path = str(
                Path(__file__).resolve().parent.parent
                / "tasks" / "tickets.json"
            )
        _STORE = TicketStore(state_path)
        return _STORE


def _store_or_error():
    try:
        return ensure_default_ticket_store(), None
    except Exception as exc:  # noqa: BLE001 - 建不起来如实报
        return None, {"ok": False, "data": None, "error": f"工单存储启用失败：{exc}"}


def _public(ticket):
    if ticket is None:
        return None
    return {
        "id": ticket["id"],
        "title": ticket["title"],
        "why": ticket.get("why"),
        "status": ticket["status"],
        "assignee": ticket.get("assignee"),
        "plan": ticket.get("plan") or "",
        "blockers": ticket.get("blockers") or [],
        "claim": ticket.get("claim"),
        "history": ticket.get("history") or [],
        "created_at": ticket.get("created_at"),
        "updated_at": ticket.get("updated_at"),
    }


def _run_create_task(args):
    store, error = _store_or_error()
    if error is not None:
        return error
    args = args or {}
    why = {
        "goal_ref": args.get("goal_ref") or "",
        "reason": args.get("why") or "",
    }
    try:
        ticket = store.create(
            title=args.get("title") or "",
            why=why,
            plan=args.get("plan") or "",
            actor=args.get("actor") or None,
        )
    except ValueError as exc:
        return {"ok": False, "data": None, "error": str(exc)}
    return {"ok": True, "data": _public(ticket), "error": None}


def _run_list_tasks(args):
    store, error = _store_or_error()
    if error is not None:
        return error
    args = args or {}
    tickets = [
        _public(t)
        for t in store.list(
            status=args.get("status") or None,
            assignee=args.get("assignee") or None,
        )
    ]
    return {"ok": True, "data": {"count": len(tickets), "tasks": tickets}, "error": None}


def _run_get_task(args):
    store, error = _store_or_error()
    if error is not None:
        return error
    ticket_id = ((args or {}).get("task_id") or "").strip()
    ticket = store.get(ticket_id)
    if ticket is None:
        return {"ok": False, "data": None, "error": f"没有这张工单：{ticket_id}"}
    return {"ok": True, "data": _public(ticket), "error": None}


def _run_update_task_status(args):
    store, error = _store_or_error()
    if error is not None:
        return error
    args = args or {}
    try:
        ticket = store.update_status(
            ((args.get("task_id") or "").strip()),
            (args.get("status") or "").strip(),
            actor=args.get("actor") or None,
            note=args.get("note") or None,
        )
    except ValueError as exc:
        return {"ok": False, "data": None, "error": str(exc)}
    return {"ok": True, "data": _public(ticket), "error": None}


def _run_add_task_note(args):
    store, error = _store_or_error()
    if error is not None:
        return error
    args = args or {}
    try:
        ticket = store.add_note(
            ((args.get("task_id") or "").strip()),
            args.get("note") or "",
            actor=args.get("actor") or None,
        )
    except ValueError as exc:
        return {"ok": False, "data": None, "error": str(exc)}
    return {"ok": True, "data": _public(ticket), "error": None}


def _claim_or_release(method_name):
    def run(args):
        store, error = _store_or_error()
        if error is not None:
            return error
        args = args or {}
        try:
            result = getattr(store, method_name)(
                ((args.get("task_id") or "").strip()),
                ((args.get("worker_id") or "").strip()),
            )
        except ValueError as exc:
            return {"ok": False, "data": None, "error": str(exc)}
        data = {
            "ok": result["ok"],
            "holder": result.get("holder"),
            "claim_expires_at": result.get("claim_expires_at"),
            "task": _public(result.get("ticket")),
        }
        return {
            "ok": result["ok"],
            "data": data,
            "error": None if result["ok"] else result.get("reason"),
        }

    return run


def _register_one(name, description, parameters, output, func,
                  replay_safe, side_effect_free):
    if get_tool(name) is not None:
        return
    register_tool(
        name=name,
        description=description,
        parameters=parameters,
        output=output,
        risk_level="low",
        needs_confirmation=False,
        tier2=False,
        replay_safe=replay_safe,
        side_effect_free=side_effect_free,
        timeout=60,
    )(func)


def register_ticket_tools():
    """把工单工具登记进注册表（重复调不报错，已登记就跳过）。"""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    _register_one(
        name="create_task",
        description=(
            "新建一张任务工单。必须带「为什么」：goal_ref 是这活挂的"
            "目标（如 goal:agent-2 或一句话目标名），why 是为什么干"
            "这活——两样缺一不许建单。可带 plan（打算怎么做）。"
            "返回建好的工单（含 id）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1, "maxLength": 200},
                "goal_ref": {"type": "string", "minLength": 1, "maxLength": 200},
                "why": {"type": "string", "minLength": 1, "maxLength": 1000},
                "plan": {"type": "string", "maxLength": 2000},
                "actor": {"type": "string", "maxLength": 64},
            },
            "required": ["title", "goal_ref", "why"],
        },
        output="成功时 data 是工单 {id, title, why, status, assignee, plan, blockers, claim, history, created_at, updated_at}；失败时 error 写原因。",
        func=_run_create_task,
        replay_safe=False,
        side_effect_free=False,
    )
    _register_one(
        name="list_tasks",
        description=(
            "列出任务工单（可按 status、assignee 过滤）。看现在有"
            "哪些活、谁在干、卡在哪时调它。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["open", "claimed", "in_progress", "blocked", "done", "cancelled"],
                },
                "assignee": {"type": "string", "maxLength": 64},
            },
        },
        output="成功时 data 是 {count, tasks: [工单, ...]}；失败时 error 写原因。",
        func=_run_list_tasks,
        replay_safe=True,
        side_effect_free=True,
    )
    _register_one(
        name="get_task",
        description="按 task_id 看一张工单的全部内容（为什么、计划、卡点、认领、历史）。",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["task_id"],
        },
        output="成功时 data 是工单；没有这张单时 error 写明。",
        func=_run_get_task,
        replay_safe=True,
        side_effect_free=True,
    )
    _register_one(
        name="update_task_status",
        description=(
            "改工单状态：open / in_progress / blocked / done / "
            "cancelled（claimed 不许直接设，要走 claim_task 认领）。"
            "改成 done/cancelled 时认领自动释放。可带 note 说明"
            "原因，进工单历史。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1, "maxLength": 64},
                "status": {
                    "type": "string",
                    "enum": ["open", "in_progress", "blocked", "done", "cancelled"],
                },
                "note": {"type": "string", "maxLength": 1000},
                "actor": {"type": "string", "maxLength": 64},
            },
            "required": ["task_id", "status"],
        },
        output="成功时 data 是改完的工单；失败时 error 写原因。",
        func=_run_update_task_status,
        replay_safe=False,
        side_effect_free=False,
    )
    _register_one(
        name="add_task_note",
        description="给工单加一条备注（进展、卡点、运行记录都行），记进工单历史，带时间戳。",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1, "maxLength": 64},
                "note": {"type": "string", "minLength": 1, "maxLength": 2000},
                "actor": {"type": "string", "maxLength": 64},
            },
            "required": ["task_id", "note"],
        },
        output="成功时 data 是加完备注的工单；失败时 error 写原因。",
        func=_run_add_task_note,
        replay_safe=False,
        side_effect_free=False,
    )
    _register_one(
        name="claim_task",
        description=(
            "认领一张工单（worker_id 写自己是谁，如 shier/guifei/"
            "eleven）。一张单同一时间只许一个 worker 认领：被别人"
            "占着会失败并告诉你占用者是谁、何时到期；原认领过期"
            "后可以接管（工单历史留痕）。认领默认 30 分钟有效，"
            "长活再调一次续期。开工前先认领，防三方抢同一件活。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1, "maxLength": 64},
                "worker_id": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["task_id", "worker_id"],
        },
        output="成功时 data.ok=True 并带到期时间；失败时 error 写原因，data.holder 是占用者。",
        func=_claim_or_release("claim_task"),
        replay_safe=False,
        side_effect_free=False,
    )
    _register_one(
        name="release_task",
        description=(
            "释放自己对一张工单的认领（worker_id 必须和认领时"
            "一致；认领已过期的僵尸锁谁都能清）。释放后工单若是"
            "claimed 状态会回到 open。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1, "maxLength": 64},
                "worker_id": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["task_id", "worker_id"],
        },
        output="成功时 data.ok=True；失败时 error 写原因。",
        func=_claim_or_release("release_task"),
        replay_safe=False,
        side_effect_free=False,
    )
