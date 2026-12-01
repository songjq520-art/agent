# tools/timer_tool.py（通用定时器工具登记层）
# 作用：把 tools/timers.py 的 TimerService 登记成模型工具
#   （create_timer / list_timers / pause_timer / resume_timer /
#   cancel_timer），工具层＋MCP 块件 3，2026-12-01。
# 口径：
#   - 服务绑定：web 启动时显式绑（状态放记忆库旁）；没绑时懒建
#     进程级默认服务（命令行入口），建不起来如实返回失败；
#   - create_timer 是 medium、不确认、会改东西、不可重跑——和
#     add_memory 同款（BOOS/模型明确要建才建）；它能挂的载荷
#     只有提醒和“安全子集”只读工具（服务的 create 会查，工具层
#     先查一遍给模型一个当场能懂的拒绝原因）；
#   - list_timers 只读 low；pause/resume/cancel 是 medium、
#     不确认（只动定时器本身，不动真实数据）。

from tools.timers import (
    ensure_default_timer_service,
    is_safe_timer_tool,
    parse_run_at,
)
from tools.tool_registry import get_tool, register_tool

_REGISTERED = False


def _service_or_error():
    # 显式绑定的服务（web 启动时绑的）优先；没绑时懒建进程级
    # 默认服务（命令行入口），保证工具在哪条入口都真的能用。
    try:
        service = ensure_default_timer_service()
    except Exception as exc:  # noqa: BLE001 - 建不起来如实报
        return None, {
            "ok": False,
            "data": None,
            "error": f"定时器服务启用失败：{exc}",
        }
    return service, None


def _public(timer):
    return {
        "id": timer["id"],
        "title": timer["title"],
        "run_at": timer.get("run_at_iso"),
        "repeat_seconds": timer.get("repeat_seconds"),
        "payload": timer.get("payload"),
        "status": timer["status"],
        "last_run_at": timer.get("last_run_at"),
        "last_result": timer.get("last_result"),
    }


def _run_create_timer(args):
    service, error = _service_or_error()
    if error is not None:
        return error
    args = args or {}
    run_at = parse_run_at(args.get("run_at"))
    if run_at is None and args.get("delay_seconds") is not None:
        import time

        try:
            run_at = time.time() + float(args["delay_seconds"])
        except (TypeError, ValueError):
            run_at = None
    tool_name = (args.get("tool_name") or "").strip()
    if tool_name:
        ok, reason = is_safe_timer_tool(tool_name)
        if not ok:
            return {"ok": False, "data": None, "error": reason}
        payload = {
            "type": "tool",
            "tool_name": tool_name,
            "args": args.get("tool_args") or {},
        }
    else:
        payload = {"type": "remind", "message": args.get("message") or ""}
    try:
        timer = service.create(
            title=args.get("title") or "",
            run_at=run_at,
            payload=payload,
            repeat_seconds=args.get("repeat_seconds"),
        )
    except ValueError as exc:
        return {"ok": False, "data": None, "error": str(exc)}
    return {"ok": True, "data": _public(timer), "error": None}


def _run_list_timers(args):
    service, error = _service_or_error()
    if error is not None:
        return error
    timers = [_public(t) for t in service.list()]
    return {"ok": True, "data": {"count": len(timers), "timers": timers}, "error": None}


def _status_change(method):
    def run(args):
        service, error = _service_or_error()
        if error is not None:
            return error
        try:
            timer = method(service, ((args or {}).get("timer_id") or "").strip())
        except ValueError as exc:
            return {"ok": False, "data": None, "error": str(exc)}
        return {"ok": True, "data": _public(timer), "error": None}

    return run


def _register_one(name, description, parameters, output, risk_level,
                  needs_confirmation, func, replay_safe, side_effect_free):
    if get_tool(name) is not None:
        return
    register_tool(
        name=name,
        description=description,
        parameters=parameters,
        output=output,
        risk_level=risk_level,
        needs_confirmation=needs_confirmation,
        tier2=False,
        replay_safe=replay_safe,
        side_effect_free=side_effect_free,
        timeout=60,
    )(func)


def register_timer_tools():
    """把定时器工具登记进注册表（重复调不报错，已登记就跳过）。"""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    _register_one(
        name="create_timer",
        description=(
            "新建一个定时器：到点提醒，或者到点自动调一个只读工具。"
            "时间给 run_at（ISO 时间，如 2026-12-02T09:00:00+08:00）"
            "或 delay_seconds（多少秒后）。repeat_seconds 给了就是周期"
            "任务（最短 60 秒）。提醒载荷：只给 title（可加 message）。"
            "工具载荷：给 tool_name 和 tool_args——只许 low 风险、"
            "不需确认、无副作用的只读工具（如 search、fetch_url、"
            "search_memories），要确认或会改东西的工具挂不上。"
            "返回建好的定时器（含 id）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1, "maxLength": 200},
                "run_at": {"type": "string", "maxLength": 64},
                "delay_seconds": {"type": "number", "minimum": 1, "maximum": 31536000},
                "repeat_seconds": {"type": "number", "minimum": 60, "maximum": 31536000},
                "message": {"type": "string", "maxLength": 1000},
                "tool_name": {"type": "string", "maxLength": 100},
                "tool_args": {"type": "object", "additionalProperties": True},
            },
            "required": ["title"],
        },
        output="成功时 data 是 {id, title, run_at, repeat_seconds, payload, status}；失败时 error 写原因。",
        risk_level="medium",
        needs_confirmation=False,
        func=_run_create_timer,
        replay_safe=False,
        side_effect_free=False,
    )
    _register_one(
        name="list_timers",
        description=(
            "列出全部定时器（id、标题、下次触发时间、周期、载荷、状态、"
            "上次触发结果）。看建了哪些定时器、提醒触发过没有时调它。"
        ),
        parameters={"type": "object", "properties": {}},
        output="成功时 data 是 {count, timers: [{id, title, run_at, repeat_seconds, payload, status, last_run_at, last_result}]}；失败时 error 写原因。",
        risk_level="low",
        needs_confirmation=False,
        func=_run_list_timers,
        replay_safe=True,
        side_effect_free=True,
    )
    for name, verb, method in (
        ("pause_timer", "暂停", lambda s, i: s.pause(i)),
        ("resume_timer", "恢复", lambda s, i: s.resume(i)),
        ("cancel_timer", "取消", lambda s, i: s.cancel(i)),
    ):
        _register_one(
            name=name,
            description=f"{verb}一条定时器（timer_id 从 list_timers 里拿）。只动定时器本身，不动真实数据。",
            parameters={
                "type": "object",
                "properties": {
                    "timer_id": {"type": "string", "minLength": 1, "maxLength": 64},
                },
                "required": ["timer_id"],
            },
            output="成功时 data 是改完的定时器记录；失败时 error 写原因。",
            risk_level="medium",
            needs_confirmation=False,
            func=_status_change(method),
            replay_safe=False,
            side_effect_free=False,
        )
