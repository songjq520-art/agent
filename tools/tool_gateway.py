# tools/tool_gateway.py（工具网关）
# 作用：模型调工具的唯一入口。所有工具调用都走这里，不走直通车。
# 原理：按顺序过六道关——登记检查 → 参数校验 → 权限检查 →
#       确认检查 → 执行 → 结果格式检查；每一步的结果都记审计日志。
#       执行那关：无副作用的工具（side_effect_free=True，如搜索）按登记的
#       timeout 掐表（线程跑、超时只算“等不及了”，结果未知——见
#       _run_with_timeout）；会改东西的工具同步执行，不走线程超时
#       （线程杀不掉，超时后后台还会接着跑，等于一次调用可能改两次）；
#       注意超时跑法看的是 side_effect_free，不是 replay_safe——
#       “能重复执行”和“什么都不改”是两个意思，不能互相代替。
#       （见 can_replay：只读的能重跑，会改东西的执行过一次就绝不
#       再执行，恢复时一律喂存下来的结果）。
#       预算不由网关拦：工具执行本身不直接花钱，花的钱是模型每一轮
#       的调用费，已经在 providers 里按账本记了（工具循环传
#       ledger="tool"）；网关只负责“该不该跑、跑没跑成”，绝不因为
#       预算拦住一次已经确认过的执行（用户 定的规矩：到 $5 提醒，
#       永不自动停——网关这里连提醒都不发，提醒只在记账时发一次）。
# 关系：tools/agent_loop.py 调 execute() 跑工具；
#       web/server.py 的确认接口调 resolve_approval() 完成确认后执行；
#       工具定义和风险等级来自 tools/tool_registry.py；
#       审计写 tools/audit.py 的 AuditLog；确认状态存 tasks/task_store.py。
# 确认流程（两步走）：模型想调一个要确认的工具时，execute() 不执行，
#       只返回 needs_approval + 一条确认记录（approval_id、工具名、
#       完整参数 + 参数 sha256）；循环把任务存盘、把确认卡推给 用户；
#       用户 点了确认后，resolve_approval() 用 TaskStore.cas 原子抢占，
#       只执行存着的那份参数——页面新传来的参数一律不认，
#       这样中途改参数、重复点确认都执行不了第二次。
#       确认执行完马上把结果存盘：对应的 tool_calls 记录改成最终状态
#       （ok/failed），工具结果也存进任务（pending_tool_result），
#       恢复时优先读存下来的结果；执行之前先把记录写成“执行中”
#       （executing，带幂等键 approval_id），和抢占状态放在同一次
#       CAS 里存盘——这样执行完、存盘前进程崩了，盘上也留着
#       executing，恢复时认得出“执行过了、结果丢了”，绝不重执行。
#       四种状态：没记录 / waiting_approval = 还没执行；
#       executing = 执行中，或者执行完了、结果还没存上；
#       ok/failed = 执行完了、结果也存好了。
# 按事确认（2026-12-06，用户 拍板，取代原来的逐步确认口径）：
#       用户 点一张卡并执行成功后，网关按卡上的事项作用域
#       （matter_scope）登记一条事项批准；同一作用域内后续要确认
#       的调用不再逐步建卡，直接执行并标 matter_grant——只有四种
#       例外（超范围、写/删围栏外、不可逆、对外发送/花钱/下承诺）
#       才照旧建卡，判定在 tools/matter_approval.py。拿不准算不算
#       范围内时按在范围内执行，事后由循环提醒模型在汇报里写明。
#       批准只顶一轮（用户 追加拍板）：作用域由循环绑到本轮任务
#       （对话 id 只作隔离键＋task_id，见 tools/agent_loop.py 的
#       round_scope 接线），任务结束循环就撤掉；下一轮是新作用域，
#       必须重新确认。

import contextvars
import json
import math
import os
import re
import threading
from pathlib import Path

from tasks.task_store import approval_expired, approval_sha256, make_approval
from tools.audit import AuditLog
from tools.matter_approval import (
    MatterApprovalStore,
    default_store_path,
    requires_fresh_confirmation,
)
from tools.permissions import (
    is_broad_external_root,
    is_sensitive_external_path,
    is_strict_readonly_command,
)
from tools.tool_registry import get_tool

# 参数校验支持的 JSON Schema 类型（第一版只用得到这些，够搜索工具用了；
# 第二批工具需要更多类型时再加，不要提前造一堆用不上的）。
_SCHEMA_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _matches_type(value, name):
    """值是否命中某个 JSON Schema 类型名。integer/number 先排除
    bool（True 是 int 的子类，不能蒙混成整数/数字）。"""
    if name in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _SCHEMA_TYPES[name])


def _check_value(value, schema, where):
    """按一份 JSON Schema 校验一个值。返回错误原因字符串，通过返回 ""。

    只校验第一版用得到的约束：type（单个或联合类型列表）、enum、
    minimum / maximum、minLength / maxLength、minItems / maxItems、
    items（数组元素子 schema）、required（对象内）、
    properties（对象内，未知字段直接报错，模型不能自造参数）。
    注意：JSON 里的 true/false 在 Python 里是 bool 的实例，
    而 bool 又是 int 的子类——校验 integer 和 number 时都要先把
    bool 排除掉，不然 True 会被当成整数 1（或数字 1.0）蒙混过去。
    """
    expected = schema.get("type")
    if expected:
        # type 可以是单个字符串，也可以是联合类型列表（JSON Schema
        # 正式写法，如 ["string", "null"]，外部 MCP 工具常带）。
        # 旧代码拿 list 直接查 _SCHEMA_TYPES 抛 TypeError 崩网关
        # （letter36 评审未编号项），这里统一成名单处理。
        if isinstance(expected, list):
            names = expected
        elif isinstance(expected, str):
            names = [expected]
        else:
            return f"{where} 的类型 {expected!r} 不支持校验"
        if not names or any(
            not isinstance(n, str) or n not in _SCHEMA_TYPES for n in names
        ):
            return f"{where} 的类型 {expected!r} 不支持校验"
        if len(names) == 1:
            name = names[0]
            python_type = _SCHEMA_TYPES[name]
            if name == "integer" and isinstance(value, bool):
                return f"{where} 应为整数，不能是 true/false"
            if name == "number" and isinstance(value, bool):
                return f"{where} 应为数字，不能是 true/false"
            if not isinstance(value, python_type):
                return f"{where} 应为 {name}，实际是 {type(value).__name__}"
            if (
                name in ("integer", "number")
                and isinstance(value, float)
                and not math.isfinite(value)
            ):
                # NaN / Infinity / -Infinity 都是 float，会通过上面的类型检查；
                # NaN 和任何数比大小都是 False，minimum / maximum 也拦不住它，
                # 必须在这里直接拒掉（GPT 第一轮审查 P2）。
                return f"{where} 应为有限数字，不能是 NaN 或 Infinity"
        else:
            matched = [n for n in names if _matches_type(value, n)]
            if not matched:
                return (
                    f"{where} 应为 {' 或 '.join(names)}，"
                    f"实际是 {type(value).__name__}"
                )
            if (
                any(n in ("integer", "number") for n in matched)
                and isinstance(value, float)
                and not math.isfinite(value)
            ):
                return f"{where} 应为有限数字，不能是 NaN 或 Infinity"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} 只认 {schema['enum']} 里的值，不是 {value!r}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{where} 不能小于 {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{where} 不能大于 {schema['maximum']}"
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return f"{where} 太短，至少 {schema['minLength']} 个字符"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return f"{where} 太长，最多 {schema['maxLength']} 个字符"
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            return f"{where} 至少要有 {schema['minItems']} 项"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return f"{where} 最多只能有 {schema['maxItems']} 项"
        # items 子 schema：逐个元素递归校验（旧代码完全不看 items，
        # 元素类型不对也放行——letter36 评审未编号项）。
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for index, item in enumerate(value):
                error = _check_value(item, items_schema, f"{where}[{index}]")
                if error:
                    return error
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        # additionalProperties: true 是 JSON Schema 的正式写法，表示
        # 这个对象收任意键（比如定时器的 tool_args——它装的是另一个
        # 工具的参数，登记时没法预先列全）。只有显式写了 true 才放行，
        # 没写的对象照旧严格拒绝未知键（2026-12-01 工具层块加）。
        if schema.get("additionalProperties") is not True:
            for key in value:
                if key not in properties:
                    return f"{where} 里有多余参数 {key!r}，工具定义里没有它"
        for key in schema.get("required") or []:
            if key not in value:
                return f"{where} 缺少必填参数 {key!r}"
        for key, sub_schema in properties.items():
            if key in value:
                error = _check_value(value[key], sub_schema, f"{where}.{key}")
                if error:
                    return error
    return ""


def validate_args(args, parameters_schema):
    """按工具登记的 parameters（JSON Schema）校验模型传来的参数。
    返回错误原因字符串，通过返回 ""。args 不是字典时直接报错。"""
    if not isinstance(args, dict):
        return "工具参数应为对象（字典），不是别的类型"
    schema = parameters_schema or {"type": "object", "properties": {}}
    return _check_value(args, schema, "参数")


def _validate_result_envelope(result, tool_name):
    """校验工具返回的包络：必须是字典，带 "ok"（布尔值）。
    ok 为 True 时要有 "data"；ok 为 False 时要有 "error"（字符串）。
    形状不对的返回直接按执行失败处理，不把脏结果喂给模型。"""
    if not isinstance(result, dict):
        return f"工具 {tool_name} 返回的不是字典，无法使用"
    if "ok" not in result or not isinstance(result["ok"], bool):
        return f"工具 {tool_name} 返回里没有 ok（应为 true/false）"
    if result["ok"] and "data" not in result:
        return f"工具 {tool_name} 成功了却没给 data"
    if not result["ok"] and not isinstance(result.get("error"), str):
        return f"工具 {tool_name} 失败了却没给 error（字符串）"
    return ""


def _run_with_timeout(func, args, timeout):
    """按登记的超时秒数跑一次工具函数：线程跑、主线程等 timeout 秒。

    注意：这只是“等待超时”，不是“硬超时”——超时的线程杀不掉，
    会在后台跑完自己结束，主线程只是不等它了。所以超时返回不等
    于工具没执行：工具可能晚几秒就成功了，也可能正在改东西。
    超时时返回 ok=False + timeout=True（结果未知），调用方不许把它
    当成普通失败、不许自动重试（见 tools/agent_loop.py）。
    工作线程里跑 func 之前，先把调用方的上下文拷过去
    （contextvars.copy_context），这样线程里也能读到循环绑的
    搜索服务等上下文绑定——新线程默认是空上下文，不拷就读不到。
    Windows 上 signal 那套行不通，所以用线程，笔记本和 Linux
    都能跑。timeout 不是正数时按 60 秒算。
    工具函数自己抛的错原样抛出去，由调用方按执行失败记。"""
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        timeout = 60.0
    if timeout <= 0:
        timeout = 60.0
    box = {}

    def _target():
        try:
            box["result"] = func(args)
        except Exception as exc:  # noqa: BLE001 - 记下来由主线程处理
            box["error"] = exc

    # 把调用方的上下文拷进工作线程：func 里读到的 ContextVar
    # （比如搜索服务）才和主线程是同一份绑定。
    ctx = contextvars.copy_context()
    worker = threading.Thread(target=lambda: ctx.run(_target), daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return {
            "ok": False,
            "data": None,
            "error": (
                f"工具执行超时（超过 {timeout:g} 秒还没返回）：这只是等不及了，"
                "结果未知，执行可能仍在后台继续——不要当成没执行，"
                "也不要重复调用。"
            ),
            "timeout": True,
        }
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _reset_executing_record(current, tool_call_id, status):
    """把一条 executing 记录改回 waiting_approval（确认后执行没跑成时用）：
    工具根本没执行，不能留着 executing——不然恢复时会把它当成
    “执行过了、结果丢了”，这张卡就再也执行不了了。
    状态和记录改在同一次 CAS 里，不分开写。"""
    current = {**current, "status": status}
    records = list(current.get("tool_calls") or [])
    for rec in records:
        if rec.get("tool_call_id") == tool_call_id and rec.get("status") == "executing":
            rec["status"] = "waiting_approval"
            rec.pop("idempotency_key", None)
    current["tool_calls"] = records
    return current


class ToolGateway:
    """工具网关：模型调工具的唯一入口。

    参数 audit_log：AuditLog 实例，不传时用默认路径
    （工作区下的 .audit/audit.log，和 tools/cli.py 同一个位置）。
    """

    def __init__(self, audit_log=None, matter_store=None):
        self.audit_log = audit_log or AuditLog(_default_audit_path())
        # 按事确认（2026-12-06，用户 拍板）：事项批准的存取。
        # 不传时用默认文件（工作区 .audit/matter_approvals.json）；
        # 测试传临时文件，不碰真实数据。
        self.matter_store = matter_store or MatterApprovalStore(default_store_path())

    def can_replay(self, tool_name, registry_snapshot=None):
        """这工具能不能重复执行同一份参数（登记的 replay_safe）。

        重复执行规则：只读操作（replay_safe=True，如搜索）可以再执行一次；
        会改东西的操作（replay_safe=False，如写文件）执行过一次就绝不
        再执行——恢复/续跑时模型又发同一条调用（同一个 tool_call_id），
        循环直接拒绝，不执行（见 tools/agent_loop.py 的 _execute_one）。
        恢复时一律喂存下来的结果，不重执行。没登记的工具一律按不能
        重跑处理（宁可不跑，不可错跑）。
        registry_snapshot 传了就按快照查（与 execute 同一代，F14）。"""
        tool = (
            registry_snapshot.get(tool_name)
            if registry_snapshot is not None
            else get_tool(tool_name)
        )
        if tool is None:
            return False
        return bool(tool.get("replay_safe", False))

    # ---------- 执行入口 ----------

    def execute(self, tool_name, args, task_id=None, trace_id=None,
                tool_call_id=None, confirmed=False, run_id=None,
                registry_snapshot=None, matter_scope=None, turn_context=None):
        """执行一次工具调用，返回决定字典：
        {"decision": "ok" / "rejected" / "needs_approval",
         "result": 工具返回（ok 时才有）,
         "reason": 拒绝或失败的原因（ok 时为 ""）,
         "approval": 确认记录（needs_approval 时才有）,
         "matter_grant": 这次是不是按事项批准直接执行的（bool）}。

        参数 matter_scope（按事确认，2026-12-06）：本次调用所属的
        本轮作用域（循环按 round_scope 绑到本轮任务：对话 id 只作
        隔离键的一部分＋本轮 task_id；不传时用 task_id 兜底，同样
        只顶这一轮）。这个作用域里已有 用户 批准的事项时，
        要确认的工具不再逐步建卡——直接执行并在返回里标
        matter_grant=True（循环会提醒模型在汇报里写明）；只有
        requires_fresh_confirmation 认定的四种例外（超范围、写/删
        围栏外、不可逆、对外发送/花钱/下承诺）以及 readonly_inspect
        作用域边界才照旧建卡。见 tools/matter_approval.py。

        参数 turn_context：可信的当轮请求上下文（来自循环对主人原话的分类，
        绝不取自模型参数），仅用于在主人明确要求低风险只读元数据查询时，
        让严格只读 Tier 0 命令免重复弹卡。
        """
        extra = {"task_id": task_id or "", "trace_id": trace_id or ""}

        # 48 号：搜索调用的审计里记下查询词（连同日期范围），以后查
        # “词写错了还是结果乱了”有据可查；审计落盘前会给密钥打码，
        # 查询词是用户的问题原文，不含密钥。
        if tool_name == "search":
            extra["args"] = args
        elif tool_name.startswith("inspect_") and isinstance(args, dict):
            # 受控只读审计：记目标路径、批准范围、操作类型，绝不记文件内容原文
            extra["target_path"] = str(args.get("path") or args.get("target") or "")
            if args.get("scope_root"):
                extra["scope_root"] = str(args.get("scope_root"))
            if args.get("action"):
                extra["action"] = str(args.get("action"))

        # 第 1 关：登记检查——没登记的工具一律不执行。
        # 带快照的任务按快照查（F14）：快照里没有就是这个任务的
        # 定义里没有，哪怕现在登记表里已经有了也不许执行。
        tool = (
            registry_snapshot.get(tool_name)
            if registry_snapshot is not None
            else get_tool(tool_name)
        )
        if tool is None:
            reason = f"未登记的工具：{tool_name}，不能执行。"
            self._audit(tool_name, "execute", False, reason, extra)
            return {"decision": "rejected", "result": None, "reason": reason, "approval": None}

        # 第 2 关：参数校验——按登记的 parameters（JSON Schema）逐项校验。
        error = validate_args(args, tool["parameters"])
        if error:
            reason = f"工具 {tool_name} 的参数不对：{error}。"
            self._audit(tool_name, "execute", False, reason, extra)
            return {"decision": "rejected", "result": None, "reason": reason, "approval": None}

        # 第 3 关：权限检查——第二级禁令（tier2）永远不执行，哪怕确认过；
        #   高风险（high）第一版也不执行（高风险的定义就是“危险操作，
        #   永远不跑”，见 tool_registry.py）。
        if tool["tier2"]:
            reason = f"工具 {tool_name} 在第二级禁令里，永远不执行。"
            self._audit(tool_name, "execute", False, reason, extra)
            return {"decision": "rejected", "result": None, "reason": reason, "approval": None}
        if tool["risk_level"] == "high":
            reason = f"工具 {tool_name} 是高风险操作，第一版不执行。"
            self._audit(tool_name, "execute", False, reason, extra)
            return {"decision": "rejected", "result": None, "reason": reason, "approval": None}

        # 第 3.5 关：确认前校验（57 号 precheck）——登记了 precheck 的工具，
        #   在建确认卡之前和执行之前各验一次。precheck 只读、不改库：
        #   返回 (error, augment)，error 非空时拒绝这次调用（不建卡、
        #   不执行，错误直接回给模型，让它重新列出再动手）；通过时
        #   augment 里的程序算好的字段补进参数（确认卡上原样显示）。
        #   校验本身出错也按拒绝处理——验不出来就别建卡，宁可不删，
        #   不可删错。augment 的键必须在工具登记的参数里，否则重验
        #   参数时会被“多余参数”拦住（等于这次校验没通过）。
        precheck = tool.get("precheck")
        if precheck is not None:
            try:
                precheck_error, precheck_augment = precheck(args)
            except Exception as exc:  # noqa: BLE001 - 校验出错按拒绝处理
                precheck_error = f"确认前校验出错：{exc}"
                precheck_augment = None
            if precheck_error:
                self._audit(
                    tool_name, "rejected", False,
                    f"确认前校验没通过：{precheck_error}", extra,
                )
                return {
                    "decision": "rejected",
                    "result": None,
                    "reason": precheck_error,
                    "approval": None,
                }
            if precheck_augment:
                args = {**args, **precheck_augment}
                error = validate_args(args, tool["parameters"])
                if error:
                    reason = f"工具 {tool_name} 的参数不对：{error}。"
                    self._audit(tool_name, "rejected", False, reason, extra)
                    return {
                        "decision": "rejected",
                        "result": None,
                        "reason": reason,
                        "approval": None,
                    }

        # 第 4 关：确认检查——要确认的工具，没确认就不执行，只返回确认记录。
        # 按事确认（2026-12-06）：作用域里已有 用户 批准的事项、且这一步
        # 不属于四种例外时，不再逐步建卡，直接往下执行（matter_grant_used
        # 记下来，审计和返回里都标明）。作用域不传时用 task_id 兜底：
        # 同一轮任务里 用户 点过一张卡，本轮后续步骤也不再逐步问；
        # 批准只顶这一轮，任务结束由循环撤掉（见 agent_loop.run）。
        matter_grant_used = False
        trusted_readonly_used = False
        if tool["needs_confirmation"] and not confirmed:
            if (
                tool_name == "run_command"
                and isinstance(turn_context, dict)
                and turn_context.get("origin") == "user"
                and (
                    turn_context.get("is_low_risk_metadata_query")
                    or turn_context.get("is_investigation")
                )
                and is_strict_readonly_command((args or {}).get("argv") or [])
            ):
                trusted_readonly_used = True
                self._audit(
                    tool_name, "trusted_readonly_grant", True,
                    "主人当轮明确请求的严格只读 Tier 0 元数据查询，免重复建卡。",
                    {**extra, "confirmation_source": "trusted-user-tier0-readonly"},
                    confirmed=True,
                )
            else:
                scope = matter_scope or task_id
                fresh_reason = None
                if scope and self.matter_store.has_grant(scope):
                    grant = self.matter_store.get(scope)
                    fresh_reason = requires_fresh_confirmation(
                        tool, args,
                        workspace_root=_workspace_root_for_fence(),
                        grant=grant,
                    )
                    if fresh_reason is None:
                        matter_grant_used = True
                        self._audit(
                            tool_name, "matter_grant", True,
                            "用户 已批准本事项，按事确认直接执行，不再逐步确认。",
                            {**extra, "matter_scope": scope},
                            confirmed=True,
                        )
                if not matter_grant_used:
                    approval = make_approval(
                        tool_name, args, tool_call_id or "", tool["risk_level"],
                        task_id=task_id, run_id=run_id, matter_scope=scope,
                    )
                    self._audit(
                        tool_name, "needs_approval", False,
                        "等 用户 确认后才执行。"
                        + (f"（{fresh_reason}）" if fresh_reason else ""),
                        {**extra, "approval_id": approval["approval_id"]},
                    )
                    return {
                        "decision": "needs_approval",
                        "result": None,
                        "reason": "",
                        "approval": approval,
                        "matter_grant": False,
                    }

        # 第 5 关：执行。无副作用的工具（side_effect_free=True，如搜索）按登记的
        #   timeout 掐表跑（见 _run_with_timeout）：超时只算“等不及了”，
        #   结果未知，不按普通失败处理、不自动重试。
        #   会改东西的工具（side_effect_free=False，默认就是）不用线程超时，
        #   直接同步跑：线程杀不掉，超时后后台还会接着跑，等于一次调用
        #   可能改两次；同步跑就没有“超时了但还在改”这回事，跑完才有结果。
        #   注意这里看的是 side_effect_free，不是 replay_safe：一个工具
        #   可以重跑安全、但照样改东西（比如幂等的写操作），那种也不能
        #   走线程超时。
        #   工具函数自己抛错也一样算执行失败。
        try:
            if tool.get("side_effect_free", False):
                result = _run_with_timeout(tool["func"], args, tool.get("timeout", 60))
            else:
                result = tool["func"](args)
        except Exception as exc:  # noqa: BLE001 - 工具内部错统一记成失败
            reason = f"工具 {tool_name} 执行时出错：{exc}"
            self._audit(tool_name, "execute", False, reason, extra)
            return {
                "decision": "ok",
                "result": {"ok": False, "data": None, "error": reason},
                "reason": "",
                "approval": None,
            }

        # 第 6 关：结果格式检查——包络不对的按执行失败处理。
        error = _validate_result_envelope(result, tool_name)
        if error:
            reason = f"工具 {tool_name} 的返回格式不对：{error}。"
            self._audit(tool_name, "execute", False, reason, extra)
            return {
                "decision": "ok",
                "result": {"ok": False, "data": None, "error": reason},
                "reason": "",
                "approval": None,
            }
        audit_extra = dict(extra)
        err_code = result.get("error_code")
        if not err_code and isinstance(result.get("data"), dict):
            err_code = result["data"].get("error_code")
        if err_code:
            audit_extra["error_code"] = err_code
        if matter_grant_used:
            audit_extra["confirmation_source"] = "matter-grant"
        elif trusted_readonly_used:
            audit_extra["confirmation_source"] = "trusted-user-tier0-readonly"
        self._audit(
            tool_name, "execute", bool(result["ok"]),
            "" if result["ok"] else str(result.get("error") or ""),
            audit_extra,
            confirmed=confirmed or matter_grant_used or trusted_readonly_used,
        )
        return {
            "decision": "ok",
            "result": result,
            "reason": "",
            "approval": None,
            "matter_grant": matter_grant_used,
        }

    # ---------- 确认后执行 ----------

    def _persist_confirmed_execution(self, task_store, task_id, tool_name,
                                     tool_call_id, result):
        """确认后执行完，马上把结果存盘（返回之前存好）：
        对应 tool_call_id 的那条 tool_calls 记录改成最终状态
        （ok/failed），工具结果也写进记录、并存到任务的
        pending_tool_result 里（恢复时优先读它）。
        找不到对应记录时（老任务）补一条，不崩。
        结果先转一道 JSON（default=str），保证存进去的东西一定能
        写进任务文件；转不过来时只存一句“结果存不下来”，不让存盘
        本身炸掉整个确认流程。
        返回存好后的任务记录；存不下来返回 None。"""
        try:
            stored_result = json.loads(
                json.dumps(result, ensure_ascii=False, default=str)
            )
        except (TypeError, ValueError):
            stored_result = {"ok": False, "data": None,
                             "error": "工具结果不是能存盘的形状。"}
        status = "ok" if (stored_result or {}).get("ok") else "failed"

        def mutate(current):
            records = list(current.get("tool_calls") or [])
            for rec in records:
                if rec.get("tool_call_id") == tool_call_id:
                    rec["status"] = status
                    rec["result"] = stored_result
                    break
            else:
                records.append({
                    "tool": tool_name,
                    "args": None,
                    "tool_call_id": tool_call_id,
                    "status": status,
                    "result": stored_result,
                })
            current["tool_calls"] = records
            current["pending_tool_result"] = stored_result
            current["pending_tool_call_id"] = tool_call_id
            return current

        ok, updated = task_store.cas(task_id, "RUNNING", mutate)
        if ok:
            return updated
        # CAS 没抢到（状态已经不是 RUNNING：有人同时动了任务）：
        # 对新读出来的状态重试 CAS，最多 3 次，每次都以新读到的状态
        # 为期望条件——重试本身也是原子的，不会覆盖并发改的字段。
        # 3 次都抢不到就返回 None：调用方会重读任务，本轮的结果还在
        # 内存里，能走完这次请求，不丢回答。这里不许再用“读出来、
        # 改了、无条件全量存回去”的兜底——那一步没有条件保护，
        # 并发时会把别人刚改的字段覆盖掉。
        for _ in range(3):
            current = task_store.load(task_id)
            if current is None:
                return None
            ok, updated = task_store.cas(task_id, current.get("status"), mutate)
            if ok:
                return updated
        return None

    def resolve_approval(self, task_store, task_id, approval_id, decision):
        """处理 用户 对一张确认卡的决定。返回决定字典：
        {"decision": "ok" / "rejected" / "cancelled",
         "result": 工具返回（确认并执行成功时才有）,
         "reason": 拒绝或取消的原因,
         "task": 处理完的任务记录（有就带上）}。

        参数 decision："confirm"（确认执行）或 "cancel"（取消）。
        只执行任务里存着的那份参数：先按 approval_id 找到任务里的确认记录，
        再核对参数 sha256（对不上说明存着的参数被改过，直接拒绝），
        最后用 TaskStore.cas 原子抢占——只有状态还是 WAITING_APPROVAL
        的任务才能被处理，重复点确认、超时后才点、别人先处理了，
        都会在这里被拦住，不会执行第二次。
        确认执行完、返回之前，马上把结果存盘（见
        _persist_confirmed_execution）：对应记录改成 ok/failed，
        结果存进任务，恢复时优先读存下来的结果——防重跑检查认的是
        ok/failed 记录，不存盘它就看不见这次执行，模型再发同一条
        调用会被当成没执行过而重跑一次。
        执行之前还会先写 executing 标记（见下面抢占那一步），所以
        即使死在“执行完、存盘前”这一小段，恢复时也认得出这条调用
        执行过了、只是结果丢了，不会重跑。
        """
        task = task_store.load(task_id)
        if task is None:
            return {
                "decision": "rejected",
                "result": None,
                "reason": f"找不到任务：{task_id}。",
                "task": None,
            }
        approval = task.get("approval") or {}
        if approval.get("approval_id") != approval_id:
            return {
                "decision": "rejected",
                "result": None,
                "reason": "确认编号对不上，这张卡可能已经被处理过了。",
                "task": task,
            }

        # 归属核对：确认记录里写着 task_id/run_id 时，必须和这条任务对上，
        # 不然就是拿错了卡，不能执行。旧记录没有这两个字段时跳过核对
        # （按没有处理，不崩、不拦）。
        if approval.get("task_id") and approval["task_id"] != task_id:
            return {
                "decision": "rejected",
                "result": None,
                "reason": "这张确认卡不属于这条任务，不能执行。",
                "task": task,
            }
        if approval.get("run_id") and approval["run_id"] != task.get("run_id"):
            return {
                "decision": "rejected",
                "result": None,
                "reason": "这张确认卡不是本次运行的，不能执行。",
                "task": task,
            }

        # 超时：10 分钟没点就当取消，之后再点也不执行。
        # 确认记录留在任务上（恢复循环时还要靠它找 tool_call_id，
        # 告诉模型那次调用超时取消了；列表只看状态，不会再显示这张卡）。
        if approval_expired(approval):
            ok, updated = task_store.cas(
                task_id, "WAITING_APPROVAL",
                lambda current: {**current, "status": "EXPIRED"},
            )
            return {
                "decision": "rejected",
                "result": None,
                "reason": "这张确认卡已经超时（10 分钟没点），按取消处理了。",
                "task": updated if ok else task,
            }

        # 取消：状态改成 CANCELLED，工具不执行。确认记录留在任务上
        # （恢复循环时还要靠它找 tool_call_id，告诉模型用户没同意）。
        if decision == "cancel":
            ok, updated = task_store.cas(
                task_id, "WAITING_APPROVAL",
                lambda current: {**current, "status": "CANCELLED"},
            )
            if not ok:
                return {
                    "decision": "rejected",
                    "result": None,
                    "reason": "这张卡已经被处理过了，不用再点。",
                    "task": updated,
                }
            self._audit(
                approval.get("tool", ""), "cancelled", False, "用户 取消了这次工具调用。",
                {"task_id": task_id, "trace_id": task.get("trace_id", ""),
                 "approval_id": approval_id},
            )
            return {"decision": "cancelled", "result": None, "reason": "", "task": updated}

        if decision != "confirm":
            return {
                "decision": "rejected",
                "result": None,
                "reason": f"确认决定只认 'confirm' 或 'cancel'，不是 {decision!r}。",
                "task": task,
            }

        # 确认：先核对存着的参数有没有被改过，再原子抢占。
        stored_args = approval.get("args") or {}
        if approval_sha256(stored_args) != approval.get("args_sha256"):
            return {
                "decision": "rejected",
                "result": None,
                "reason": "存着的工具参数被改过（和确认时的哈希对不上），不能执行。",
                "task": task,
            }
        # 抢占 + 先写“执行中”标记：状态改成 RUNNING 的同时，把对应
        # tool_call_id 的那条记录写成 executing，带上幂等键
        # （approval_id，一张确认卡只有一个），同一次 CAS 存盘——
        # 标记必须在 execute() 之前落盘，不然执行完、存盘前崩了，
        # 盘上还是 waiting_approval，恢复时会被当成没执行过而重跑。
        # 找不到对应记录时（老任务）补一条，不崩。
        tool_call_id = approval.get("tool_call_id", "")
        idempotency_key = approval.get("approval_id", "")

        def _mark_executing(current):
            current = {**current, "status": "RUNNING"}
            records = list(current.get("tool_calls") or [])
            for rec in records:
                if rec.get("tool_call_id") == tool_call_id:
                    rec["status"] = "executing"
                    rec["idempotency_key"] = idempotency_key
                    break
            else:
                records.append({
                    "tool": approval.get("tool", ""),
                    "args": stored_args,
                    "tool_call_id": tool_call_id,
                    "status": "executing",
                    "idempotency_key": idempotency_key,
                    "approval_id": approval.get("approval_id"),
                })
            current["tool_calls"] = records
            return current

        ok, updated = task_store.cas(
            task_id, "WAITING_APPROVAL", _mark_executing,
        )
        if not ok:
            return {
                "decision": "rejected",
                "result": None,
                "reason": "这张卡已经被处理过了，不会执行第二次。",
                "task": updated,
            }
        # 抢到了：只执行存着的那份参数，页面传来的参数一律不认。
        # 注意：走到这里时盘上已经是 RUNNING + executing（上面那次 CAS
        # 写好的），所以 execute() 里万一抛了没接住的异常、进程死在
        # 这里，任务也不会被当成“没执行过”——恢复时看见 executing
        # 就知道结果未知，绝不重执行（见 agent_loop 的恢复逻辑）。
        outcome = self.execute(
            approval.get("tool", ""),
            stored_args,
            task_id=task_id,
            trace_id=task.get("trace_id"),
            tool_call_id=approval.get("tool_call_id", ""),
            confirmed=True,
            run_id=task.get("run_id"),
        )
        if outcome["decision"] == "needs_approval":
            # 不应该发生：confirmed=True 时不会再要确认。万一发生了，
            # 把任务放回等确认，不让它卡在 RUNNING；记录也改回
            # waiting_approval——工具根本没执行，不能留着 executing，
            # 不然恢复时会把它当成“执行过了、结果丢了”。
            task_store.cas(
                task_id, "RUNNING",
                lambda current: _reset_executing_record(
                    current, tool_call_id, "WAITING_APPROVAL"),
            )
            return {
                "decision": "rejected",
                "result": None,
                "reason": "确认后执行时又要求确认，任务已放回等确认状态。",
                "task": task_store.load(task_id),
            }
        if outcome["decision"] == "rejected":
            # 确认后执行被拦（参数、禁令等）：工具没执行，任务不能卡在
            # RUNNING——放回 WAITING_APPROVAL，卡还在，用户 可以再点
            # 确认或取消；记录也改回 waiting_approval，理由同上。
            task_store.cas(
                task_id, "RUNNING",
                lambda current: _reset_executing_record(
                    current, tool_call_id, "WAITING_APPROVAL"),
            )
            return {
                "decision": "rejected",
                "result": None,
                "reason": outcome["reason"],
                "task": task_store.load(task_id),
            }
        # 执行完了：先把记录和结果存盘，再返回——恢复时读盘上的，
        # 不只靠内存里传回去的那份。
        saved = self._persist_confirmed_execution(
            task_store, task_id, approval.get("tool", ""),
            approval.get("tool_call_id", ""), outcome["result"],
        )
        # 按事确认（2026-12-06）：用户 点了这张卡并执行成功，就是
        # 他对「这件事」点了头——按卡上记的事项作用域登记一条
        # 事项批准，同作用域内后续的同事项步骤不再逐步建卡
        # （四种例外仍单独确认，见 tools/matter_approval.py）。
        # 批准只记工具名级别的摘要，不记参数内容。
        matter_scope = approval.get("matter_scope")
        if matter_scope:
            try:
                approved_tool = approval.get("tool", "")
                approved_args = approval.get("args") or {}
                if approved_tool == "inspect_read_external":
                    from tools.inspect_tool import resolve_inspect_scope_root

                    scope_root = resolve_inspect_scope_root(approved_args)
                    self.matter_store.grant(
                        matter_scope,
                        note=f"readonly approved via {approved_tool}",
                        grant_kind="readonly_inspect",
                        approved_read_roots=[scope_root] if scope_root else [],
                    )
                else:
                    extra_roots = (
                        _extract_command_read_roots(approved_args)
                        if approved_tool == "run_command"
                        else []
                    )
                    self.matter_store.grant(
                        matter_scope,
                        note=f"approved via {approved_tool}",
                        grant_kind="general",
                        approved_read_roots=extra_roots,
                    )
            except Exception:  # noqa: BLE001 - 登记失败不拦已执行完的结果
                pass
        return {
            "decision": "ok",
            "result": outcome["result"],
            "reason": "",
            "task": saved if saved is not None else task_store.load(task_id),
        }

    # ---------- 内部 ----------

    def _audit(self, tool_name, action, success, reason, extra, confirmed=False):
        """记一条审计事件。审计写失败不影响主流程（记不下来就跳过，
        不能因为审计坏了就把一次工具调用也弄丢）。"""
        try:
            self.audit_log.record(
                tool=tool_name,
                action=action,
                actor="agent",
                confirmed=confirmed,
                success=success,
                reason=reason,
                extra=extra,
            )
        except Exception:  # noqa: BLE001 - 审计失败不挡主流程
            pass


def _extract_command_read_roots(approved_args):
    """从已批准的 run_command 参数里提取非敏感、非过宽的绝对路径作为本轮只读根目录补充。"""
    argv = [str(a) for a in ((approved_args or {}).get("argv") or [])]
    if not argv:
        return []
    abs_re = re.compile(r"^([a-zA-Z]:[\\/]|\\\\|/)")
    roots = []
    for token in argv[1:]:
        cleaned = token.strip().strip('"').strip("'")
        if not abs_re.match(cleaned):
            continue
        p = Path(cleaned)
        cand = p if p.is_dir() else p.parent
        try:
            real_cand = str(Path(os.path.realpath(str(cand))))
        except OSError:
            continue
        blocked, _ = is_sensitive_external_path(real_cand)
        if blocked:
            continue
        too_broad, _ = is_broad_external_root(real_cand, recursive=False)
        if too_broad:
            continue
        if real_cand not in roots:
            roots.append(real_cand)
    return roots


def _default_audit_path():
    """默认审计日志路径：工作区下的 .audit/audit.log，
    和 tools/cli.py 用的同一个位置。"""
    import os

    workspace = os.environ.get("TWELVE_WORKSPACE") or os.getcwd()
    return os.path.join(workspace, ".audit", "audit.log")


def _workspace_root_for_fence():
    """文件/终端工具共用的工作区根（围栏判定用）。

    懒导入 tools.file_tool：它和网关没有循环依赖，但登记层在
    导入时会拉起一串工具模块，顶层导入会把网关的导入变重，
    用到时再导入更稳。拿不到时返回 None——围栏判定判不准时
    按在范围内处理（用户 定的口径），真正的围栏由 Workspace
    和 CommandRunner 执行时再查一遍。"""
    try:
        from tools.file_tool import workspace_root

        return workspace_root()
    except Exception:  # noqa: BLE001 - 拿不到围栏根不拦确认判定
        return None
