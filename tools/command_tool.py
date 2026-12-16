# tools/command_tool.py（终端工具登记层：把 CommandRunner 上架给模型）
# 作用：tools/commands.py 的 CommandRunner 本体早就完整（只收 argv
#   列表、不走 shell；Tier 0/1/2 分级；超时杀进程树；环境变量白名单；
#   每次执行和拒绝都记审计），以前只有库和 CLI 入口。这里把它按
#   注册表格式登记成模型工具 run_command（工具层＋MCP 块件 2，
#   2026-12-01），本体一字不改。
# 分级与确认口径：
#   - Tier 2（硬禁命令）：precheck 在建确认卡之前就拒绝——不给模型
#     “先弹卡再说”的机会；CommandRunner 执行时还会再查一遍，双保险。
#   - Tier 1 和 Tier 0：一律走网关确认卡（needs_confirmation=True）。
#     第一版从严：哪怕是 Tier 0 的只读命令，模型想跑也要 用户 先
#     点一次头——跑顺以后要不要给 Tier 0 放行，是以后的事。
#     执行函数给 CommandRunner 传 confirmed=True：网关确认卡就是
#     当次确认（同 file_tool.py 的口径），CLI 入口保持原样。
#   - cwd 锁在工作区内（CommandRunner 本体校验），工作区根与
#     file_tool 共用 workspace_root()。
# 诚实边界（同 commands.py 文件头）：分级防的是误操作和提示注入，
#   不是防有意逃逸——命令本身能读写工作区外的路径，真正的隔离靠
#   OS 层；所以确认卡这道人工关在第一版不撤。

from tools.commands import CommandRunner
from tools.errors import ToolError
from tools.file_tool import workspace_root
from tools.permissions import classify_command
from tools.tool_registry import get_tool, register_tool

_REGISTERED = False


def _precheck_run_command(args):
    """确认前校验：Tier 2 硬禁命令直接拒绝，不建确认卡。"""
    argv = (args or {}).get("argv") or []
    if not argv:
        return "命令是空的，没法跑。", None
    tier, reason = classify_command([str(a) for a in argv])
    if tier == 2:
        return f"硬禁命令，绝不执行：{reason}", None
    return None, None


def _classify_command_tool_error(message):
    text = str(message or "").lower()
    if "命令不存在" in text:
        return "NOT_FOUND"
    if "工作目录" in text:
        return "OUTSIDE_WORKSPACE"
    if "硬禁命令" in text or "permission" in text or "拒绝访问" in text or "access is denied" in text:
        return "PERMISSION_DENIED"
    return "EXECUTION_ERROR"


def _classify_nonzero_stderr(stderr_text):
    low = (stderr_text or "").lower()
    if "access is denied" in low or "permission denied" in low or "拒绝访问" in low:
        return "PERMISSION_DENIED"
    if "used by another process" in low or "正由另一个进程使用" in low or "sharing violation" in low:
        return "FILE_LOCKED"
    if "cannot find the file" in low or "no such file" in low or "找不到指定的文件" in low or "找不到" in low:
        return "NOT_FOUND"
    return "COMMAND_FAILED"


def _run_command(args):
    runner = CommandRunner(workspace_root())
    try:
        data = runner.run(
            [str(a) for a in args["argv"]],
            timeout=int(args.get("timeout") or 60),
            confirmed=True,
            cwd_rel=args.get("cwd") or ".",
        )
    except PermissionError as exc:
        return {
            "ok": False,
            "data": None,
            "error": str(exc),
            "error_code": "PERMISSION_DENIED",
        }
    except ToolError as exc:
        return {
            "ok": False,
            "data": None,
            "error": str(exc),
            "error_code": _classify_command_tool_error(str(exc)),
        }
    if isinstance(data, dict):
        if data.get("timed_out"):
            data["error_code"] = "TIMEOUT"
        elif data.get("returncode", 0) != 0:
            data["error_code"] = _classify_nonzero_stderr(data.get("stderr") or "")
    return {"ok": True, "data": data, "error": None}


def register_command_tools():
    """把终端工具登记进注册表（重复调不报错，已登记就跳过）。"""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    if get_tool("run_command") is not None:
        return
    register_tool(
        name="run_command",
        description=(
            "在工作区里跑一条命令。argv 是命令和参数的列表（比如 "
            "[\"python\", \"script.py\"]），不许拼 shell 字符串、不许用"
            "管道和重定向。cwd 是工作区内的相对目录，不传就是根目录。"
            "危险命令（Tier 2）永远不跑；其余命令执行前都要 用户 "
            "在确认卡上点头。返回 {returncode, stdout, stderr, timed_out, "
            "duration_s}（输出各截到 1 万字）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "argv": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 2000},
                    "minItems": 1,
                    "maxItems": 32,
                },
                "cwd": {"type": "string", "maxLength": 500},
                "timeout": {"type": "integer", "minimum": 1, "maximum": 300},
            },
            "required": ["argv"],
        },
        output=(
            "成功时 data 是 {argv, tier, returncode, stdout, stderr, "
            "truncated, timed_out, duration_s}；命令本身不存在等失败时 "
            "error 写原因。命令跑了但退出码非 0 不算工具失败，看 returncode。"
        ),
        risk_level="medium",
        needs_confirmation=True,
        tier2=False,
        replay_safe=False,
        side_effect_free=False,
        timeout=330,
        precheck=_precheck_run_command,
    )(_run_command)
