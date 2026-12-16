# tools/file_tool.py（文件工具登记层：把 Workspace 上架给模型）
# 作用：tools/files.py 的 Workspace 本体早就完整（读/列/信息/写/改/删，
#   带工作区围栏、密钥黑名单、作用域确认、前后哈希审计），以前只有
#   库和 CLI 入口，聊天模型调不到。这里把它按注册表格式登记成模型
#   工具（工具层＋MCP 块件 2，2026-12-01），本体一字不改。
# 确认口径（和盘点建议一致，二选一以网关为准）：
#   - 读/列/信息：low、不确认、可重跑、无副作用；
#   - 写/改/删：medium、走网关确认卡（needs_confirmation=True）——
#     网关没确认就不执行、确认后只执行卡里存的那份参数；
#   - 执行函数里给 Workspace 传 confirmed=True：网关的确认卡就是
#     用户 的当次确认，Workspace 自带的作用域确认不再叠加第二道
#     （它的审计里记 confirmation_source="caller-attested"，网关
#     审计另记 confirmed=True，两边都查得到）。CLI 入口保持原样，
#     仍走它自己的 --yes 作用域确认，两条路不互相影响。
# 工作区根：环境变量 TWELVE_WORKSPACE，没设就用当前目录——和
#   tools/cli.py 的 _workspace_root 同一口径。
# 删文件默认进工作区 .trash/（能找回），彻底删要模型显式传
#   permanent=true 并过确认卡；删目录必须显式 recursive=true，
#   Workspace 本体会再扫一遍受保护内容，彻底删含密钥/.env 的树
#   会被它直接拒绝。

import errno
import os

from tools.errors import ToolError
from tools.files import Workspace
from tools.tool_registry import get_tool, register_tool

_REGISTERED = False


def workspace_root():
    """文件/终端工具共用的工作区根（和 CLI 同一口径）。"""
    return os.environ.get("TWELVE_WORKSPACE") or os.getcwd()


def _workspace():
    return Workspace(workspace_root())


def _classify_file_error(message):
    text = str(message or "")
    if "路径超出工作区" in text:
        return "OUTSIDE_WORKSPACE"
    if "密钥文件" in text or ".env 文件" in text or "受保护" in text:
        return "SENSITIVE_PATH_BLOCKED"
    if "文件不存在" in text or "目录不存在" in text:
        return "NOT_FOUND"
    if "不是纯文本" in text:
        return "ENCODING_ERROR"
    if "文件太大" in text:
        return "FILE_TOO_LARGE"
    if "被占用" in text:
        return "FILE_LOCKED"
    if "权限" in text:
        return "PERMISSION_DENIED"
    return "EXECUTION_ERROR"


def _guarded(call):
    """把 Workspace 的异常翻成结构化工具包络（含 error_code）：原因原样给模型看，驱动自动换路。"""
    try:
        data = call()
    except PermissionError as exc:
        return {
            "ok": False,
            "data": None,
            "error": f"权限不足，无法访问：{exc}",
            "error_code": "PERMISSION_DENIED",
        }
    except OSError as exc:
        if getattr(exc, "winerror", None) in (32, 33) or getattr(exc, "errno", None) == errno.EBUSY:
            return {
                "ok": False,
                "data": None,
                "error": f"文件正在被其他程序占用：{exc}",
                "error_code": "FILE_LOCKED",
            }
        return {
            "ok": False,
            "data": None,
            "error": str(exc),
            "error_code": _classify_file_error(str(exc)),
        }
    except ToolError as exc:
        return {
            "ok": False,
            "data": None,
            "error": str(exc),
            "error_code": _classify_file_error(str(exc)),
        }
    return {"ok": True, "data": data, "error": None}


def _run_read_file(args):
    return _guarded(lambda: _workspace().read_text(
        args["path"],
        offset=int(args.get("offset") or 0),
        limit=int(args.get("limit") or 2000),
    ))


def _run_list_files(args):
    return _guarded(lambda: _workspace().list_dir(
        args.get("path") or ".",
        recursive=bool(args.get("recursive")),
    ))


def _run_file_info(args):
    return _guarded(lambda: _workspace().file_info(args["path"]))


def _run_write_file(args):
    return _guarded(lambda: _workspace().write_text(
        args["path"], args["content"],
        overwrite=bool(args.get("overwrite")),
        confirmed=True,
    ))


def _run_edit_file(args):
    return _guarded(lambda: _workspace().edit_text(
        args["path"], args["old"], args["new"], confirmed=True,
    ))


def _run_delete_file(args):
    return _guarded(lambda: _workspace().delete(
        args["path"],
        permanent=bool(args.get("permanent")),
        recursive=bool(args.get("recursive")),
        confirmed=True,
    ))


def _register_one(name, description, parameters, output, risk_level,
                  needs_confirmation, func, replay_safe, side_effect_free,
                  timeout=60):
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
        timeout=timeout,
    )(func)


def register_file_tools():
    """把文件工具登记进注册表（重复调不报错，已登记就跳过）。"""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    _register_one(
        name="read_file",
        description=(
            "读工作区里的一个文本文件（分页，一次最多 2000 行）。"
            "path 是工作区内的相对路径；工作区外的路径、密钥文件、"
            ".env 的内容一律读不到。offset 是起始行（从 0 数），"
            "limit 是最多读几行。返回 {path, total_lines, lines, truncated}。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 500},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 2000},
            },
            "required": ["path"],
        },
        output="成功时 data 是 {path, offset, limit, total_lines, lines, truncated}；失败时 error 写原因。",
        risk_level="low",
        needs_confirmation=False,
        func=_run_read_file,
        replay_safe=True,
        side_effect_free=True,
    )
    _register_one(
        name="list_files",
        description=(
            "列工作区里一个目录的内容（名字、类型、大小、修改时间）。"
            "path 不传就是工作区根目录；recursive=true 时递归列子目录"
            "（最多 500 条）。返回 {path, entries, truncated}。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "maxLength": 500},
                "recursive": {"type": "boolean"},
            },
        },
        output="成功时 data 是 {path, entries: [{name, type, size, mtime}], truncated}；失败时 error 写原因。",
        risk_level="low",
        needs_confirmation=False,
        func=_run_list_files,
        replay_safe=True,
        side_effect_free=True,
    )
    _register_one(
        name="file_info",
        description=(
            "看工作区里一个文件或目录在不在、多大、什么时候改的。"
            "返回 {path, exists, type, size, mtime}（不存在时只有 exists=false）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 500},
            },
            "required": ["path"],
        },
        output="成功时 data 是 {path, exists, type, size, mtime}；失败时 error 写原因。",
        risk_level="low",
        needs_confirmation=False,
        func=_run_file_info,
        replay_safe=True,
        side_effect_free=True,
    )
    _register_one(
        name="write_file",
        description=(
            "往工作区里写一个文本文件。默认不覆盖已存在的文件，"
            "要覆盖必须显式传 overwrite=true（覆盖前会自动备份旧版）。"
            "执行前要 用户 在确认卡上点头。返回 {path, bytes, sha256, backup}。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 500},
                "content": {"type": "string", "maxLength": 200000},
                "overwrite": {"type": "boolean"},
            },
            "required": ["path", "content"],
        },
        output="成功时 data 是 {path, bytes, sha256, backup}；失败时 error 写原因。",
        risk_level="medium",
        needs_confirmation=True,
        func=_run_write_file,
        replay_safe=False,
        side_effect_free=False,
        timeout=120,
    )
    _register_one(
        name="edit_file",
        description=(
            "改工作区里一个文本文件：把 old 这段原文换成 new。"
            "old 在文件里必须只出现一次，不唯一或找不到都不改。"
            "执行前要 用户 在确认卡上点头。返回 {path, sha256, backup}。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 500},
                "old": {"type": "string", "minLength": 1, "maxLength": 100000},
                "new": {"type": "string", "maxLength": 100000},
            },
            "required": ["path", "old", "new"],
        },
        output="成功时 data 是 {path, sha256, backup}；失败时 error 写原因。",
        risk_level="medium",
        needs_confirmation=True,
        func=_run_edit_file,
        replay_safe=False,
        side_effect_free=False,
        timeout=120,
    )
    _register_one(
        name="delete_file",
        description=(
            "删工作区里的文件或目录。默认进工作区回收站 .trash/（能找回），"
            "permanent=true 才是彻底删除；删目录必须 recursive=true。"
            "含密钥/.env 的目录彻底删会被拒绝。执行前要 用户 在确认卡上点头。"
            "返回 {path, permanent, destination}。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 500},
                "permanent": {"type": "boolean"},
                "recursive": {"type": "boolean"},
            },
            "required": ["path"],
        },
        output="成功时 data 是 {path, permanent, destination, is_symlink, protected_inside}；失败时 error 写原因。",
        risk_level="medium",
        needs_confirmation=True,
        func=_run_delete_file,
        replay_safe=False,
        side_effect_free=False,
        timeout=120,
    )
