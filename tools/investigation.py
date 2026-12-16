# tools/investigation.py（通用电脑排查状态、技能接线、完成门禁与思考触发器）
# 作用：把“任务理解 → 调查计划 → 技能真接线 → 工具方法去重 → 失败换路 →
#       硬完成门禁 → 证据化交差”落到结构化代码状态中，而非依赖一段松散提示词。
# 原则：
#   - 绝不写死任何真实程序名或事故路径，所有规则只认通用任务特征与工具证据。
#   - 普通聊天、简单计算、单纯行情/上网查询、低风险只读元数据单步查询不被误伤。
#   - 提醒次数与工具轮次严格有上限，到达上限时附加结构化已查/未覆盖清单收尾。

import os
import re
from pathlib import Path

from skills.registry import SkillRegistry
from tools.permissions import _normalize_arg, _program_name

MAX_INVESTIGATION_REMINDERS = 2
INVESTIGATION_MAX_TOOL_CALLS = 10

_PATH_HINT_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|/(?:var|etc|opt|tmp|home|usr)/|~[/\\]|"
    r"\b(?:appdata|programdata|program files)\b|\.(?:log|exe|yaml|yml|ini|conf)\b)",
    re.IGNORECASE,
)

_MARKET_OR_CHAT_EXCLUSIONS = (
    "纳指", "标普", "道指", "道琼斯", "沪深", "上证", "恒生",
    "黄金", "原油", "定投", "交易日", "收盘", "天气", "汇率", "气温",
)

_LOCAL_INVESTIGATION_SIGNALS = (
    "查电脑", "电脑排查", "排障", "查日志", "看日志", "找日志", "日志在哪",
    "日志报错", "报错日志", "诊断日志", "的日志", "日志里",
    "启动项", "启动任务", "计划任务", "开机启动", "后台服务",
    "安装目录", "安装位置", "程序目录", "可执行文件", "工作区外",
    "进程在哪个目录", "程序在哪",
)

_INVESTIGATION_VERBS = ("查", "找", "看", "排查", "定位", "诊断", "分析", "读", "检查", "搜")
_INVESTIGATION_NOUNS = ("日志", "log", "报错", "错误", "进程", "服务", "启动", "目录", "路径", "位置", "崩溃", "退出")

_METADATA_QUERY_SIGNALS = (
    "版本号", "什么版本", "哪个版本", "几版", "version",
    "文件信息", "多大", "修改时间", "进程在不在", "在运行吗", "在跑吗",
)
_HEAVY_TROUBLESHOOT_WORDS = (
    "日志", "log", "报错", "故障", "排障", "排查", "为什么", "崩溃", "哪里错了", "彻底",
)

_PUSHBACK_PHRASES = (
    "复制进工作区", "复制到工作区", "拷贝到工作区", "挪到工作区",
    "加进可访问范围", "放开权限", "开放权限", "允许访问目录", "自行查看", "你帮我把",
)

_BIN_LIKE_DIRS = {"bin", "sbin", "scripts", "script", "app"}
_ABS_PATH_RE = re.compile(r"([A-Za-z]:[\\/][^\s\"'<>|]+|/(?:var|etc|opt|tmp|home|usr)/[^\s\"'<>|]+)")


def classify_investigation_task(text):
    """识别电脑排查任务与低风险只读元数据查询（纯函数、确定性、无模型调用）。

    返回字典：
      is_computer_investigation: bool（多步只读电脑排查，激活技能、思考与硬门禁）
      is_low_risk_metadata_query: bool（单步低风险只读元信息查询，不走重门禁）
      target_kind: "log" | "process" | "version" | "file" | "general"
      reason: str
    """
    s = (text or "").strip()
    if not s:
        return {
            "is_computer_investigation": False,
            "is_low_risk_metadata_query": False,
            "target_kind": "general",
            "reason": "",
        }
    low = s.lower()

    # 1. 低风险只读元数据查询（例如“查一下 X 的版本号”“看下文件大小”）
    has_meta = any(k in low for k in _METADATA_QUERY_SIGNALS)
    has_heavy = any(k in low for k in _HEAVY_TROUBLESHOOT_WORDS)
    if has_meta and not has_heavy:
        return {
            "is_computer_investigation": False,
            "is_low_risk_metadata_query": True,
            "target_kind": "version" if ("版本" in low or "version" in low) else "file",
            "reason": "低风险只读元数据查询",
        }

    # 2. 排除纯行情/天气/算术/日常聊天（除非显式带本地排查线索）
    has_local_signal = any(k in low for k in _LOCAL_INVESTIGATION_SIGNALS) or bool(
        _PATH_HINT_RE.search(s)
    )
    if any(k in s for k in _MARKET_OR_CHAT_EXCLUSIONS) and not has_local_signal:
        return {
            "is_computer_investigation": False,
            "is_low_risk_metadata_query": False,
            "target_kind": "general",
            "reason": "",
        }

    # 3. 明确电脑只读排查信号
    has_verb_noun = any(v in low for v in _INVESTIGATION_VERBS) and any(
        n in low for n in _INVESTIGATION_NOUNS
    )
    is_path_investigate = bool(_PATH_HINT_RE.search(s)) and any(
        v in low for v in _INVESTIGATION_VERBS
    )
    if has_local_signal or is_path_investigate or (
        has_verb_noun and ("电脑" in low or "本机" in low or "日志" in low or "进程" in low or "启动" in low or "目录" in low)
    ):
        kind = "log" if ("日志" in low or ".log" in low) else (
            "process" if ("进程" in low or "启动" in low or "服务" in low) else "file"
        )
        return {
            "is_computer_investigation": True,
            "is_low_risk_metadata_query": False,
            "target_kind": kind,
            "reason": "识别为本机只读排查任务（需要调查计划、换路与证据门禁）",
        }

    return {
        "is_computer_investigation": False,
        "is_low_risk_metadata_query": False,
        "target_kind": "general",
        "reason": "",
    }


def load_investigation_skill(bundled_root=None):
    """通过 skills/registry.py 真发现并激活 bundled_skills/computer-investigation。"""
    root = Path(bundled_root) if bundled_root else (
        Path(__file__).resolve().parent.parent / "bundled_skills"
    )
    if not root.is_dir():
        return None
    registry = SkillRegistry()
    registry.discover(root)
    if registry.get("computer-investigation") is None:
        return None
    return registry.activate("computer-investigation")


def init_investigation_state(goal, profile):
    """初始化结构化排查任务状态（可 JSON 序列化存盘，随任务恢复续跑）。"""
    active = bool((profile or {}).get("is_computer_investigation"))
    is_meta = bool((profile or {}).get("is_low_risk_metadata_query"))
    target_kind = (profile or {}).get("target_kind") or "general"
    plan_summary = (
        "1) 定只读边界并护敏；2) 先查进程/启动任务或已知路径定位程序本体；"
        "3) 若在 bin/scripts 下则退回上一层看同级 logs/data 等目录；"
        "4) 遇工作区围栏立即转受控只读通道，不把活推回主人；"
        "5) 至少两种实质不同方法查证后拿路径+关键证据交差。"
        if active
        else ""
    )
    return {
        "active": active,
        "goal": goal or "",
        "target_kind": target_kind,
        "is_low_risk_metadata_query": is_meta,
        "plan_summary": plan_summary,
        "methods_tried": [],
        "command_signatures": [],
        "locations_checked": [],
        "program_dirs_found": [],
        "checked_parent_dirs": [],
        "evidence_found": False,
        "fence_rejections": 0,
        "external_ro_attempted_after_fence": False,
        "failures": [],
        "terminal_blocker": None,
        "reminders_sent": 0,
        "escalated_thinking": active,
    }


def classify_tool_error(tool_name, result, decision="ok", reason=""):
    """把工具拒绝、失败、超时、取消提取成结构化 error_code。"""
    if decision == "cancelled":
        return "USER_DECLINED", reason or "用户取消了确认卡"
    if decision == "rejected":
        low = (reason or "").lower()
        if "敏感路径" in reason or "sensitive_path_blocked" in low:
            return "SENSITIVE_PATH_BLOCKED", reason
        if "scope_too_broad" in low or "范围过大" in reason:
            return "SCOPE_TOO_BROAD", reason
        if "symlink_escape" in low or "逃逸" in reason:
            return "SYMLINK_ESCAPE", reason
        if "硬禁" in reason:
            return "PERMISSION_DENIED", reason
        return "REJECTED", reason or "工具调用被网关拒绝"

    res = result if isinstance(result, dict) else {}
    if res.get("timeout"):
        return "TIMEOUT", res.get("error") or "工具执行超时"
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    if res.get("ok"):
        if tool_name == "run_command" and data.get("returncode", 0) != 0:
            return data.get("error_code") or "COMMAND_FAILED", (
                data.get("stderr") or f"命令退出码 {data.get('returncode')}"
            )
        return "", ""

    code = res.get("error_code") or data.get("error_code")
    err = str(res.get("error") or "")
    if code:
        return code, err
    low = err.lower()
    if "路径超出工作区" in err:
        return "OUTSIDE_WORKSPACE", err
    if "权限" in err or "permission" in low or "拒绝访问" in err:
        return "PERMISSION_DENIED", err
    if "占用" in err or "another process" in low:
        return "FILE_LOCKED", err
    if "不存在" in err or "not found" in low:
        return "NOT_FOUND", err
    if "编码" in err or "utf-8" in low or "二进制" in err:
        return "ENCODING_ERROR", err
    return "EXECUTION_ERROR", err or "工具执行失败"


def _normalize_loc(loc):
    text = str(loc or "").strip().strip('"').strip("'")
    if not text:
        return ""
    try:
        return str(Path(os.path.normpath(text)))
    except OSError:
        return text


def _append_unique(lst, item):
    if item and item not in lst:
        lst.append(item)


def _command_method_key(argv):
    """提取实质不同的命令方法键，防止微调空格/引号冒充第二种方法。"""
    tokens = [_normalize_arg(a) for a in (argv or []) if str(a).strip()]
    if not tokens:
        return "command:empty"
    prog = _program_name(tokens[0])
    rest = [t.lower() for t in tokens[1:]]
    # 剥去 cmd /c 或 powershell -Command 外壳，对齐内部首词
    if prog in ("cmd", "sh", "bash", "zsh") and rest:
        for idx, tok in enumerate(rest):
            if tok in ("/c", "/k", "-c", "-lc") and idx + 1 < len(rest):
                inner = rest[idx + 1].split()
                if inner:
                    prog = _program_name(inner[0])
                    rest = inner[1:]
                break
    elif prog in ("powershell", "pwsh") and rest:
        for idx, tok in enumerate(rest):
            if tok in ("-command", "-c") and idx + 1 < len(rest):
                inner = rest[idx + 1].split()
                if inner:
                    prog = _program_name(inner[0])
                    rest = inner[1:]
                break
    sub = rest[0] if rest and not _ABS_PATH_RE.match(rest[0]) else ""
    sig = f"{prog} {' '.join(rest)}"
    return f"command:{prog}:{sub}".rstrip(":"), sig


def _extract_paths_from_result(tool_name, args, data, state):
    """从参数与工具输出中记录已查位置及发现的 bin/程序目录。"""
    for key in ("path", "target", "scope_root"):
        val = (args or {}).get(key)
        if isinstance(val, str) and val.strip():
            norm = _normalize_loc(val)
            _append_unique(state["locations_checked"], norm)
            # 若显式检查某个父目录（列目录/查同级），则登记为已查父目录
            if (tool_name == "inspect_path_info" and args.get("include_siblings", True)) or (
                tool_name == "inspect_read_external" and args.get("action") in ("list", "search")
            ):
                _append_unique(state["checked_parent_dirs"], norm)

    if tool_name == "inspect_path_info" and isinstance(data, dict):
        real_p = _normalize_loc(data.get("real_path") or data.get("path"))
        if real_p:
            _append_unique(state["locations_checked"], real_p)
            p_obj = Path(real_p)
            if data.get("type") == "dir" and p_obj.name.lower() in _BIN_LIKE_DIRS:
                _append_unique(state["program_dirs_found"], real_p)
            if args.get("include_siblings", True) and data.get("siblings") is not None:
                check_dir = real_p if data.get("type") == "dir" else str(p_obj.parent)
                _append_unique(state["checked_parent_dirs"], _normalize_loc(check_dir))

    if tool_name == "inspect_processes_and_tasks" and isinstance(data, dict):
        for proc in data.get("processes") or []:
            exe = (proc or {}).get("exe_path") or (proc or {}).get("cwd_or_dir") or ""
            if exe:
                p_dir = _normalize_loc(str(Path(exe).parent if "." in Path(exe).name else Path(exe)))
                if p_dir:
                    _append_unique(state["locations_checked"], p_dir)
                    if Path(p_dir).name.lower() in _BIN_LIKE_DIRS:
                        _append_unique(state["program_dirs_found"], p_dir)
        for st in data.get("startup_tasks") or []:
            act = (st or {}).get("action_path") or ""
            for m in _ABS_PATH_RE.findall(act):
                p = Path(m)
                p_dir = _normalize_loc(str(p.parent if p.suffix else p))
                if p_dir:
                    _append_unique(state["locations_checked"], p_dir)
                    if Path(p_dir).name.lower() in _BIN_LIKE_DIRS:
                        _append_unique(state["program_dirs_found"], p_dir)

    if tool_name == "run_command" and isinstance(args, dict):
        for tok in args.get("argv") or []:
            for m in _ABS_PATH_RE.findall(str(tok)):
                _append_unique(state["locations_checked"], _normalize_loc(m))
        stdout = (data or {}).get("stdout") or ""
        for m in _ABS_PATH_RE.findall(stdout):
            p = Path(m)
            cand_dir = _normalize_loc(str(p.parent if p.suffix else p))
            if cand_dir and Path(cand_dir).name.lower() in _BIN_LIKE_DIRS:
                _append_unique(state["program_dirs_found"], cand_dir)


def _method_category(tool_name, args, error_code):
    if error_code == "OUTSIDE_WORKSPACE" and tool_name in ("read_file", "list_files", "file_info"):
        return None, None
    if tool_name == "inspect_processes_and_tasks":
        return "process_startup", None
    if tool_name == "inspect_app_version":
        return "version_metadata", None
    if tool_name == "inspect_path_info":
        return "path_metadata", None
    if tool_name == "inspect_read_external":
        action = (args or {}).get("action") or "read"
        if action == "list":
            return "external_dir_list", None
        if action == "search":
            return "external_dir_search", None
        return "external_file_read", None
    if tool_name in ("read_file", "list_files", "file_info"):
        return "workspace_file", None
    if tool_name == "run_command":
        return _command_method_key((args or {}).get("argv") or [])
    return f"tool:{tool_name}", None


def update_investigation_state(state, tool_name, args, result, decision="ok", reason=""):
    """根据一次工具执行结果/拒绝/取消更新排查状态（原地修改并返回 state）。"""
    if not isinstance(state, dict):
        return state
    args = args or {}
    res = result if isinstance(result, dict) else {}
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    err_code, err_msg = classify_tool_error(tool_name, res, decision=decision, reason=reason)

    # 若原本没被词法认出，但运行期触发工作区围栏或调用了本地排查工具，动态激活排查态与深思考
    if err_code == "OUTSIDE_WORKSPACE":
        state["active"] = True
        state["fence_rejections"] = state.get("fence_rejections", 0) + 1
        state["escalated_thinking"] = True
    elif err_code in (
        "NOT_FOUND", "PERMISSION_DENIED", "FILE_LOCKED", "ENCODING_ERROR",
        "TIMEOUT", "COMMAND_FAILED", "EXECUTION_ERROR", "BINARY_FILE",
    ):
        if state.get("active"):
            state["escalated_thinking"] = True
        elif tool_name in ("run_command", "read_file", "list_files", "file_info") or tool_name.startswith("inspect_"):
            state["escalated_thinking"] = True

    if state.get("fence_rejections", 0) > 0 and tool_name in (
        "inspect_read_external", "inspect_path_info", "run_command",
    ) and decision != "rejected":
        state["external_ro_attempted_after_fence"] = True

    method_cat, cmd_sig = _method_category(tool_name, args, err_code)
    if method_cat:
        _append_unique(state["methods_tried"], method_cat)
    if cmd_sig:
        _append_unique(state["command_signatures"], cmd_sig)

    _extract_paths_from_result(tool_name, args, data, state)

    if err_code:
        state["failures"].append({
            "tool": tool_name,
            "error_code": err_code,
            "reason": str(err_msg)[:240],
        })
        if err_code in ("PERMISSION_DENIED", "FILE_LOCKED", "SENSITIVE_PATH_BLOCKED", "USER_DECLINED"):
            state["terminal_blocker"] = {
                "tool": tool_name,
                "error_code": err_code,
                "reason": str(err_msg)[:240],
                "path": str(args.get("path") or args.get("target") or ""),
            }
        return state

    # 判断是否已经拿到足以交差的目标证据
    if tool_name == "inspect_read_external" and args.get("action") in ("read_tail", "read_lines"):
        state["evidence_found"] = True
    elif tool_name == "inspect_app_version" and data.get("version"):
        state["evidence_found"] = True
    elif tool_name == "read_file" and res.get("ok"):
        state["evidence_found"] = True
    elif tool_name == "inspect_processes_and_tasks" and state.get("target_kind") == "process":
        if data.get("processes") or data.get("startup_tasks"):
            state["evidence_found"] = True

    return state


def _uncovered_program_parents(state):
    """找出已发现的 bin/scripts 目录，但尚未查看其父级或同级目录的条目。"""
    checked = {_normalize_loc(p).lower() for p in state.get("checked_parent_dirs") or []}
    checked_locs = {_normalize_loc(p).lower() for p in state.get("locations_checked") or []}
    uncovered = []
    for pdir in state.get("program_dirs_found") or []:
        parent = _normalize_loc(str(Path(pdir).parent))
        parent_low = parent.lower()
        if parent_low in checked:
            continue
        # 若已直接查过同级 logs/log/data 目录也算覆盖
        sibling_checked = any(
            loc.startswith(parent_low + os.sep) and loc != _normalize_loc(pdir).lower()
            for loc in checked_locs
        )
        if not sibling_checked:
            uncovered.append((pdir, parent))
    return uncovered


def format_investigation_evidence_appendix(state):
    """生成结构化的已查位置、方法、失败原因与未覆盖清单，绝不编造。"""
    if not isinstance(state, dict):
        return ""
    locs = state.get("locations_checked") or ["（尚未检查具体位置）"]
    methods = state.get("methods_tried") or ["（尚未完成有效方法）"]
    failures = state.get("failures") or []
    blocker = state.get("terminal_blocker")

    lines = ["", "【排查证据与未覆盖范围】"]
    lines.append(f"- 已尝试方法：{', '.join(methods)}")
    lines.append(f"- 已查位置：{', '.join(locs)}")
    if failures:
        fail_desc = "；".join(
            f"{f.get('tool')} [{f.get('error_code')}]: {f.get('reason')}"
            for f in failures[-4:]
        )
        lines.append(f"- 工具记录与卡点：{fail_desc}")
    if blocker:
        lines.append(
            f"- 卡住层级：[{blocker.get('error_code')}] {blocker.get('reason')}（并非目标不存在）"
        )
    uncovered = []
    for pdir, parent in _uncovered_program_parents(state):
        uncovered.append(f"程序目录 {pdir} 的父级/同级目录（{parent}）尚未展开")
    if not state.get("evidence_found"):
        uncovered.append("未作全盘扫描、未读取受保护敏感路径、未查看系统事件日志/未运行程序日志")
    lines.append(f"- 未覆盖范围：{'；'.join(uncovered) if uncovered else '无明显遗漏'}")
    return "\n".join(lines)


def _reply_has_evidence_checklist(reply):
    text = reply or ""
    has_loc = any(k in text for k in ("位置", "目录", "路径", "已查", "查过", "\\", "/"))
    has_method = any(k in text for k in ("方法", "进程", "启动", "命令", "工具", "list_", "inspect_"))
    has_uncovered = any(k in text for k in ("未覆盖", "尚未", "未查", "没有全盘", "事件日志", "卡在"))
    return has_loc and has_method and has_uncovered


def evaluate_investigation_gate(state, reply, tool_calls_made, max_tool_calls):
    """硬完成门禁：决定当前回答是放行（allow）、提醒继续（remind）还是强制补全证据清单（force_append）。"""
    if not isinstance(state, dict) or not state.get("active"):
        return {"action": "allow", "reason": "", "reminder_message": ""}

    text = reply or ""
    reminders = int(state.get("reminders_sent") or 0)
    can_remind = (reminders < MAX_INVESTIGATION_REMINDERS) and (tool_calls_made < max_tool_calls)

    # 1. 绝不允许在被文件围栏拒绝后，直接推回主人复制文件或要求永久放开权限
    if state.get("fence_rejections", 0) > 0 and not state.get("external_ro_attempted_after_fence"):
        if can_remind:
            return {
                "action": "remind",
                "reason": "工作区围栏拒绝后尚未切换受控只读通道",
                "reminder_message": (
                    "（系统门禁提醒：文件工具因工作区围栏被拒后，绝不能让用户复制文件或永久放开目录权限。"
                    "请立即改用 inspect_path_info 或 inspect_read_external 发起窄范围受控只读请求继续排查。）"
                ),
            }
        return {"action": "force_append", "reason": "工作区围栏拒绝后预算耗尽", "reminder_message": ""}

    if any(p in text for p in _PUSHBACK_PHRASES) and not state.get("evidence_found"):
        if can_remind:
            return {
                "action": "remind",
                "reason": "试图将工作区外只读任务推回主人",
                "reminder_message": (
                    "（系统门禁提醒：禁止让主人复制日志或放开全盘权限。请直接调用 inspect_read_external "
                    "提交明确 scope_root 的受控只读申请，待用户点卡确认后继续完成。）"
                ),
            }

    # 2. 已取得目标有效证据，直接放行
    if state.get("evidence_found"):
        return {"action": "allow", "reason": "", "reminder_message": ""}

    # 3. 若遇权限/占用/敏感路径/用户取消等硬卡点：不许说“不存在”，必须写清层级和清单
    blocker = state.get("terminal_blocker")
    if blocker is not None:
        code = blocker.get("error_code")
        if code in ("PERMISSION_DENIED", "FILE_LOCKED", "SENSITIVE_PATH_BLOCKED") and "不存在" in text:
            if can_remind:
                return {
                    "action": "remind",
                    "reason": f"存在 {code} 卡点却误报不存在",
                    "reminder_message": (
                        f"（系统门禁提醒：目标此前遇到 [{code}]，不能说“不存在”。"
                        "请如实报告卡在哪一层、已查位置与方法、以及未覆盖范围。）"
                    ),
                }
            return {"action": "force_append", "reason": f"硬卡点 [{code}] 需证据化报告", "reminder_message": ""}
        if not _reply_has_evidence_checklist(text):
            return {"action": "force_append", "reason": "补充硬卡点与未覆盖清单", "reminder_message": ""}
        return {"action": "allow", "reason": "", "reminder_message": ""}

    # 4. 已找到 bin/scripts 目录但没查父级与同级目录
    uncovered_bins = _uncovered_program_parents(state)
    if uncovered_bins:
        pdir, parent = uncovered_bins[0]
        if can_remind:
            return {
                "action": "remind",
                "reason": f"已发现 {pdir} 但尚未检查父级/同级目录",
                "reminder_message": (
                    f"（系统门禁提醒：你已经定位到程序子目录 {pdir}，但尚未退到上一层 {parent} "
                    "查看 logs/log/data/state 等同级目录。请立即调用 inspect_path_info(include_siblings=True) "
                    "或 inspect_read_external 继续查同级目录。）"
                ),
            }
        return {"action": "force_append", "reason": "发现程序目录但未及展开同级目录即达上限", "reminder_message": ""}

    # 5. 失败后尚未换用实质不同的方法
    methods = state.get("methods_tried") or []
    if state.get("failures") and len(methods) < 2:
        if can_remind:
            return {
                "action": "remind",
                "reason": "第一次工具/命令失败后尚未换用第二种实质不同的方法",
                "reminder_message": (
                    "（系统门禁提醒：上一步失败了，不能只尝试一种方法就结束。"
                    "请根据结构化错误码换用实质不同的方法继续排查，如 inspect_processes_and_tasks、"
                    "inspect_path_info 或 inspect_read_external。）"
                ),
            }
        return {"action": "force_append", "reason": "失败后达上限", "reminder_message": ""}

    # 6. 查得太浅：少于 2 种实质不同方法或少于 2 个位置
    locs = state.get("locations_checked") or []
    if len(methods) < 2 or len(locs) < 2:
        if can_remind:
            return {
                "action": "remind",
                "reason": "仅查了单一方法或单一位置，不足以交差",
                "reminder_message": (
                    "（系统门禁提醒：当前只覆盖了少数方法/位置，证据不够不许交差。"
                    "请再换一种实质不同的方法（如先从进程/启动任务找程序根目录，或查父级/同级目录与合理数据目录），"
                    "真查不到时再给出位置、方法、结果与未覆盖清单。）"
                ),
            }
        return {"action": "force_append", "reason": "排查未达最低覆盖要求即达上限", "reminder_message": ""}

    # 7. 方法与位置足够但回答缺少结构化证据/未覆盖清单
    if not _reply_has_evidence_checklist(text):
        return {"action": "force_append", "reason": "补齐已查位置、方法、结果与未覆盖清单", "reminder_message": ""}

    return {"action": "allow", "reason": "", "reminder_message": ""}
