# tools/matter_approval.py（按事确认：事项级批准的登记与判定）
# 作用：用户 2026-12-06 拍板的新规矩——确认从「按步确认」改成
#   「按事确认」（和审阅方一样）：
#   - 用户 对一件事/一个方案明确点头后，这件事在这一轮内的后续
#     步骤（尤其只读探测）直接做，不再逐步重复确认；批准只顶一轮，
#     这轮结束即失效，下一轮重新确认（2026-12-06 用户 追加拍板）；
#   - 只有四种情况才单独再确认一次：超出已批准范围、写/删围栏外
#     文件、不可逆动作、对外发送/花钱/下承诺；
#   - 拿不准是否在已批准范围内：按「在范围内」执行，事后汇报写明。
# 实现口径：
#   - 批准只顶一轮（用户 2026-12-06 追加拍板，取代初版「同一段
#     对话内有效」）：一轮＝一次任务执行（一次 run_question 跑完
#     一个任务的完整过程，含停在确认卡上等点卡、点完恢复续跑）。
#     批准按「本轮作用域」（matter_scope）存：对话 id 只作隔离键
#     的一部分，后面必须绑上本轮的 task_id（见 round_scope 和
#     tools/agent_loop.py 的接线）——新任务＝新一轮＝新作用域，
#     天然没有旧批准可用。任务一结束（正常完成、异常失败）循环
#     就把本轮批准撤掉（revoke）；服务重启时启动流程把残留批准
#     全部清掉（clear_all，见 web/server.py main），不许上一轮的
#     批准在重启后还活着。
#   - 批准的产生点：用户 点了一张确认卡并执行成功（网关
#     resolve_approval 里登记，见 tools/tool_gateway.py）。点卡就是
#     他对「这件事」点头的实锤；聊天里对方案的点头由模型按系统
#     提示词的规矩行事（别在聊天里逐步重复征求同意），工具层这道
#     卡只认点卡这条实锤，不猜聊天文本。
#   - 判定分工：本模块只管「有了批准之后，这一步还用不用再问」；
#     没批准时一切照旧（网关照常建卡）。硬禁（Tier 2 / high /
#     tier2 工具）在网关更前面就拦了，永远轮不到这里。
#   - 「还用不用再问」只看四种例外（requires_fresh_confirmation）：
#     其余一律算在已批准范围内——拿不准按在范围内，这正是 用户
#     定的口径，判不准时不许停下来问。
# 存储：一个 JSON 文件（默认在工作区 .audit/matter_approvals.json，
#   和审计日志同目录），作用域 -> {granted_at, note}。写失败不拦
#   主流程（大不了下次还问一次， fail-safe 往严的方向倒）。

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from tools.permissions import resolve_real_path_under_root

# 删记忆是不可逆动作：记忆删了只能靠撤销/恢复流程找回来，
# 不算「事项内后续步骤」，永远单独确认。
_IRREVERSIBLE_TOOLS = {"delete_memory", "delete_memories"}

# 会写/删文件的命令程序（基本名，归一化后比对）：只有当它碰的
# 路径在工作区围栏外时，才算「写/删围栏外文件」要再确认；
# 围栏内照常算事项内步骤。
_WRITE_DELETE_PROGRAMS = {
    "rm", "del", "rmdir", "rd", "remove-item", "unlink",
    "mv", "move", "cp", "copy", "copy-item", "move-item",
    "robocopy", "xcopy",
    "mkdir", "md", "set-content", "out-file", "add-content",
    "clear-content", "new-item", "rename-item", "touch",
}

# 下载工具带这些参数就是往外发数据（上传/POST），算对外发送。
_UPLOAD_FLAGS = {
    "-d", "--data", "--data-raw", "--data-binary", "--data-urlencode",
    "-f", "--form", "--upload-file", "-t",
}

# 绝对路径（Windows 盘符 / UNC / POSIX 根路径）的粗认法：
# 只用来找命令参数里的工作区外目标，不做路径解析的最终裁决——
# 真正的围栏在 Workspace / resolve_in_workspace 那里。
_ABS_PATH_RE = re.compile(r"^([a-zA-Z]:[\\/]|\\\\|/)")


def _program_name(token):
    """取命令头基本名（去路径、去后缀、小写），和 permissions.py 同口径。"""
    text = str(token).replace("\\", "/").strip()
    name = text.rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".com", ".bat", ".cmd"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _is_outside_workspace(path_text, workspace_root):
    """一个绝对路径在不在工作区围栏外。相对路径一律返回 False
    （命令的 cwd 锁在工作区内，相对路径出不去）。workspace_root
    没传时返回 False——判不准按在范围内（用户 定的口径）。"""
    if not workspace_root:
        return False
    text = str(path_text).strip().strip('"').strip("'")
    if not _ABS_PATH_RE.match(text):
        return False
    try:
        root = Path(workspace_root).resolve()
        target = Path(text).resolve()
    except (OSError, ValueError):
        return False
    return target != root and root not in target.parents


def _command_fresh_reason(argv, workspace_root):
    """run_command 的例外判定：返回要单独确认的原因，不用再问返回 None。

    只认三类：
      - git push：往外发，算对外发送/下承诺；
      - curl/wget 带上传参数：往外发数据；
      - 写/删类程序碰了工作区外的绝对路径：写/删围栏外文件。
    shell -c 的内含命令按同一套粗查（把内含文本切词后找写/删程序
    和围栏外路径）——查不全没关系：查不准按在范围内，真正的硬禁
    在 classify_command 那关已经拦过了，这里只是确认口径。
    """
    argv = [str(a) for a in (argv or [])]
    if not argv:
        return None
    prog = _program_name(argv[0])
    lower = [a.lower() for a in argv]
    if prog == "git" and "push" in lower:
        return "git push 是往外发，要单独确认"
    if prog in {"curl", "wget", "invoke-webrequest"}:
        if any(a.split("=")[0] in _UPLOAD_FLAGS for a in lower):
            return "往外发数据的命令，要单独确认"
        if "-method" in lower:
            idx = lower.index("-method")
            if idx + 1 < len(lower) and lower[idx + 1] in ("post", "put", "patch"):
                return "往外发数据的命令，要单独确认"
    if prog in _WRITE_DELETE_PROGRAMS:
        for arg in argv[1:]:
            if _is_outside_workspace(arg, workspace_root):
                return f"要写/删工作区外的路径（{arg}），超出围栏，要单独确认"
    # shell 内含命令：粗查一遍内含文本。
    if prog in {"powershell", "pwsh", "cmd", "sh", "bash", "zsh"}:
        inner = " ".join(argv[1:])
        inner_tokens = re.split(r"[\s;|&]+", inner)
        inner_progs = {_program_name(t) for t in inner_tokens if t}
        if inner_progs & _WRITE_DELETE_PROGRAMS:
            for token in inner_tokens:
                if _is_outside_workspace(token, workspace_root):
                    return f"内含命令要写/删工作区外的路径（{token}），超出围栏，要单独确认"
    return None


def _path_within_approved_roots(target_path, approved_roots):
    """检查目标路径是否落在任一已批准的只读根目录下（按真实路径比对，防穿越/逃逸）。"""
    if not target_path or not approved_roots:
        return False
    for root in approved_roots:
        ok, _real, _code, _reason = resolve_real_path_under_root(root, target_path)
        if ok:
            return True
    return False


def requires_fresh_confirmation(tool, args, workspace_root=None, grant=None):
    """有了事项批准之后，这一步还要不要单独再确认一次。

    tool 是注册表里的登记字典，args 是本次调用参数，grant 是本轮已有
    的批准记录（可选）。
    返回原因字符串 = 还要单独确认；返回 None = 在已批准事项范围内，
    直接做。判不准时返回 None（按在范围内，用户 定的口径）。
    注意：readonly_inspect 批准严禁借道写删/执行命令；inspect_read_external
    只允许落在已批准的 approved_read_roots 范围内。
    """
    if not isinstance(tool, dict):
        return None
    name = tool.get("name") or ""
    args = args or {}
    # MCP 外部工具：副作用在别人家里，这边看不全，按「对外动作」
    # 处理，永远单独确认。
    source = str(tool.get("source") or "")
    if source.startswith("mcp:"):
        return "外部 MCP 工具，副作用看不全，要单独确认"
    if name in _IRREVERSIBLE_TOOLS:
        return "删记忆是不可逆动作，要单独确认"
    if name == "delete_file" and args.get("permanent"):
        return "彻底删除是不可逆动作，要单独确认"
    if name == "run_command":
        fresh = _command_fresh_reason(args.get("argv") or [], workspace_root)
        if fresh:
            return fresh

    if isinstance(grant, dict):
        grant_kind = grant.get("grant_kind") or "general"
        approved_roots = grant.get("approved_read_roots") or []
        if grant_kind == "readonly_inspect" and name != "inspect_read_external":
            return "本轮批准仅限受控只读排查，写/删/执行命令等操作必须单独确认"
        if name == "inspect_read_external":
            target_path = str(args.get("path") or "").strip()
            req_scope = str(args.get("scope_root") or "").strip()
            if not approved_roots:
                return "当前批准未包含工作区外只读范围，需单独确认"
            if not _path_within_approved_roots(target_path, approved_roots):
                return "目标路径超出本轮已批准的只读范围，需单独确认"
            if req_scope and not _path_within_approved_roots(req_scope, approved_roots):
                return "请求的范围根目录超出本轮已批准的只读范围，需单独确认"
    return None


class MatterApprovalStore:
    """事项批准的存取：一个 JSON 文件，作用域 -> 批准记录。

    线程安全（进程内一把锁，和 TaskStore 同口径：锁只在进程内
    有效）。读不到/文件坏了按「没有批准」处理——fail-safe 往严的
    方向倒（大不了多问一次），不许因为存储坏了就默认放行。
    """

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self._lock = threading.Lock()

    def _load(self):
        try:
            raw = self.file_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def grant(self, scope, note="", *, grant_kind="general", approved_read_roots=None):
        """登记一条事项批准。note 只记工具名级别的摘要，不记参数
        内容（参数里可能有文件正文，绝不抄进批准记录）。
        同轮多次确认时会合并 approved_read_roots；若只有只读工具
        获批，grant_kind 保持 'readonly_inspect'，绝不借道写删。"""
        if not scope:
            return
        norm_roots = []
        for r in approved_read_roots or []:
            text = str(r or "").strip()
            if not text:
                continue
            try:
                norm_roots.append(str(Path(os.path.realpath(text))))
            except OSError:
                norm_roots.append(text)
        with self._lock:
            data = self._load()
            existing = data.get(str(scope)) if isinstance(data.get(str(scope)), dict) else {}
            merged_roots = []
            for r in list(existing.get("approved_read_roots") or []) + norm_roots:
                if r and r not in merged_roots:
                    merged_roots.append(r)
            existing_kind = existing.get("grant_kind")
            if existing_kind == "general" or grant_kind == "general":
                final_kind = "general"
            else:
                final_kind = "readonly_inspect"
            data[str(scope)] = {
                "granted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": str(note or "")[:120],
                "grant_kind": final_kind,
                "approved_read_roots": merged_roots,
            }
            try:
                self.file_path.parent.mkdir(parents=True, exist_ok=True)
                self.file_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
            except OSError:
                # 写不进去不拦主流程：这次批准没存住，下一步顶多
                # 再问一次，不会误放行。
                pass

    def has_grant(self, scope):
        """这个作用域有没有 用户 已批准的事项。"""
        if not scope:
            return False
        with self._lock:
            return str(scope) in self._load()

    def get(self, scope):
        """取一条批准记录，没有返回 None。"""
        if not scope:
            return None
        with self._lock:
            return self._load().get(str(scope))

    def revoke(self, scope):
        """撤掉一个作用域的批准（本轮任务结束时调用）。

        批准只顶一轮：任务正常完成或异常失败，循环都调这里把本轮
        批准清掉，下一轮重新确认。没有这条记录时什么都不做；写盘
        失败不抛错（批准文件下次读时大不了多一条旧记录，但旧记录
        的作用域绑着已结束的 task_id，新任务的作用域对不上，
        不会被误用）。"""
        if not scope:
            return
        with self._lock:
            data = self._load()
            if str(scope) not in data:
                return
            del data[str(scope)]
            try:
                self.file_path.parent.mkdir(parents=True, exist_ok=True)
                self.file_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
            except OSError:
                pass

    def clear_all(self):
        """清掉全部批准记录，返回清掉的条数。

        服务启动时调用：上一轮的批准不许在服务重启后残留。写盘
        失败时返回 0 并把内存里读到的条数当没清（调用方只记日志，
        不拦启动）。"""
        with self._lock:
            data = self._load()
            count = len(data)
            if count == 0:
                return 0
            try:
                self.file_path.parent.mkdir(parents=True, exist_ok=True)
                self.file_path.write_text("{}", encoding="utf-8")
            except OSError:
                return 0
            return count


def round_scope(base_scope, task_id):
    """把外部作用域（对话 id 等隔离键）绑到本轮任务上，得到本轮
    作用域。批准只顶一轮的落点在这里：新任务的 task_id 不同，
    作用域就不同，上一轮的批准在新一轮天然查不到。base_scope
    为空时只用 task_id 兜底。"""
    if base_scope:
        return f"{base_scope}:task:{task_id}"
    return f"task:{task_id}"


def default_store_path():
    """默认批准文件路径：工作区 .audit/matter_approvals.json，
    和网关默认审计日志同目录（同一套 TWELVE_WORKSPACE/cwd 口径）。"""
    import os

    workspace = os.environ.get("TWELVE_WORKSPACE") or os.getcwd()
    return os.path.join(workspace, ".audit", "matter_approvals.json")
