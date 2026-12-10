# tools/permissions.py（第一批工具共用的权限判断）
# 作用：所有工具共用一套权限判断（GPT 的建议）——文件工具和跑命令工具
# 都调这里，不各写一套：
#   - 路径权限：固定工作区 + 真实路径比对防穿越 + 密钥黑名单 +
#     .env 只写不读（Hermes 的做法）+ 审计日志不可直接改。
#     密钥/.env 的判断看解析后的真实路径，不只看用户输入的名字；
#     .backups/ 下的备份按它备份的原文件判断。
#   - 命令分级：Tier 2 硬禁 / Tier 1 需确认 / Tier 0 自动放行，
#     校验在执行前跑，字符归一化 + 按 | && || ; 拆段逐段查；
#     命令头先归一化（去路径、去 .exe/.com/.bat/.cmd 后缀、小写）再比对，
#     全路径和带后缀的写法绕不过硬禁；解释器内联代码
#     （python -c / -m、node -e 等）是 Tier 1。
#   - 路径保护比对一律大小写不敏感：Windows 文件系统不分大小写，
#     .ENV 就是 .env，.GIT 就是 .git，大写写法绕不过保护。
#   - 确认有效性：确认必须当场、当次、来自 BOOS 本人；带作用域的确认
#     必须和本次操作完全一致，一次确认只顶一次操作。
#
# 诚实说明：这套分级防的是误操作和提示注入下的灾难命令，不是防存心
# 绕过的——有决心绕过总能找到办法（Hermes 官方文档原话：终端能绕过
# 文件工具的写保护）。真正的隔离靠 OS 层（Box 上先测 gVisor），
# 第一批先做到“误操作伤不到电脑”。

import base64
import os
import posixpath
import re
import unicodedata
from pathlib import Path

from tools.errors import PermissionDenied, ToolError

# _SECRET_COMPONENTS：路径里任何一段出现这些名字，整个文件都不可碰。
_SECRET_COMPONENTS = {".git", ".ssh"}
# _SECRET_SUFFIXES：文件名以这些结尾，不可碰。
_SECRET_SUFFIXES = (".pem", ".key")
# _SECRET_PREFIXES：文件名以这些开头，不可碰。
_SECRET_PREFIXES = ("id_rsa",)


def _is_secret_blocked(path):
    """是不是密钥文件（黑名单）：.git/、.ssh/、*.pem、*.key、id_rsa*。
    比对大小写不敏感：Windows 上 .GIT 就是 .git。"""
    for part in Path(path).parts:
        if part.lower() in _SECRET_COMPONENTS:
            return True
        lower = part.lower()
        if lower.endswith(_SECRET_SUFFIXES) or lower.startswith(_SECRET_PREFIXES):
            return True
    return False


def _is_env_file(path):
    """是不是 .env 类文件：.env、.env.local、.env.production、.envrc。
    比对大小写不敏感：Windows 上 .ENV 就是 .env。"""
    for part in Path(path).parts:
        low = part.lower()
        if low == ".env" or low.startswith(".env.") or low == ".envrc":
            return True
    return False


# 备份文件名：<原路径编码后>_<时间戳>.bak，时间戳是 %Y%m%dT%H%M%S%f。
# 路径分隔符用 %2F 式转义（% → %25，/ → %2F，\ → %5C，_ → %5F）：
# 以前是把 / 换成 __，a/b.txt 和字面就叫 a__b.txt 的文件会撞同一个
# 备份名；_ 不转的话 a__b.txt 编完还是 a__b.txt，解码时分不清它是
# 字面 __ 还是 / 转过来的。% 编码是一一对应的，撞不上。
# _original_from_backup_name 解码时认新编码（%2F/%5C/%25/%5F）；
# 四个标记一个都没有的旧备份按老办法（__ → /）解，老备份不至于
# 一下子认不出来。
_BACKUP_NAME_RE = re.compile(r"^(.*)_(\d{8}T\d{12})\.bak$")


def _encode_backup_name(rel_path):
    r"""把工作区里的相对路径编成备份文件名里的一段：/ 和 \ 用 %2F/%5C
    转义，% 先转成 %25，_ 转成 %5F（不先转 %，字面带 %2F 的文件名
    解码时会串；不转 _，字面 a__b.txt 和 a/b.txt 解码时分不清）。"""
    return (
        str(rel_path)
        .replace("%", "%25")
        .replace("/", "%2F")
        .replace("\\", "%5C")
        .replace("_", "%5F")
    )


# 回收站文件名：<原名>_<时间戳>，时间戳同 _timestamp() 的格式
# （%Y%m%dT%H%M%S%f）。删 .env 时 files.py 把它改名搬进 .trash/，
# 名字变成 .env_<时间戳>——按原名判断时必须先把时间戳剥掉，
# 不然 .env 只写不读的规矩被改名绕过（letter36 评审 F1）。
_TRASH_NAME_RE = re.compile(r"^(.*)_(\d{8}T\d{12})$")


def _original_from_trash_name(filename):
    """把 .trash/ 里的文件名还原成它删除前的原名。
    循环剥离末尾所有 _<时间戳> 后缀，防止嵌套改名绕过权限判断（P0-2）。
    还原不出来（不是我们生成的回收站名）返回 None。"""
    current = filename
    stripped_any = False
    while True:
        match = _TRASH_NAME_RE.match(current)
        if not match:
            break
        current = match.group(1)
        stripped_any = True
    return current if stripped_any else None


def _original_from_backup_name(filename):
    """把 .backups/ 里的备份文件名还原成它备份的原路径（工作区里的相对路径）。
    还原不出来（不是我们生成的备份名）返回 None。"""
    match = _BACKUP_NAME_RE.match(filename)
    if not match:
        return None
    encoded = match.group(1)
    if "%2F" in encoded or "%5C" in encoded or "%25" in encoded or "%5F" in encoded:
        return (
            encoded.replace("%2F", "/")
            .replace("%5C", "\\")
            .replace("%5F", "_")
            .replace("%25", "%")
        )
    return encoded.replace("__", "/")


def resolve_in_workspace(workspace_root, rel_path):
    """把一个相对路径解析成工作区内的真实路径（跟随符号链接再比对）。

    越界（../ 穿越、绝对路径在工作区外、符号链接逃逸）一律拒绝。
    返回解析后的绝对路径。
    """
    root = Path(workspace_root).resolve()
    candidate = Path(rel_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise PermissionDenied(f"路径超出工作区，拒绝：{rel_path}")
    return resolved


def resolve_link_parent_in_workspace(workspace_root, rel_path):
    """校验未解析路径（符号链接本体所在父目录）必须落在工作区根目录内（P0-3）。

    resolve_in_workspace 会跟随符号链接并校验最终目标在工作区内；
    对 delete 等会直接操作未解析路径 raw 的入口，还必须确认 raw.parent.resolve()
    也在工作区内，防止误删或移走工作区外指向工作区内的符号链接。
    返回未解析的规范路径 raw。
    """
    root = Path(workspace_root).resolve()
    candidate = Path(rel_path)
    raw = Path(os.path.normpath(candidate if candidate.is_absolute() else (root / candidate)))
    if raw == root:
        return raw
    parent_resolved = raw.parent.resolve()
    if parent_resolved != root and root not in parent_resolved.parents:
        raise PermissionDenied(f"路径超出工作区，拒绝：{rel_path}")
    return raw


def _norm_posix_rel(path_str):
    """把相对路径统一为 POSIX 风格并折叠 . / ..（跨 Windows/Linux 一致）。"""
    text = str(path_str).replace("\\", "/")
    norm = posixpath.normpath(text)
    if norm == ".":
        return ""
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _special_dir_targets(root):
    """解析工作区内 .trash / .backups / .audit 的真实目标（含 symlink/junction）。"""
    targets = {}
    isjunction = getattr(os.path, "isjunction", None)
    for name in (".trash", ".backups", ".audit"):
        special = root / name
        is_junc = bool(isjunction(special)) if isjunction is not None else False
        if not (special.exists() or special.is_symlink() or is_junc):
            continue
        try:
            real = special.resolve()
        except OSError:
            continue
        if real == root or root in real.parents:
            rel_posix = (
                _norm_posix_rel(real.relative_to(root).as_posix())
                if real != root
                else ""
            )
            targets[name] = (real, rel_posix)
    return targets


def _unwrap_derived_chain(rel_posix, alias_prefixes=None, max_steps=64):
    """迭代剥离 .backups/、.trash/、备份编码与回收站时间戳，直至不动点（P0-2）。

    返回整条剥离链上经过的所有 Path（含起点与不动点），确保任意中间或最终派生名
    命中密钥/.env 规则都能被拦截，且受 seen/max_steps 保护必定终止。
    """
    current = _norm_posix_rel(rel_posix)
    chain = []
    seen = set()
    derived = False
    aliases = alias_prefixes or ()

    for _ in range(max_steps):
        if not current:
            break
        chain.append(Path(current))
        state_key = (current, derived)
        if state_key in seen:
            break
        seen.add(state_key)

        parts = [p for p in current.split("/") if p and p != "."]
        if not parts:
            break

        nxt = None
        next_derived = derived

        # 若当前路径落在 .trash / .backups 的 symlink/junction 真实目标下，
        # 先映射回规范特殊目录前缀再剥离。
        low_current = "/".join(p.lower() for p in parts)
        for prefix_low, special_name in aliases:
            if low_current == prefix_low:
                nxt = special_name
                break
            if low_current.startswith(prefix_low + "/"):
                prefix_len = len(prefix_low.split("/"))
                nxt = _norm_posix_rel("/".join([special_name] + parts[prefix_len:]))
                break

        if nxt is None and parts[0].lower() == ".backups" and len(parts) >= 2:
            next_derived = True
            if len(parts) == 2:
                orig = _original_from_backup_name(parts[1])
                if orig is not None:
                    nxt = _norm_posix_rel(orig)
            if nxt is None:
                nxt = _norm_posix_rel("/".join(parts[1:]))
        elif nxt is None and parts[0].lower() == ".trash" and len(parts) >= 2:
            next_derived = True
            orig_head = _original_from_trash_name(parts[1])
            head = orig_head if orig_head is not None else parts[1]
            nxt = _norm_posix_rel("/".join([head] + parts[2:]))
        elif nxt is None and derived:
            for idx, seg in enumerate(parts):
                orig = _original_from_backup_name(seg)
                if orig is None:
                    orig = _original_from_trash_name(seg)
                if orig is not None:
                    replaced = parts[:idx] + [orig] + parts[idx + 1 :]
                    nxt = _norm_posix_rel("/".join(replaced))
                    break

        if nxt is None or (nxt == current and next_derived == derived):
            break
        current = nxt
        derived = next_derived

    return chain


def effective_relative_paths(workspace_root, rel_path):
    """收集 rel_path 在工作区内的全部有效相对路径（含解析路径、原始逻辑路径、
    .trash/.backups 符号链接/junction 映射路径及迭代剥离到不动点的整条链，P0-2）。"""
    root = Path(workspace_root).resolve()
    resolved = resolve_in_workspace(root, rel_path)
    rel_resolved = resolved.relative_to(root)

    candidate = Path(rel_path)
    raw = Path(
        os.path.normpath(
            candidate if candidate.is_absolute() else (root / candidate)
        )
    )
    try:
        rel_raw = raw.relative_to(root)
    except ValueError:
        rel_raw = None

    special_targets = _special_dir_targets(root)
    alias_prefixes = []
    for name in (".trash", ".backups"):
        entry = special_targets.get(name)
        if entry is not None:
            _real, rel_posix = entry
            if rel_posix and rel_posix.lower() != name:
                alias_prefixes.append((rel_posix.lower(), name))
    alias_prefixes.sort(key=lambda item: len(item[0]), reverse=True)

    seeds = []
    for p in (rel_resolved, rel_raw):
        if p is not None:
            posix = _norm_posix_rel(p.as_posix())
            if posix and posix not in seeds:
                seeds.append(posix)

    for name in (".trash", ".backups"):
        entry = special_targets.get(name)
        if entry is None:
            continue
        special_real, _rel_posix = entry
        if resolved != special_real and special_real in resolved.parents:
            tail = resolved.relative_to(special_real)
            mapped = _norm_posix_rel(f"{name}/{tail.as_posix()}")
            if mapped and mapped not in seeds:
                seeds.append(mapped)

    all_paths = []
    seen_str = set()
    for seed in seeds:
        for p in _unwrap_derived_chain(seed, alias_prefixes=alias_prefixes):
            key = p.as_posix().lower()
            if key not in seen_str:
                seen_str.add(key)
                all_paths.append(p)
    return all_paths


def classify_effective_sensitivity(workspace_root, rel_path):
    """按不动点有效路径判断目标是否为密钥或 .env 类派生文件（P0-2）。

    classify_path 与 tools/files.py 的 _backup 共用本判定，杜绝两处口径分叉。
    返回 "secret" / "env" / None。
    """
    paths = effective_relative_paths(workspace_root, rel_path)
    if any(_is_secret_blocked(p) for p in paths):
        return "secret"
    if any(_is_env_file(p) for p in paths):
        return "env"
    return None


def _is_under_special_dir(workspace_root, rel_path, special_name):
    """判断路径（含原始逻辑路径及 symlink/junction 解析目标）是否落在指定特殊目录下。"""
    root = Path(workspace_root).resolve()
    resolved = resolve_in_workspace(root, rel_path)
    rel_resolved = resolved.relative_to(root)
    if rel_resolved.parts and rel_resolved.parts[0].lower() == special_name:
        return True
    candidate = Path(rel_path)
    raw = Path(
        os.path.normpath(
            candidate if candidate.is_absolute() else (root / candidate)
        )
    )
    try:
        rel_raw = raw.relative_to(root)
    except ValueError:
        rel_raw = None
    if rel_raw is not None and rel_raw.parts and rel_raw.parts[0].lower() == special_name:
        return True
    entry = _special_dir_targets(root).get(special_name)
    if entry is not None:
        special_real, rel_posix = entry
        if rel_posix and (resolved == special_real or special_real in resolved.parents):
            return True
    return False


def classify_path(workspace_root, rel_path, action):
    """判断一个文件操作允不允许：返回 (allowed, reason)。

    action 是 read / write / edit / delete / list。
    规则（按顺序查，先查到的先生效）：
      1. 超出工作区 → 拒绝。
      2. 密钥文件（.git/、.ssh/、*.pem、*.key、id_rsa*）→ 一律拒绝。
      3. .env 类文件 → 只写不读：读/改（edit）拒绝，覆写（write）/删允许。
      4. .audit/ 目录 → 只读不写：审计日志不能用文件工具直接改。
      5. 其他 → 允许。
    密钥/.env 的判断走 classify_effective_sensitivity：对解析路径、原始逻辑路径
    及 .trash/.backups 符号链接/junction 映射路径迭代剥离到不动点，堵死嵌套
    trash/backups/后缀组合绕过（P0-2）。
    """
    try:
        sensitivity = classify_effective_sensitivity(workspace_root, rel_path)
    except PermissionDenied as exc:
        return False, str(exc)
    if sensitivity == "secret":
        return False, f"密钥文件，禁止{action}：{rel_path}"
    if sensitivity == "env" and action in ("read", "edit"):
        verb = "读取" if action == "read" else "编辑"
        return False, f".env 文件只写不读，禁止{verb}：{rel_path}"
    if action in ("write", "edit", "delete") and _is_under_special_dir(
        workspace_root, rel_path, ".audit"
    ):
        return False, "审计日志不可直接改写，请走审计接口"
    return True, ""


# ---------- 命令分级 ----------

# Tier 2：写死在代码里的硬禁命令（不可改配置、不可被模型改掉）。
# 只写基本名：比对前命令头会先归一化（去路径、去后缀、小写），
# 所以 shutdown.exe、完整路径、大小写混写都落到同一个名字上。
_TIER2_EXECUTABLES = {
    "sudo", "su", "runas",  # 提权
    "wsl",  # WSL 逃逸
    "format", "shutdown", "reboot", "halt", "poweroff", "mkfs", "diskpart", "bcdedit",
}
# Tier 1：需要 BOOS 确认的命令（装东西、删东西、下载、跑自由代码）。
# 同样只写基本名，比对走归一化后的名字。
_SHELLS = {"sh", "bash", "zsh", "cmd", "powershell", "pwsh"}
# 下载即执行：curl/wget 的输出直接喂给 shell（整条命令上查，不按段查）。
_DOWNLOAD_EXEC_RE = re.compile(
    r"\b(curl|wget)\b[^|;&]*\|\s*(sh|bash|powershell|pwsh)\b"
    r"|\bInvoke-Expression\b|\biex\s*\(",
    re.IGNORECASE,
)
# Windows 危险组合：del /s、rd /s、format 等（按段查）。
_TIER2_SEGMENT_RES = [
    re.compile(r"^\s*rm\s+.*-[a-z]*r[a-z]*f\b.*\s(/\*|/|\*|C:\\|C:/|C:)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(rd|rmdir)\s+.*/s\b", re.IGNORECASE),
    re.compile(r"^\s*del\s+.*/s\b", re.IGNORECASE),
    re.compile(r"^\s*Remove-Item\b.*-Recurse\b.*\s(/|C:\\|C:/|C:)\s*$", re.IGNORECASE),
]

# 内联代码解释器：python -c / python -m、node -e 这类“现拼的代码”
# 不经过文件，直接跑——必须当 Tier 1（要 BOOS 确认）。
# 注意：python script.py（跑已经写好的脚本文件）还是 Tier 0，
# 因为文件写进去的时候已经要过一次确认；内联代码没经过这一关。
# 完整路径也认（比如 .venv/bin/python）：只看可执行文件的基本名。
_INTERPRETER_INLINE_FLAGS = {
    "python": {"-c", "-m", "-"},
    "python3": {"-c", "-m", "-"},
    "py": {"-c", "-m", "-"},
    "node": {"-e", "--eval"},
    "ruby": {"-e"},
    "perl": {"-e"},
    "php": {"-r"},
}


def _program_name(token):
    """取命令头的可执行文件名（去路径、去后缀、小写），比如
    "C:/x/.venv/Scripts/python.exe" → "python"，
    "C:\\Windows\\System32\\shutdown.exe" → "shutdown"。
    反斜杠先换成正斜杠再取最后一段：在 Linux 上跑 Windows 路径的
    分类测试时，pathlib 会把反斜杠当普通字符，直接取 name 会拿到
    整条路径，所以这里不用 Path。Windows 上可执行的后缀不只 .exe，
    .com、.bat、.cmd 也去掉。"""
    text = str(token).replace("\\", "/").strip()
    name = text.rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".com", ".bat", ".cmd"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def _normalize_arg(arg):
    """字符归一化：全角转半角（防全角字符绕过检查），去首尾空白。"""
    return unicodedata.normalize("NFKC", str(arg)).strip()


def _split_segments(text):
    """按 | && || ; 拆段（引号内的不拆），逐段检查。"""
    segments = []
    current = []
    in_single = False
    in_double = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            current.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            current.append(ch)
        elif not in_single and not in_double and ch in "|&;":
            segments.append("".join(current))
            current = []
            # &&、|| 当作一个分隔符跳过。
            if i + 1 < len(text) and text[i + 1] == ch:
                i += 1
        else:
            current.append(ch)
        i += 1
    segments.append("".join(current))
    return [seg for seg in segments if seg.strip()]


def _tokens(segment):
    """一段命令按空白切词（引号内的空格不切，够检查用）。"""
    tokens = []
    current = []
    in_single = False
    in_double = False
    for ch in segment:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch.isspace() and not in_single and not in_double:
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


# 根目标：rm -rf、Remove-Item -Recurse 删到这些地方就是删整盘。
_ROOT_TARGETS = {"/", "/*", "*", "c:\\", "c:/", "c:"}


def _rm_rf_root(lower_tokens):
    """rm + -r/-f 组合 + 根目标 → 真删整盘。
    拆开的 -r -f 也算（把所有 - 开头的词的字母拼起来看）。"""
    flags = "".join(t[1:] for t in lower_tokens[1:] if t.startswith("-") and len(t) > 1)
    if "r" not in flags or "f" not in flags:
        return False
    return any(t in _ROOT_TARGETS for t in lower_tokens[1:])


def _remove_item_recurse_root(lower_tokens):
    """Remove-Item -Recurse + 根目标 → 真删整盘。"""
    if "-recurse" not in lower_tokens:
        return False
    return any(t in _ROOT_TARGETS for t in lower_tokens[1:])


def _check_tokens(tokens):
    """按词表检查一段命令，返回 (tier, reason)，tier 是 2 / 1 / 0。

    命令头先归一化（去路径、去 .exe/.com/.bat/.cmd 后缀、小写）再比对，
    Tier 2 和 Tier 1 的所有比对都走归一化后的名字：shutdown.exe、
    完整路径、大小写混写都落到同一个名字上，绕不过硬禁。
    """
    if not tokens:
        return 0, ""
    prog = _program_name(tokens[0])
    lower_tokens = [t.lower() for t in tokens]
    text = " ".join(tokens).strip()
    if prog in _TIER2_EXECUTABLES:
        return 2, f"硬禁命令：{tokens[0]}"
    # 危险组合也按归一化后的程序名查：全路径/带后缀的 rd、del、rm、
    # Remove-Item 同样拦住。下面的 _TIER2_SEGMENT_RES 是第二道网
    # （直接比整段文本），两道都留着。
    if prog in {"rd", "rmdir", "del"} and "/s" in lower_tokens:
        return 2, f"硬禁命令：{text}"
    if prog == "rm" and _rm_rf_root(lower_tokens):
        return 2, f"硬禁命令：{text}"
    if prog == "remove-item" and _remove_item_recurse_root(lower_tokens):
        return 2, f"硬禁命令：{text}"
    for pattern in _TIER2_SEGMENT_RES:
        if pattern.search(text):
            return 2, f"硬禁命令：{text}"
    # 解释器内联代码（python -c / -m、node -e 等）：现拼的代码直接跑，
    # 没经过“写文件要确认”那一关，必须当 Tier 1。
    # 例外：python -m pytest 是跑测试（白名单里的日常命令），不是现拼代码——
    # 测试文件写进去的时候已经要过一次确认，和跑写好的脚本一样，不按内联代码算。
    # 注意：内联代码的内容不做静态分析（Python 代码没法用命令规则查），
    # 所以只升到 Tier 1 而不是 Tier 2——确认时 BOOS 能看到完整命令原文，
    # 由他判断；想彻底堵住要靠 OS 层隔离（Box 上测 gVisor）。
    inline_flags = _INTERPRETER_INLINE_FLAGS.get(prog)
    if inline_flags is not None and any(tok in inline_flags for tok in tokens[1:]):
        if not _is_pytest_module_run(tokens):
            return 1, "跑解释器内联代码，需要确认"
    # shell 解释器带自由代码：先按 Tier 1 处理，里面的内容另行逐段查。
    if prog in _SHELLS:
        return 1, "跑 shell 自由代码，需要确认"
    if (prog == "pip" or "pip" in lower_tokens) and (
        "install" in lower_tokens or "uninstall" in lower_tokens
    ):
        return 1, "装/卸 Python 包，需要确认"
    if prog == "git":
        if "push" in lower_tokens and ("--force" in lower_tokens or "-f" in lower_tokens):
            return 1, "git 强制推送，需要确认"
        if "reset" in lower_tokens and "--hard" in lower_tokens:
            return 1, "git 硬重置，需要确认"
        if "clean" in lower_tokens and "-f" in lower_tokens:
            return 1, "git 强制清理，需要确认"
    if prog in {"rm", "del", "rmdir", "rd", "remove-item", "unlink"}:
        return 1, "删除文件/目录，需要确认"
    if prog in {"curl", "wget", "invoke-webrequest"}:
        return 1, "联网下载，需要确认"
    if prog in {"npm", "pnpm", "yarn"} and (
        "install" in lower_tokens or "add" in lower_tokens or "i" in lower_tokens
    ):
        return 1, "装 npm 包，需要确认"
    if prog == "reg" and len(lower_tokens) > 1 and lower_tokens[1] in {"add", "delete"}:
        return 1, "改注册表，需要确认"
    return 0, ""


def _check_segment(segment):
    """检查一段命令文本，返回 (tier, reason)：先按空白切词，再按词表查。"""
    return _check_tokens(_tokens(segment))


def _decode_powershell_encoded(text):
    """解 powershell -EncodedCommand 的 base64：PowerShell 默认用
    UTF-16LE 编码命令。raw 里有 NUL 字节时一定是 UTF-16LE（UTF-8
    命令里不会有 NUL）；没有 NUL 时，UTF-16LE 解出来是乱码、UTF-8
    解出来是干净可打印文本就用 UTF-8 那份——以前 UTF-16LE 先试，
    偶数长度字节解 UTF-16LE 几乎不失败，UTF-8 回落基本是死代码，
    echo hello 这类 UTF-8 编码的命令在确认理由里显示成乱码。
    都解不开返回 None（调用方明确标注“解不出来”，不静默放行）。"""
    try:
        raw = base64.b64decode(text, validate=True)
    except ValueError:
        return None
    t16 = None
    try:
        t16 = raw.decode("utf-16-le")
    except UnicodeDecodeError:
        t16 = None
    if t16 is not None and b"\x00" in raw:
        return t16
    t8 = None
    try:
        t8 = raw.decode("utf-8")
    except UnicodeDecodeError:
        t8 = None
    if t16 is not None and t8 is not None and _looks_like_plain_text(t8):
        return t8
    if t16 is not None:
        return t16
    return t8


def _looks_like_plain_text(text):
    """判断一段解出来的文本是不是干净可打印的命令样文本。

    每个字符都得是可打印 ASCII / 空白 / CJK 常用字或标点，且要么含
    空格、要么整个像个命令词（字母数字及点、下划线、连字符、斜杠、
    反斜杠、冒号、分号、美元符、@、百分号、加号、等号和 CJK）。
    用来区分 UTF-8 解出来的真文本和 UTF-16LE 误解出来的乱码——
    比如 UTF-16LE 的“你好”按 UTF-8 解是 `O}Y，含反引号和花括号，
    不像命令词，不会误判成 UTF-8。"""
    if not text:
        return False
    for ch in text:
        o = ord(ch)
        if 0x20 <= o <= 0x7E or ch in "\n\r\t":
            continue
        if 0x4E00 <= o <= 0x9FFF or 0x3000 <= o <= 0x303F:
            continue
        return False
    if " " in text or "\t" in text or "\n" in text:
        return True
    word_chars = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/\\:;$@%+="
    )
    return all(
        ch in word_chars or 0x4E00 <= ord(ch) <= 0x9FFF for ch in text
    )


# PowerShell 的参数表（5 号：powershell.exe 的参数名）。
# PowerShell 认“无歧义前缀”：-ep 就是 -executionpolicy、-Com 就是
# -command 的缩写，写全写缩写都一样跑——分类器以前只认全写，
# 缩写就漏查（-ep Bypass 后面的 Bypass 被当成位置参数，真正的
# -Command 再也扫不到，硬禁就这么绕过去了）。
# kind：code（后面跟命令）、encoded（后面跟 base64 命令）、
# value（后面跟一个值，找 -c 时要跳过值再找）、flag（开关，没值）。
_POWERSHELL_PARAMS = {
    "-command": "code",
    "-commandwithargs": "code",
    "-encodedcommand": "encoded",
    "-executionpolicy": "value",
    "-configurationname": "value",
    "-workingdirectory": "value",
    "-inputformat": "value",
    "-outputformat": "value",
    "-psconsolefile": "value",
    "-version": "value",
    "-windowstyle": "value",
    "-settingsfile": "value",
    "-file": "value",
    "-noprofile": "flag",
    "-noninteractive": "flag",
    "-nologo": "flag",
    "-sta": "flag",
    "-mta": "flag",
}
# 短写法（全写之外的常用缩写，PowerShell 自己也认）：-c 是 -command，
# -enc 是 -encodedcommand，-ep 是 -executionpolicy——-ep 不是全写的
# 字符串前缀（全写是 ex…，缩写是 ep），前缀规则认不出来，只能显式映射。
_POWERSHELL_SHORT_FORMS = {
    "-c": "-command",
    "-enc": "-encodedcommand",
    "-ep": "-executionpolicy",
}


def _resolve_powershell_param(token):
    """把一个 PowerShell 参数 token 解析成（标准名，kind）。

    先认全写和短写法（-c、-enc）；再认无歧义前缀（-ep → -executionpolicy）；
    前缀对上多个时按最严的那个算（比如 -Com 同时是 -command 和
    -commandwithargs 的前缀，两个都是 code，就按 code 算；code 和 value
    混着的也按 code 算，下一位当内含命令查）——往严里认，宁可多查、
    不漏查。对不上的返回 (None, None)，调用方当普通选项跳过继续扫。
    """
    lower = token.lower()
    if lower in _POWERSHELL_SHORT_FORMS:
        name = _POWERSHELL_SHORT_FORMS[lower]
        return name, _POWERSHELL_PARAMS[name]
    if lower in _POWERSHELL_PARAMS:
        return lower, _POWERSHELL_PARAMS[lower]
    if not (lower.startswith("-") or lower.startswith("/")):
        return None, None
    # / 前缀也当 - 用（powershell -Command 和 /Command 都认）。
    name = "-" + lower.lstrip("-/")
    matches = [p for p in _POWERSHELL_PARAMS if p.startswith(name)]
    if not matches:
        return None, None
    kinds = {_POWERSHELL_PARAMS[m] for m in matches}
    if kinds == {"code"} or kinds == {"encoded"}:
        return matches[0], _POWERSHELL_PARAMS[matches[0]]
    if kinds == {"value"}:
        return matches[0], "value"
    if kinds == {"flag"}:
        return matches[0], "flag"
    # 混着的（比如 -c 前缀同时对上 code 和 value）：往严里认，按 code 算。
    for match in matches:
        if _POWERSHELL_PARAMS[match] in ("code", "encoded"):
            return match, _POWERSHELL_PARAMS[match]
    return matches[0], _POWERSHELL_PARAMS[matches[0]]


def _find_shell_code_flag(normalized):
    """在 shell 的 argv 里找 -c / -EncodedCommand 标志的位置。

    返回 (index, kind)，kind 是 "code"（-c/-command//c//k）或
    "encoded"（-EncodedCommand/-enc）；找不到返回 None。
    只认第一个标志：它后面的一个参数就是内含命令，再往后的 -c
    是内含命令自己的事，不归这里管。

    -c 不一定紧跟在 shell 后面——以前只看 normalized[1]，所以
    bash -lc、bash -l -c、bash --login -c、cmd /d /c、powershell
    -NoProfile -EncodedCommand 全都漏查，里面的硬禁命令只剩 Tier 1。
    找法：从 argv[1] 起按顺序扫选项类 token，第一个非选项 token
    （脚本名/命令名）出现就停——它后面的 -c 是脚本自己的参数，
    不是 shell 的（比如 bash script.sh -c ... 不查）。
    sh/bash/zsh 的选项以 - 开头（-lc 这种合并短标志簇里带 c 的也算，
    和 getopt 的拼法一致）；cmd 的 - 和 / 都算选项前缀，但只认精确匹配
    （/c、/k）；PowerShell 的参数走 _resolve_powershell_param 解析——
    全写、短写法（-c、-enc）、无歧义前缀（-ep、-Com）都认，带值的标志
    跳过值再找。以前 cmd/powershell 分支把任意含 c 的 -xxx 长标志都
    当成 -c 标志簇，powershell -ExecutionPolicy Bypass -Command
    "shutdown /s" 里 Bypass 被当成内含命令查了一遍，真正的 -Command
    再也没人看，硬禁就这么绕过了。
    带值的标志要跳过值再找：-o vi、-ExecutionPolicy Bypass 里的 vi、
    Bypass 都是值，不是位置参数，不能停在那里。
    PowerShell 的缩写（5 号）：-ep、-Com、-CommandWithArgs 都要认出来——
    全写、短写法、无歧义前缀都走 _resolve_powershell_param 解析，
    只认全写就漏查。
    """
    prog = _program_name(normalized[0])
    is_posix = prog in ("sh", "bash", "zsh")
    is_powershell = prog in ("powershell", "pwsh")
    i = 1
    while i < len(normalized):
        token = normalized[i]
        lower = token.lower()
        if token in ("-", "--", "/"):
            return None
        if is_posix:
            if lower == "-c":
                return i, "code"
            if not token.startswith("-"):
                return None
            if token.startswith("--"):
                i += 1
                continue
            if lower == "-o":
                # -o 后面跟一个值（比如 -o vi），跳过它再找。
                i += 2
                continue
            if len(token) > 2 and "c" in token[1:].lower():
                return i, "code"
            i += 1
            continue
        if is_powershell:
            # PowerShell：全写、短写法、缩写都先解析再定性。
            name, kind = _resolve_powershell_param(token)
            if kind == "code":
                return i, "code"
            if kind == "encoded":
                return i, "encoded"
            if kind == "value":
                if name == "-file":
                    # -file 的值是脚本，值后面的全是脚本参数，不查。
                    return None
                i += 2
                continue
            if kind == "flag":
                i += 1
                continue
            # 不认识的选项：跳过继续扫（别停在那儿，后面的 -Command 还要找）。
            if not (token.startswith("-") or token.startswith("/")):
                return None
            i += 1
            continue
        # cmd：只认精确匹配 /c /k，其他长标志跳过继续扫。
        if lower in ("/c", "/k"):
            return i, "code"
        if not (token.startswith("-") or token.startswith("/")):
            return None
        i += 1
    return None


def classify_command(argv):
    """给一条结构化命令分级：返回 (tier, reason)。

    argv 必须是命令列表（["python", "script.py"]），不接受拼好的字符串——
    模型拼 shell 字符串是 GPT 指出的隐患，结构化调用从源头上堵住它。
    分级顺序：先查整条命令的“下载即执行”，再按 argv 原样查命令头
    （带空格的完整路径不能先拼串再切词），再按段逐段查，最后查
    shell -c 里面的自由代码；先硬禁后需确认。
    5 号（BOOS 2026-11-12 定）：白名单 + 有风险的先问——前面几关都没
    拦住的命令，不再默认放行：只放行清单上的日常命令（见
    _is_whitelisted_command），不在清单上的先问 BOOS（Tier 1）。
    """
    if isinstance(argv, str) or not isinstance(argv, (list, tuple)):
        raise ToolError("命令必须用列表传，比如 [\"python\", \"script.py\"]，不接受拼好的字符串")
    if not argv:
        raise ToolError("命令不能为空")
    normalized = [_normalize_arg(arg) for arg in argv]
    if not any(normalized):
        raise ToolError("命令不能为空")
    joined = " ".join(normalized)
    if _DOWNLOAD_EXEC_RE.search(joined):
        return 2, "硬禁命令：下载即执行（curl/wget 的输出喂给 shell）"
    # 先按 argv 原样查一遍命令头：带空格的完整路径（比如
    # C:\Program Files\Git\bin\git.exe）拼成字符串再切词，会从空格处
    # 把路径切断，命令头就认不出来了。
    worst_tier, worst_reason = _check_tokens(normalized)
    if worst_tier == 2:
        return 2, worst_reason
    # 再按 | && || ; 拆段逐段查（shell 链式命令、内嵌的第二条命令）。
    segments = _split_segments(joined)
    for segment in segments:
        tier, reason = _check_segment(segment)
        if tier > worst_tier:
            worst_tier, worst_reason = tier, reason
            if tier == 2:
                return 2, reason
    # sh/bash/cmd/powershell -c "..."：把引号里的内容也当命令查。
    # 命令头同样先归一化（全路径的 cmd.exe 也认），-Command 大小写不敏感。
    # -c 标志的位置用 _find_shell_code_flag 找：-lc、-l -c、--login -c、
    # cmd /d /c、cmd /k（执行命令后留住窗口，和 /c 同类）里的命令也要查；
    # powershell 的 -EncodedCommand 在 -NoProfile 这类标志后面时也要找到。
    if _program_name(normalized[0]) in _SHELLS:
        found = _find_shell_code_flag(normalized)
        if found is not None and found[0] + 1 < len(normalized):
            idx, kind = found
            if kind == "code":
                inner = normalized[idx + 1]
                for segment in _split_segments(inner):
                    tier, reason = _check_segment(segment)
                    if tier == 2:
                        return 2, reason
                    if tier > worst_tier:
                        worst_tier, worst_reason = tier, reason
            else:
                # powershell -EncodedCommand/-enc：base64 包起来的命令也要拆开查。
                # 解出来的内容按同一套规则查（比如编进去一个 shutdown 也进 Tier 2）；
                # 解出来的原命令（截断到 200 字）写进确认理由里，让 BOOS 点头时
                # 看得懂里面是什么，而不是对着一串 base64 点头。解不开就明确标注
                #“解不出来”，内容未检查。
                decoded = _decode_powershell_encoded(normalized[idx + 1])
                if decoded is None:
                    # shell 本身已经是 Tier 1，这里只换理由：让 BOOS 知道这串
                    # base64 解不出来、内容没检查过，不能让他对着看不懂的东西点头。
                    worst_tier, worst_reason = (
                        1,
                        "内含编码命令（-EncodedCommand），解不出来，内容未检查，需要确认",
                    )
                else:
                    for segment in _split_segments(decoded):
                        tier, reason = _check_segment(segment)
                        if tier == 2:
                            return 2, reason
                        if tier > worst_tier:
                            worst_tier, worst_reason = tier, reason
                    shown = decoded if len(decoded) <= 200 else decoded[:200] + "……"
                    if worst_tier <= 1:
                        worst_tier, worst_reason = 1, f"跑 shell 编码命令，需要确认：{shown}"
    if worst_tier == 1:
        return 1, worst_reason
    # 5 号（BOOS 2026-11-12 定）：白名单 + 有风险的先问 BOOS。
    # 前面几关都没拦住的命令，不再默认放行——只放行清单上的日常命令，
    # 不在清单上的先问 BOOS（Tier 1），硬禁的还是 Tier 2。
    # 黑名单永远加不完（5 号的缩写绕过就是例子），默认放行等于没设防。
    if _is_whitelisted_command(normalized):
        return 0, ""
    return 1, "不在日常命令白名单里，先问 BOOS 再跑"


# ---------- 白名单（5 号） ----------

# 白名单：只放行清单上的日常命令——只看不改的那些（查版本、看状态、
# 跑测试、跑已经写好的脚本）。不在清单上的命令一律先问 BOOS（Tier 1），
# 硬禁的还是 Tier 2。清单要加命令时，在这里加一行、写清为什么。
# 注意：白名单只认“程序名 + 关键参数”，不认完整命令串——参数里拼进
# 别的命令（比如 echo 后面跟个 ; rm）没有 shell 拼串，跑不起来；
# 分段检查和 shell 内含命令检查那两关还会再查一遍，多一层保险。


def _is_pytest_module_run(tokens):
    """是不是 python -m pytest（跑测试）：tokens[0] 是 python，
    后面有 -m pytest。跑测试不是现拼代码——测试文件写进去的时候
    已经要过一次确认，和跑写好的脚本一样，白名单里有它。"""
    if _program_name(tokens[0]) not in ("python", "python3", "py"):
        return False
    lower = [t.lower() for t in tokens[1:]]
    if "-m" not in lower:
        return False
    idx = lower.index("-m")
    return idx + 1 < len(lower) and lower[idx + 1] == "pytest"


def _is_whitelisted_command(normalized):
    """这条命令在不在日常命令白名单里（在就 Tier 0，不用问）。

    normalized 是归一化后的 argv（去路径、去后缀、小写在程序名上做过，
    参数原样）。只认这几类：
    - 只查版本/帮助：任何程序都行，不改东西；
    - git 只读子命令：看状态、看差别、看历史、看分支、看某次提交；
    - 跑测试：pytest 本身，或 python -m pytest；
    - 跑已经写好的脚本文件（.py / .js）：文件写进去的时候已经要过一次确认；
    - 只看不改的查看命令：列文件、打印文字、找程序在哪、看是谁在哪台机器。
    """
    prog = _program_name(normalized[0])
    args = [t.lower() for t in normalized[1:]]
    # 只查版本/帮助：任何程序都行，不改东西。
    if args and all(a in ("--version", "-v", "--help", "-h", "version") for a in args):
        return True
    # git 只读子命令：看状态、看差别、看历史、看分支、看某次提交。
    if prog == "git" and args and args[0] in ("status", "diff", "log", "branch", "show", "rev-parse"):
        return True
    # 跑测试：pytest 本身，或 python -m pytest。
    if prog == "pytest":
        return True
    if prog in ("python", "python3", "py") and args[:2] == ["-m", "pytest"]:
        return True
    # 跑已经写好的脚本文件：文件写进去的时候已经要过一次确认，
    # 这里只跑它，不现拼代码。
    if prog in ("python", "python3", "py") and args and args[0].endswith(".py"):
        return True
    if prog == "node" and args and args[0].endswith(".js"):
        return True
    # 只看不改的查看命令：列文件、打印文字、找程序在哪、看是谁在哪台机器。
    if prog in ("ls", "dir", "echo", "where", "which", "whoami", "hostname"):
        return True
    return False


# ---------- 确认有效性（十一的做法） ----------

# 确认必须当场、当次、来自 BOOS 本人：高风险操作要 BOOS 明确点头才行。
# 工具层自己没法替 BOOS 点头，所以 confirmed 的含义是调用方的担保，
# 不是工具层独立核实过的事实：
#   - True（布尔值）：调用方担保“BOOS 在本轮、当场、针对这一次操作
#     点过头了”。这是兼容旧调用的写法，审计里记为 caller-attested；
#     调用方（聊天层/命令行）必须每次现问现拿，绝不能拿上一次的确认
#     顶这一次的，也不能默认传 True。
#   - dict {"by": ..., "scope": ...}：带作用域的确认，scope 必须和
#     expected_scope（本次操作的精确描述，比如 "run:python -c ..."、
#     "write:notes/a.txt"）完全一致才算数；对不上就拒绝——
#     一次确认只能顶一次操作，这是推荐的写法。
# 返回 (status, reason)：status 是 "user-scoped" / "caller-attested" /
# None（None 表示没拿到有效确认）；reason 是拒绝时的原因。


def resolve_confirmation(confirmed, expected_scope):
    """判断一次确认是不是有效：返回 (status, reason)。"""
    if isinstance(confirmed, dict):
        scope = confirmed.get("scope")
        if scope is None:
            return None, "确认里没有写清是针对哪个操作，拒绝"
        if str(scope) != str(expected_scope):
            return None, "确认和本次操作对不上，拒绝（一次确认只顶一次操作）"
        return "user-scoped", ""
    if confirmed is True:
        return "caller-attested", ""
    return None, "需要 BOOS 确认后才能做"


def confirmation_scope_for_command(argv):
    """给一条命令算确认作用域：调用方拿 BOOS 的点头时，就按这个格式写 scope。"""
    return "run:" + " ".join(str(arg) for arg in argv)


def confirmation_scope_for_file(action, rel_path):
    """给一个文件操作算确认作用域：action 是 write / edit / delete。"""
    return f"{action}:{rel_path}"
