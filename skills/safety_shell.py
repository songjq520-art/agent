# skills/safety_shell.py（技能自改安全壳：快照 / 回滚 / 留痕 / 通知 / 保护名单）
# 作用：给「十二自改技能」加一层壳（方案追加决定十七，2026-11-26 BOOS 拍板）。
#   壳的六件，缺一不可：
#   ① 改前快照备份、可回滚——技能的历史版本放进一个专属 git 仓库
#      （借 git 给技能文件管版本，见 CowAgent 可搬清单的施工方式）；
#      每次自改前先把当前状态提交成快照，改完再提交新状态；
#      回滚 = 把某个历史提交里的技能内容原样搬回现行目录，并作为
#      新提交落账（历史只追加、不重写）。
#   ② 逐次留痕——每次真改动、每次回滚、每次被保护名单拦下的尝试，
#      都往 audit.jsonl 追加一条记录（日期时间、技能、动作、改了
#      哪些文件、前后提交号），按日期可查。审计行带 fsync 落盘。
#   ③ 真改了才通知——apply_change / rollback 真产生内容差异时，
#      返回值里带一行通知文本；内容没变（空改）不提交、不产生
#      通知（notification=None），绝不刷通知。
#   ④ 受保护区永不自改——构造时给定的保护名单（自带技能与核心 /
#      性情区技能由接线方传入），以及 SKILL.md frontmatter 里自带
#      metadata.protected = "true" 标记的技能，写路径（改、删、
#      回滚、认账）一律硬拦；拦下的尝试也留痕，但不产生通知。
#      保护判定取「名单 ∪ 基线标记 ∪ 现行标记」的并集：标记只许
#      新增、不许由待认账的现行文件自行撤销——壳外把标记删掉，
#      保护照样生效（复查 F3）。
#   ⑤ 防绕行——壳管得住走壳的写入口，管不住有人绕开壳直接改磁盘
#      上的技能文件；所以每次写操作（自改 / 回滚）动手前先对账：
#      现行目录与「已认可基线」不一致（壳外改动）就硬闸拒绝，绝不
#      把壳外状态默默当成新基线。壳外改动可随时用
#      detect_external_changes 查（发现即留痕、同一批不重复留痕）；
#      唯一吸收它的路是显式调用 adopt_external_changes 认账落账。
#      基线与备份快照是两回事（复查 F2）：基线只由 apply / rollback /
#      adopt 推进，单独记在 baselines.json 里；snapshot 只是备份，
#      技能已漂移时快照直接拒绝，绝不借快照之名更新基线。
#   ⑥ 通知待发箱——真改动的通知除了返回值，还追加进
#      notification_outbox.jsonl 待发箱，不许只活在返回值里；
#      接线方用 pending_notifications 取未确认的、送达后用
#      ack_notifications 确认，确认状态单独落盘、重启不丢。
# 补修轮（2026-12-01，针对贵妃 letter33 复查 F1–F11）新增的硬保证：
#   - 路径与技能名统一校验（F1）：拒绝反斜杠、盘符、绝对路径、
#     「..」、Windows 保留名与尾点/尾空格等跨平台危险形状；技能
#     目录若是符号链接且指向根目录之外，拒绝操作；技能内部出现
#     符号链接同样拒绝（不跟随）。
#   - 全程跨进程文件锁（F6）：每个公开写/读状态入口先拿
#     .skill-safety/shell.lock（flock / msvcrt），「基线核验→写
#     现行→提交镜像→写审计→通知入箱」全程串行，通知编号在锁内
#     分配，不会重复；ack 水位也在锁内原子单调更新。
#   - 操作日志与中断恢复（F4）：apply / rollback / adopt 动手前先
#     在 operations.jsonl 落一条操作意图（op_id、改前/改后内容
#     哈希、通知原文）；任一步失败，操作保持未完成状态，下一个
#     公开入口会先恢复：改动已落盘的补齐镜像提交、审计与通知，
#     没落盘的留 operation_failed 痕并作废——不许出现「已改但
#     通知永久缺失」。
#   - 落盘原子化（F7）：写盘前对整个目标文件树做完整预检（路径
#     冲突如 a.txt 与 a.txt/child 并存、非法名，在落盘前拒绝）；
#     落盘先在暂存目录完整构建并回读校验，再整目录交换，失败
#     自动换回旧目录，不留部分修改。
#   - 待发箱尾行隔离（F5）：追加通知前先检查文件尾——崩溃留下的
#     半行/坏行先原文保全到 notification_outbox.corrupt.log 并
#     截断隔离、留审计，再写新行，绝不让新通知被粘连吞掉；坏行
#     可经 outbox_issues() 显式查到，不静默。
#   - ack 水位从严（F10）：水位必须是真整数（布尔不算）、不为负、
#     不超过待发箱现有最大编号；任一不合即视为损坏——原件保全
#     到 notification_ack.corrupt-<哈希>.json、留审计，并按「全部
#     未确认」处理，绝不让坏水位预确认未来通知。
#   - git 机器协议读文件名（F8）：ls-tree 一律 -z NUL 分隔解析，
#     中文、空格等文件名不产生假外改、回滚不漏文件。
#   - 文本判据收紧（F9）：只有「能按 UTF-8 解码且不含 NUL」才算
#     文本、才做 LF 归一化；含 NUL 的一律按二进制逐字节保全。
#   - 全量对账枚举走 git 历史（F11）：detect 不传技能名时，受管
#     技能全集从全部历史提交的顶层目录枚举，不以镜像工作目录
#     为准——镜像目录缺失也漏不掉有历史的技能。
# 边界（不推翻决定九、十四）：本模块只做壳本身——不接聊天 / 主流程，
#   不实现「自生成技能自动转正」，第一批技能仍须人工点头转正；
#   apply_change 是以后放权自动改时预留的唯一写入口，本块不接调用方。
#   adopt 的 actor 字段只是留痕用的任意字符串，不构成身份认证；
#   可信调用边界由接线方负责，本模块不冒充 actor 是人工批准。
# 关系：改后校验依赖 skills/skill_format.py；目录布局与
#   skills/registry.py 的发现口径一致（root 的一级子目录、含 SKILL.md）。
#   历史仓库与审计日志默认放在 root/.skill-safety/ 下；该目录没有
#   SKILL.md，registry 的 discover 天然跳过它，不会混进技能索引。
#   暂存目录也放在 .skill-safety/staging/ 下（二级目录，同样不会
#   被 discover 误认成技能）。
# 换行符口径：壳内统一以 LF 为文本规范形——十二跑在 Windows 上，
#   技能文件落盘常是 CRLF，若逐字节比对会把「没改」误判成「改了」
#   （假通知、假留痕）。读现行内容、读历史内容、编码传入内容三处
#   都先归一化（\r\n → \n）再比对 / 提交 / 落盘；只有算文本的
#   内容才归一化（判据见上 F9），二进制按原始字节处理、绝不动。

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

from skills.skill_format import SkillFormatError, load_skill_md, parse_skill_md

try:
    from zoneinfo import ZoneInfo

    SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
except Exception:  # 笔记本等环境缺 tzdata 时退回固定 +8（同 curator_shadow_runner 的写法）
    SHANGHAI_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")

try:
    import fcntl
except ImportError:  # Windows 走 msvcrt 分支
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # POSIX 走 fcntl 分支
    msvcrt = None  # type: ignore[assignment]

SKILL_FILE_NAME = "SKILL.md"
HISTORY_DIR_NAME = ".skill-safety"
_GIT_IDENTITY = ("-c", "user.name=shier-skill-safety", "-c", "user.email=skill-safety@localhost")
# 与 registry.activate 的资源口径一致：缓存不是技能内容，不进历史版本。
_IGNORED_PARTS = {"__pycache__"}
_IGNORED_SUFFIXES = {".pyc"}
# Windows 保留设备名：作技能名或路径段都不合法（带扩展名同样保留）。
_WINDOWS_RESERVED = (
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")


class SkillSafetyError(RuntimeError):
    """安全壳操作失败（git 出错、没有可回滚的版本、路径不合法等）。"""


class ProtectedSkillError(SkillSafetyError):
    """目标技能在保护名单里，写路径硬拦。"""


@dataclass
class ChangeResult:
    """一次写操作的结果。changed=False 时 commit 与 notification 均为 None。"""

    skill: str
    changed: bool
    action: str  # "change" | "rollback" | "snapshot" | "adopt_external"
    before_commit: str | None = None
    after_commit: str | None = None
    files: list[str] = field(default_factory=list)
    notification: str | None = None


@dataclass
class AuditRecord:
    """审计留痕一条（audit.jsonl 里的一行）。"""

    timestamp: str  # ISO 8601，北京时间
    date: str  # YYYY-MM-DD，北京时间，按日期查留痕用
    skill: str
    action: str  # "change" | "rollback" | "blocked" | "external_change" | "adopt_external" | "operation_failed" | "operation_conflict" | "outbox_quarantine" | "ack_reset"
    actor: str
    reason: str
    files: list[str] = field(default_factory=list)
    before_commit: str | None = None
    after_commit: str | None = None
    fingerprint: str = ""  # 仅 external_change 用：这批壳外改动的内容指纹，去重靠它
    op_id: str = ""  # 关联 operations.jsonl 里的操作意图（恢复补记去重靠它）


@dataclass
class NotificationEntry:
    """通知待发箱里的一条（notification_outbox.jsonl 的一行）。"""

    id: int  # 待发箱内单调递增序号，ack 按它确认
    timestamp: str  # ISO 8601，北京时间
    date: str  # YYYY-MM-DD，北京时间
    skill: str
    action: str  # "change" | "rollback"
    notification: str  # 通知原文（一行）
    op_id: str = ""  # 关联操作意图：恢复补发时按它去重，不重复入箱


def _is_ignored(rel: PurePosixPath) -> bool:
    return any(part in _IGNORED_PARTS for part in rel.parts) or rel.suffix in _IGNORED_SUFFIXES


def _is_text_bytes(data: bytes) -> bool:
    """文本判据（F9）：能按 UTF-8 严格解码、且不含 NUL 才算文本。

    含 NUL 的内容哪怕恰好能解码也是二进制（如 b"\\x00payload"），
    必须逐字节保全，绝不做换行归一化。
    """
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _normalize_text_bytes(data: bytes) -> bytes:
    """把文本内容归一化成 LF 规范形（\\r\\n → \\n）。

    只有算文本的内容（见 _is_text_bytes）才归一化；二进制原样
    返回——二进制里的 \\r\\n 字节是内容本身，绝不能动。
    """
    if b"\r\n" not in data or not _is_text_bytes(data):
        return data
    return data.decode("utf-8").replace("\r\n", "\n").encode("utf-8")


def _validate_segment(part: str, what: str) -> None:
    """校验单个路径段 / 技能名的形状（F1）：跨平台危险形状一律拒绝。"""
    if not part or part in (".", ".."):
        raise SkillSafetyError(f"{what}不合法（空段或点段）：{part!r}")
    if any(ch in part for ch in ("\\", "/", ":", "\x00")):
        raise SkillSafetyError(f"{what}不合法（含分隔符/盘符/空字节）：{part!r}")
    if part != part.strip() or part.endswith("."):
        raise SkillSafetyError(f"{what}不合法（首尾空格或尾点，Windows 会改名）：{part!r}")
    if part.split(".")[0].lower() in _WINDOWS_RESERVED:
        raise SkillSafetyError(f"{what}不合法（Windows 保留设备名）：{part!r}")


def _validate_skill_name(name: str) -> str:
    """校验技能名（F1）：必须是根目录下一级目录名，不许带任何路径形状。"""
    if not isinstance(name, str) or not name:
        raise SkillSafetyError(f"技能名不合法：{name!r}")
    if name.startswith("."):
        raise SkillSafetyError(f"技能名不合法（不许点开头）：{name!r}")
    _validate_segment(name, "技能名")
    return name


class SkillSafetyShell:
    """技能自改安全壳：管一个技能根目录的快照、受控改写、回滚与留痕。

    root：技能根目录（一级子目录各是一个技能，与 SkillRegistry.discover 同口径）。
    protected_names：保护名单（技能 name）。自带技能、核心/性情区技能
        由接线方在这里传入；名单之外，SKILL.md 自带 protected 标记的
        技能同样受保护（标记以基线为准，现行文件删不掉保护）。
    history_dir：历史仓库与审计日志的存放处，默认 root/.skill-safety。
    now_fn：时钟，测试可注入；默认取北京时间。
    """

    def __init__(
        self,
        root: Path,
        protected_names: Iterable[str] = (),
        history_dir: Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root)
        self._protected = set(protected_names)
        self.history_dir = (
            Path(history_dir) if history_dir is not None else self.root / HISTORY_DIR_NAME
        )
        self.repo_dir = self.history_dir / "repo"
        self.audit_path = self.history_dir / "audit.jsonl"
        self.outbox_path = self.history_dir / "notification_outbox.jsonl"
        self.ack_path = self.history_dir / "notification_ack.json"
        self.baselines_path = self.history_dir / "baselines.json"
        self.journal_path = self.history_dir / "operations.jsonl"
        self.lock_path = self.history_dir / "shell.lock"
        self.quarantine_path = self.history_dir / "notification_outbox.corrupt.log"
        self._now_fn = now_fn or (lambda: datetime.now(SHANGHAI_TZ))

    # ---------- 跨进程文件锁（F6） ----------

    @contextlib.contextmanager
    def _locked(self):
        """全壳串行锁：覆盖一次公开操作的完整事务（核验→写→提交→留痕→入箱）。

        同一时刻只许一个进程/线程在壳里动手，杜绝编号重复、闸后
        竞态与镜像交错。锁文件常驻 .skill-safety/shell.lock。
        """
        self.history_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            elif msvcrt is not None:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                    os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            yield
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                elif msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)

    # ---------- 保护名单 ----------

    def is_protected(self, name: str) -> bool:
        """技能是否受保护：名单命中，或基线/现行 SKILL.md 带 protected 标记。

        取并集（F3）：基线里有的标记，现行文件删掉也不失效——保护
        只能加、不能由待认账的文件自行撤销。SKILL.md 读不出来时
        不额外拦（文件本身坏了另有校验管），名单命中照样拦。
        """
        _validate_skill_name(name)
        if name in self._protected:
            return True
        if self._baseline_protected(name):
            return True
        skill_file = self.root / name / SKILL_FILE_NAME
        if skill_file.is_file():
            try:
                metadata, _ = load_skill_md(skill_file)
            except (SkillFormatError, OSError):
                return False
            return metadata.metadata.get("protected", "").strip().lower() == "true"
        return False

    def _baseline_protected(self, name: str) -> bool:
        """以已认可基线里的 SKILL.md 判定 protected 标记（F3 的判定基准）。"""
        commit = self._baseline_commit(name)
        if commit is None:
            return False
        data = self._tree_at_commit_raw(commit, name).get(SKILL_FILE_NAME)
        if data is None:
            return False
        try:
            metadata, _ = parse_skill_md(data.decode("utf-8-sig"), dir_name=name)
        except (SkillFormatError, UnicodeDecodeError):
            return False
        return metadata.metadata.get("protected", "").strip().lower() == "true"

    def _guard_write(self, name: str, actor: str, reason: str) -> None:
        """写路径硬拦：受保护技能一律拒绝，并把这次尝试留痕。"""
        if self.is_protected(name):
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill=name,
                    action="blocked",
                    actor=actor,
                    reason=reason or "受保护技能禁止自改",
                )
            )
            raise ProtectedSkillError(
                f"技能 {name!r} 在保护名单内（自带 / 核心 / 性情区技能永不自改），已拦截"
            )

    # ---------- 技能目录读写（内存映射，POSIX 相对路径 → 字节） ----------

    def _skill_dir(self, name: str) -> Path:
        _validate_skill_name(name)
        return self.root / name

    def _checked_skill_dir(self, name: str) -> Path:
        """技能目录，并执行符号链接策略（F1）：技能目录本身若是链接，
        解析目标必须仍是根目录的直接子目录，否则拒绝操作。"""
        skill_dir = self._skill_dir(name)
        if skill_dir.is_symlink():
            resolved_root = self.root.resolve()
            resolved = skill_dir.resolve()
            if resolved.parent != resolved_root or resolved.name != name:
                raise SkillSafetyError(
                    f"技能 {name!r} 的目录是符号链接且指向技能根目录之外，拒绝操作"
                )
        return skill_dir

    def _read_tree(self, name: str) -> dict[str, bytes]:
        """读技能目录的全部内容文件（跳过缓存），键是 POSIX 相对路径。

        技能内部出现符号链接（文件或中间目录）直接报错（F1）：壳不
        跟随链接读技能外的内容，也不会把链接目标当技能内容落账。
        """
        skill_dir = self._checked_skill_dir(name)
        tree: dict[str, bytes] = {}
        if not skill_dir.is_dir():
            return tree
        for item in sorted(skill_dir.rglob("*")):
            rel_path = item.relative_to(skill_dir)
            cursor = skill_dir
            for part in rel_path.parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise SkillSafetyError(
                        f"技能 {name!r} 内部含符号链接 {rel_path.as_posix()!r}，"
                        "安全壳不跟随符号链接，已拒绝"
                    )
            if not item.is_file():
                continue
            rel = PurePosixPath(rel_path.as_posix())
            if _is_ignored(rel):
                continue
            tree[rel.as_posix()] = _normalize_text_bytes(item.read_bytes())
        return tree

    @staticmethod
    def _validate_tree_paths(tree: dict[str, bytes]) -> None:
        """落盘前整树预检（F7）：每条路径形状合法，且不许一条路径既是
        文件又是另一条路径的目录（a.txt 与 a.txt/child 并存）。"""
        keys = set(tree)
        for rel in keys:
            SkillSafetyShell._validate_change_path(rel)
            parts = rel.split("/")
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in keys:
                    raise SkillSafetyError(
                        f"文件树路径冲突：{'/'.join(parts[:i])!r} 同时是文件和目录，"
                        f"与 {rel!r} 并存，未落盘"
                    )

    def _write_tree(self, name: str, tree: dict[str, bytes]) -> None:
        """把内存映射整体落盘（F7）：暂存目录完整构建＋回读校验后整目录交换。

        先预检整树，再在 .skill-safety/staging/ 里把目标内容全建好、
        逐字节回读核对，最后用两次改名把新目录换到位、旧目录删掉；
        中途失败自动把旧目录换回，现行目录不会停在部分修改状态。
        缓存文件（__pycache__ 等）不属于技能内容，从旧目录原样带过去。
        """
        self._validate_tree_paths(tree)
        skill_dir = self._checked_skill_dir(name)
        staging_base = self.root / HISTORY_DIR_NAME / "staging"
        staging_base.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=staging_base))
        backup: Path | None = None
        try:
            for rel_posix, data in tree.items():
                target = staging.joinpath(*PurePosixPath(rel_posix).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if skill_dir.is_dir():
                for item in sorted(skill_dir.rglob("*")):
                    if item.is_file():
                        rel = PurePosixPath(item.relative_to(skill_dir).as_posix())
                        if _is_ignored(rel):
                            dest = staging.joinpath(*rel.parts)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(item, dest)
            staged: dict[str, bytes] = {}
            for item in sorted(staging.rglob("*")):
                if item.is_file():
                    rel = PurePosixPath(item.relative_to(staging).as_posix())
                    if not _is_ignored(rel):
                        staged[rel.as_posix()] = item.read_bytes()
            if staged != tree:
                raise SkillSafetyError(f"技能 {name!r} 暂存构建回读校验不过，未落盘")
            if skill_dir.exists() or skill_dir.is_symlink():
                backup = Path(tempfile.mkdtemp(prefix=f"{name}-old-", dir=staging_base))
                backup.rmdir()
                os.replace(skill_dir, backup)
            try:
                os.replace(staging, skill_dir)
            except OSError:
                if backup is not None and backup.exists():
                    os.replace(backup, skill_dir)
                    backup = None
                raise
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)
                backup = None
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup is not None and backup.exists() and not skill_dir.exists():
                os.replace(backup, skill_dir)

    # ---------- git 历史仓库 ----------

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            ["git", *_GIT_IDENTITY, "-C", str(self.repo_dir), *args],
            capture_output=True,
        )
        if check and proc.returncode != 0:
            raise SkillSafetyError(
                f"git {' '.join(args[:2])} 失败：{proc.stderr.decode('utf-8', 'replace').strip()}"
            )
        return proc

    def _ensure_repo(self) -> None:
        if (self.repo_dir / ".git").is_dir():
            return
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["git", "init", "-q", str(self.repo_dir)],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise SkillSafetyError(
                f"git init 失败：{proc.stderr.decode('utf-8', 'replace').strip()}"
            )

    def _mirror_and_commit(self, name: str, message: str) -> str | None:
        """把现行技能目录镜像进历史仓库；有差异才提交，返回提交号。

        没差异返回 None——这是「空改不留痕、不通知」的底层保证。
        注意：镜像提交只是历史记录，不等于推进认可基线；基线由
        调用方在确认整笔操作完成后用 _set_baseline 推进（F2）。
        """
        self._ensure_repo()
        mirror = self.repo_dir / name
        if mirror.exists():
            shutil.rmtree(mirror)
        tree = self._read_tree(name)
        for rel_posix, data in tree.items():
            target = mirror.joinpath(*PurePosixPath(rel_posix).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        self._git("add", "-A", "--", name)
        status = self._git("status", "--porcelain", "--", name).stdout.decode(
            "utf-8", "replace"
        )
        if not status.strip():
            return None
        self._git("commit", "-q", "-m", message, "--", name)
        return self._head_commit()

    def _head_commit(self) -> str | None:
        proc = self._git("rev-parse", "HEAD", check=False)
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", "replace").strip()

    def _commits_for(self, name: str) -> list[str]:
        """碰过这个技能的提交，新到旧。仓库还没提交过时返回空列表。"""
        self._ensure_repo()
        proc = self._git("log", "--format=%H", "--", name, check=False)
        if proc.returncode != 0:
            return []
        return [
            line.strip()
            for line in proc.stdout.decode("utf-8", "replace").splitlines()
            if line.strip()
        ]

    def _tree_at_commit(self, commit: str, name: str) -> dict[str, bytes]:
        """取某个提交里该技能的完整内容（键是 POSIX 相对路径）。"""
        tree = self._tree_at_commit_raw(commit, name)
        if SKILL_FILE_NAME not in tree:
            raise SkillSafetyError(f"提交 {commit[:8]} 里没有技能 {name!r} 的完整内容")
        return tree

    def _tree_at_commit_raw(self, commit: str, name: str) -> dict[str, bytes]:
        """取某个提交里该技能的内容，不校验 SKILL.md 是否齐全（对账用）。

        文件名一律走 ls-tree -z 的 NUL 分隔机器协议（F8）：默认输出
        会给中文等特殊文件名加引号转义，按行拆会漏文件、造假外改。
        """
        proc = self._git(
            "ls-tree", "-r", "-z", "--name-only", commit, "--", name, check=False
        )
        if proc.returncode != 0:
            raise SkillSafetyError(f"找不到提交 {commit!r}")
        tree: dict[str, bytes] = {}
        prefix = f"{name}/"
        for raw_entry in proc.stdout.split(b"\0"):
            if not raw_entry:
                continue
            entry = raw_entry.decode("utf-8", "surrogateescape")
            if not entry.startswith(prefix):
                continue
            rel = entry[len(prefix) :]
            content = self._git("show", f"{commit}:{entry}").stdout
            tree[rel] = _normalize_text_bytes(content)
        return tree

    # ---------- 已认可基线（F2：与备份快照分离） ----------

    def _read_baselines(self) -> dict[str, str]:
        try:
            raw = json.loads(self.baselines_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(key): value
            for key, value in raw.items()
            if isinstance(value, str) and value
        }

    def _set_baseline(self, name: str, commit: str) -> None:
        """推进认可基线：只有 apply / rollback / adopt 完成时才许调用。"""
        baselines = self._read_baselines()
        if baselines.get(name) == commit:
            return
        baselines[name] = commit
        self.history_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.baselines_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(baselines, ensure_ascii=False))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.baselines_path)

    def _baseline_commit(self, name: str) -> str | None:
        """该技能的已认可基线提交。基线记录缺失时（旧仓库）退回最新
        提交作兼容；新流程里每次基线推进都会落盘记录，不靠退回值。"""
        recorded = self._read_baselines().get(name)
        commits = self._commits_for(name)
        if recorded is not None and recorded in commits:
            return recorded
        return commits[0] if commits else None

    # ---------- 审计留痕 ----------

    def _now_iso(self) -> str:
        return self._now_fn().isoformat(timespec="seconds")

    def _today(self) -> str:
        return self._now_fn().date().isoformat()

    def _append_audit(self, record: AuditRecord) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {
                "timestamp": record.timestamp,
                "date": record.date,
                "skill": record.skill,
                "action": record.action,
                "actor": record.actor,
                "reason": record.reason,
                "files": record.files,
                "before_commit": record.before_commit,
                "after_commit": record.after_commit,
                "fingerprint": record.fingerprint,
                "op_id": record.op_id,
            },
            ensure_ascii=False,
        )
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _audit_raw_records(self) -> list[dict]:
        """审计原始行（坏行跳过），供恢复去重等内部核对用。"""
        if not self.audit_path.is_file():
            return []
        records: list[dict] = []
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw, dict):
                records.append(raw)
        return records

    def audit_trail(self, name: str | None = None) -> list[AuditRecord]:
        """读留痕（按落盘顺序）；name 传了只看该技能的。"""
        if not self.audit_path.is_file():
            return []
        records: list[AuditRecord] = []
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if name is not None and raw["skill"] != name:
                continue
            records.append(
                AuditRecord(
                    timestamp=raw["timestamp"],
                    date=raw["date"],
                    skill=raw["skill"],
                    action=raw["action"],
                    actor=raw["actor"],
                    reason=raw["reason"],
                    files=list(raw.get("files") or []),
                    before_commit=raw.get("before_commit"),
                    after_commit=raw.get("after_commit"),
                    fingerprint=raw.get("fingerprint") or "",
                    op_id=raw.get("op_id") or "",
                )
            )
        return records

    # ---------- 操作日志与中断恢复（F4） ----------

    @staticmethod
    def _tree_hash(tree: dict[str, bytes]) -> str:
        digest = hashlib.sha256()
        for rel in sorted(tree):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(hashlib.sha256(tree[rel]).digest())
        return digest.hexdigest()

    def _append_journal(self, record: dict) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _start_operation(
        self,
        *,
        skill: str,
        action: str,
        actor: str,
        reason: str,
        files: list[str],
        before_commit: str | None,
        notification: str | None,
        before_hash: str,
        after_hash: str,
    ) -> str:
        """落操作意图：动手改任何东西之前先记下「要做什么、改前改后
        内容哈希、通知原文」，中断后靠它判定状态并补齐（F4）。"""
        op_id = uuid.uuid4().hex
        self._append_journal(
            {
                "op_id": op_id,
                "skill": skill,
                "action": action,
                "actor": actor,
                "reason": reason,
                "files": list(files),
                "before_commit": before_commit,
                "after_commit": None,
                "notification": notification,
                "before_hash": before_hash,
                "after_hash": after_hash,
                "state": "prepared",
                "timestamp": self._now_iso(),
            }
        )
        return op_id

    def _update_operation(self, op_id: str, state: str, **extra) -> None:
        record = {"op_id": op_id, "state": state, "timestamp": self._now_iso()}
        record.update(extra)
        self._append_journal(record)

    def _read_operations(self) -> list[dict]:
        """读操作日志：同一 op_id 的多行按落盘顺序折叠成最新状态。"""
        if not self.journal_path.is_file():
            return []
        folded: dict[str, dict] = {}
        order: list[str] = []
        for line in self.journal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict) or not raw.get("op_id"):
                continue
            op_id = raw["op_id"]
            if op_id not in folded:
                folded[op_id] = {}
                order.append(op_id)
            folded[op_id].update(raw)
        return [folded[op_id] for op_id in order]

    def _recover_operations(self) -> None:
        """恢复未完成操作（每个公开入口在锁内先跑一遍）：

        - 现行内容 == 改后哈希（改动已落盘）：补齐镜像提交、基线、
          审计与通知（按 op_id 去重），标 done；
        - 现行内容 == 改前哈希（没落盘）：留 operation_failed 痕，标 aborted；
        - 两边都对不上（其后又被人动过）：留 operation_conflict 痕，
          标 conflict，留待人工处理，不擅自覆盖。
        单个操作恢复出错不堵住其余操作与本次调用，下次入口再试。
        """
        for op in self._read_operations():
            if op.get("state") in ("done", "aborted", "conflict"):
                continue
            try:
                self._recover_one(op)
            except Exception:
                continue

    def _recover_one(self, op: dict) -> None:
        op_id = op["op_id"]
        name = op["skill"]
        skill_dir = self.root / name
        current_tree = self._read_tree(name) if skill_dir.is_dir() else {}
        current_hash = self._tree_hash(current_tree)
        audited = any(
            raw.get("op_id") == op_id
            and raw.get("action") == op["action"]
            for raw in self._audit_raw_records()
        )
        if current_hash == op.get("after_hash"):
            after_commit = op.get("after_commit")
            if after_commit is None:
                after_commit = self._mirror_and_commit(
                    name,
                    f"[skill-safety] {self._today()} recovered {op['action']} {name}",
                )
                if after_commit is None:
                    commits = self._commits_for(name)
                    after_commit = commits[0] if commits else None
                self._update_operation(op_id, "committed", after_commit=after_commit)
            if after_commit is not None:
                self._set_baseline(name, after_commit)
            if not audited:
                self._append_audit(
                    AuditRecord(
                        timestamp=self._now_iso(),
                        date=self._today(),
                        skill=name,
                        action=op["action"],
                        actor=op.get("actor", "shell"),
                        reason=(op.get("reason") or "") + "（中断后恢复补记）",
                        files=list(op.get("files") or []),
                        before_commit=op.get("before_commit"),
                        after_commit=after_commit,
                        op_id=op_id,
                    )
                )
            if op.get("notification"):
                self._enqueue_notification(
                    name, op["action"], op["notification"], op_id=op_id
                )
            self._update_operation(op_id, "done", recovered=True)
        elif current_hash == op.get("before_hash"):
            if not any(
                raw.get("op_id") == op_id and raw.get("action") == "operation_failed"
                for raw in self._audit_raw_records()
            ):
                self._append_audit(
                    AuditRecord(
                        timestamp=self._now_iso(),
                        date=self._today(),
                        skill=name,
                        action="operation_failed",
                        actor=op.get("actor", "shell"),
                        reason="操作中断且改动未落盘，已作废（恢复时核实）",
                        files=list(op.get("files") or []),
                        before_commit=op.get("before_commit"),
                        after_commit=op.get("after_commit"),
                        op_id=op_id,
                    )
                )
            self._update_operation(op_id, "aborted", recovered=True)
        else:
            if not any(
                raw.get("op_id") == op_id and raw.get("action") == "operation_conflict"
                for raw in self._audit_raw_records()
            ):
                self._append_audit(
                    AuditRecord(
                        timestamp=self._now_iso(),
                        date=self._today(),
                        skill=name,
                        action="operation_conflict",
                        actor=op.get("actor", "shell"),
                        reason="操作中断后现行内容与改前/改后都对不上，留待人工处理",
                        files=list(op.get("files") or []),
                        before_commit=op.get("before_commit"),
                        after_commit=op.get("after_commit"),
                        op_id=op_id,
                    )
                )
            self._update_operation(op_id, "conflict", recovered=True)

    # ---------- 防绕行：壳外改动对账 ----------

    def _skills_with_history(self) -> list[str]:
        """受管技能全集（F11）：从全部历史提交的顶层目录枚举。

        不以镜像工作目录为准——镜像目录可能被清掉，git 历史才是
        「哪些技能有基线」的唯一索引。
        """
        if not (self.repo_dir / ".git").is_dir():
            return []
        proc = self._git("rev-list", "--all", check=False)
        if proc.returncode != 0:
            return []
        names: set[str] = set()
        for line in proc.stdout.decode("utf-8", "replace").splitlines():
            commit = line.strip()
            if not commit:
                continue
            listing = self._git("ls-tree", "-z", "--name-only", commit, check=False)
            if listing.returncode != 0:
                continue
            for raw_entry in listing.stdout.split(b"\0"):
                if raw_entry:
                    names.add(raw_entry.decode("utf-8", "surrogateescape"))
        return sorted(names)

    def _external_diff(self, name: str) -> list[str]:
        """现行目录与已认可基线逐文件比对，返回有出入的文件（排序后）。

        两边都走 LF 归一化口径，只有换行符不同的不算改动。没有
        基线时无从对账，返回空列表——首次写操作建立基线走壳的
        正常流程，不算「吸收壳外改动」。
        """
        baseline_commit = self._baseline_commit(name)
        if baseline_commit is None:
            return []
        baseline = self._tree_at_commit_raw(baseline_commit, name)
        current = self._read_tree(name)
        return sorted(
            rel
            for rel in set(baseline) | set(current)
            if baseline.get(rel) != current.get(rel)
        )

    def _external_fingerprint(self, name: str, files: list[str]) -> str:
        """一批壳外改动的内容指纹：技能名 + 改动文件 + 各文件现行内容哈希。

        文件清单与内容都一样就是同一批，指纹相同，detect 去重靠它；
        内容再变就是新一批，指纹随之而变。
        """
        current = self._read_tree(name)
        digest = hashlib.sha256()
        digest.update(name.encode("utf-8"))
        for rel in files:
            digest.update(b"\n")
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            data = current.get(rel)
            digest.update(
                b"<deleted>" if data is None else hashlib.sha256(data).digest()
            )
        return digest.hexdigest()

    def _note_external_change(self, name: str, files: list[str]) -> None:
        """把一批壳外改动留痕；同一批已记过、且其后基线没动过，就不重复记。

        判据：该技能最近一条「状态相关」留痕（external_change /
        adopt_external / change / rollback）若正是同一指纹的
        external_change，说明这批改动已经报过了，跳过。
        """
        fingerprint = self._external_fingerprint(name, files)
        for record in reversed(self.audit_trail(name)):
            if record.action == "external_change":
                if record.fingerprint == fingerprint:
                    return
                break
            if record.action in ("adopt_external", "change", "rollback"):
                break
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill=name,
                action="external_change",
                actor="shell",
                reason="检测到壳外改动：有人绕开安全壳直接改了技能文件",
                files=list(files),
                fingerprint=fingerprint,
            )
        )

    def _guard_no_external_changes(self, name: str) -> None:
        """写操作前对账：有未认账的壳外改动就硬闸拒绝（先留痕再拒绝）。"""
        files = self._external_diff(name)
        if not files:
            return
        self._note_external_change(name, files)
        raise SkillSafetyError(
            f"技能 {name!r} 有未确认的壳外改动（{'、'.join(files)}）："
            "有人绕开安全壳直接改了文件，已拒绝执行。"
            "先用 detect_external_changes 查看，确认无误后用 "
            "adopt_external_changes 认账，或把文件改回基线的样子"
        )

    # ---------- 通知待发箱 ----------

    @staticmethod
    def _parse_outbox_line(segment: bytes) -> NotificationEntry | None:
        """解析待发箱一行；结构不完整/类型不对的一律算坏行返回 None。"""
        try:
            raw = json.loads(segment.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        entry_id = raw.get("id")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int):
            return None
        fields = {}
        for key in ("timestamp", "date", "skill", "action", "notification"):
            value = raw.get(key)
            if not isinstance(value, str):
                return None
            fields[key] = value
        return NotificationEntry(
            id=entry_id,
            timestamp=fields["timestamp"],
            date=fields["date"],
            skill=fields["skill"],
            action=fields["action"],
            notification=fields["notification"],
            op_id=raw.get("op_id") if isinstance(raw.get("op_id"), str) else "",
        )

    def _outbox_segments(self) -> list[bytes]:
        if not self.outbox_path.is_file():
            return []
        return [
            segment[:-1] if segment.endswith(b"\r") else segment
            for segment in self.outbox_path.read_bytes().split(b"\n")
            if segment.strip()
        ]

    def _read_outbox(self) -> list[NotificationEntry]:
        entries: list[NotificationEntry] = []
        for segment in self._outbox_segments():
            entry = self._parse_outbox_line(segment)
            if entry is not None:
                entries.append(entry)
        return entries

    def outbox_issues(self) -> list[str]:
        """待发箱里读不出来的坏行原文清单（F5：显式报告，不静默吞）。

        坏行不参与待发计算，但原文留在这里可查；尾行坏数据在下次
        入箱时会被隔离保全（见 _repair_outbox_tail）。
        """
        issues: list[str] = []
        for segment in self._outbox_segments():
            if self._parse_outbox_line(segment) is None:
                issues.append(segment.decode("utf-8", "replace"))
        return issues

    def _repair_outbox_tail(self, skill: str) -> None:
        """入箱前修尾（F5）：文件尾若是没有换行结尾的半行——

        本身是完整有效条目的，只补一个换行把它收好；是坏数据的，
        原文整段保全到 notification_outbox.corrupt.log、从待发箱
        截断隔离并留审计，绝不让下一条通知粘在坏行上被吞掉。
        """
        if not self.outbox_path.is_file():
            return
        data = self.outbox_path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        last_nl = data.rfind(b"\n")
        tail = data[last_nl + 1 :]
        if self._parse_outbox_line(tail) is not None:
            with self.outbox_path.open("a") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            return
        self.history_dir.mkdir(parents=True, exist_ok=True)
        with self.quarantine_path.open("ab") as handle:
            handle.write(
                f"# {self._now_iso()} 隔离自 notification_outbox.jsonl 尾行\n".encode(
                    "utf-8"
                )
            )
            handle.write(tail + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        with self.outbox_path.open("r+b") as handle:
            handle.truncate(last_nl + 1)
            handle.flush()
            os.fsync(handle.fileno())
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill=skill,
                action="outbox_quarantine",
                actor="shell",
                reason="待发箱尾行是崩溃留下的坏数据，已原文保全并隔离，防下一条通知被粘连吞掉",
            )
        )

    def _enqueue_notification(
        self, name: str, action: str, notification: str, *, op_id: str = ""
    ) -> None:
        """把一行通知追加进待发箱（只追加不删行，落盘刷盘防崩溃丢）。

        同一 op_id 已入箱过就直接返回（恢复补发去重，F4）；编号在
        锁内按现有最大编号 +1 分配，不会重复（F6）。
        """
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self._repair_outbox_tail(name)
        entries = self._read_outbox()
        if op_id and any(e.op_id == op_id for e in entries):
            return
        entry = NotificationEntry(
            id=max((e.id for e in entries), default=0) + 1,
            timestamp=self._now_iso(),
            date=self._today(),
            skill=name,
            action=action,
            notification=notification,
            op_id=op_id,
        )
        line = json.dumps(
            {
                "id": entry.id,
                "timestamp": entry.timestamp,
                "date": entry.date,
                "skill": entry.skill,
                "action": entry.action,
                "notification": entry.notification,
                "op_id": entry.op_id,
            },
            ensure_ascii=False,
        )
        with self.outbox_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _ack_corrupt(self, text: str) -> int:
        """ack 水位损坏时的从严处理（F10）：原件按内容哈希保全、
        留一条审计（同一份坏内容只记一次），水位按 0（全部未确认）。"""
        self.history_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        evidence = self.history_dir / f"notification_ack.corrupt-{digest}.json"
        if not evidence.exists():
            evidence.write_text(text, encoding="utf-8")
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill="",
                    action="ack_reset",
                    actor="shell",
                    reason="通知确认水位文件损坏，已保全原件并从严按全部未确认处理",
                )
            )
        return 0

    def _read_acked_through(self) -> int:
        """读确认水位，严格校验（F10）：必须是真整数（布尔不算）、
        不为负、不超过待发箱现有最大编号；任一不合按损坏处理。"""
        try:
            text = self.ack_path.read_text(encoding="utf-8")
        except OSError:
            return 0
        try:
            raw = json.loads(text)
        except ValueError:
            return self._ack_corrupt(text)
        if not isinstance(raw, dict):
            return self._ack_corrupt(text)
        if "acked_through" not in raw:
            return 0
        value = raw["acked_through"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return self._ack_corrupt(text)
        max_id = max((e.id for e in self._read_outbox()), default=0)
        if value > max_id:
            return self._ack_corrupt(text)
        return value

    def _write_acked_through(self, value: int) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.ack_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"acked_through": value}))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, self.ack_path)  # 临时文件 + 替换，写一半崩了也不坏原状态

    def pending_notifications(self) -> list[NotificationEntry]:
        """还没确认送达的通知，按产生顺序。重启后照样读得到。"""
        with self._locked():
            self._recover_operations()
            acked = self._read_acked_through()
            return [e for e in self._read_outbox() if e.id > acked]

    def ack_notifications(self, through_id: int | None = None) -> int:
        """确认送达：id ≤ through_id 的通知不再待发，返回新确认的条数。

        through_id 不传＝确认当前全部。确认状态落盘、重启不丢；
        重复确认同一批幂等（返回 0）。through_id 超过现有最大 id
        时只确认到现有最大，不预确认未来的通知。水位更新在锁内
        做，只许前进不许倒退（F6/F10）。
        """
        with self._locked():
            self._recover_operations()
            entries = self._read_outbox()
            if not entries:
                return 0
            max_id = max(e.id for e in entries)
            target = max_id if through_id is None else min(through_id, max_id)
            current = self._read_acked_through()
            if target <= current:
                return 0
            newly = sum(1 for e in entries if current < e.id <= target)
            self._write_acked_through(target)
            return newly

    # ---------- 对外操作 ----------

    def snapshots(self, name: str) -> list[str]:
        """该技能在历史仓库里的全部提交号，新到旧。"""
        _validate_skill_name(name)
        return self._commits_for(name)

    def snapshot(self, name: str, *, actor: str = "shell", reason: str = "") -> ChangeResult:
        """给技能当前状态拍快照：镜像进历史仓库，有变化才提交。

        快照是只读备份动作，不受保护名单限制（保护拦的是「改」，
        不是「备」）；但技能不存在时报错。基线契约（F2）：快照
        永远不推进认可基线——技能没有基线时，这次快照建立初始
        基线（入册）；已有基线而现行内容已漂移时，快照直接拒绝，
        防止借备份之名把壳外改动静默认账。
        """
        with self._locked():
            self._recover_operations()
            _validate_skill_name(name)
            if not (self._skill_dir(name) / SKILL_FILE_NAME).is_file():
                raise SkillSafetyError(f"没有这个技能（缺 SKILL.md）：{name!r}")
            baseline = self._baseline_commit(name)
            if baseline is not None:
                drift = self._external_diff(name)
                if drift:
                    raise SkillSafetyError(
                        f"技能 {name!r} 有未认账的壳外改动（{'、'.join(drift)}），"
                        "快照不能把壳外状态变成新基线；先用 "
                        "adopt_external_changes 认账，或把文件改回基线的样子"
                    )
                commit = self._mirror_and_commit(
                    name,
                    f"[skill-safety] {self._today()} snapshot {name}: {reason or '快照备份'}",
                )
                return ChangeResult(
                    skill=name,
                    changed=commit is not None,
                    action="snapshot",
                    before_commit=baseline,
                    after_commit=commit,
                )
            commit = self._mirror_and_commit(
                name,
                f"[skill-safety] {self._today()} snapshot {name}: {reason or '快照备份'}",
            )
            if commit is not None:
                self._set_baseline(name, commit)
                return ChangeResult(
                    skill=name, changed=True, action="snapshot", after_commit=commit
                )
            existing = self._commits_for(name)
            if existing:
                self._set_baseline(name, existing[0])
            return ChangeResult(skill=name, changed=False, action="snapshot")

    def detect_external_changes(
        self, skill_name: str | None = None
    ) -> dict[str, list[str]]:
        """对账：找出被绕开壳直接改过的技能及文件。

        skill_name 不传就查全部有历史基线的技能（全集从 git 历史
        枚举，F11）。返回 {技能: [文件]} 只含真有出入的技能。发现
        改动即留痕（action="external_change"，同一批改动不重复
        留痕）。只读对账：不改任何文件、不动基线。
        """
        with self._locked():
            self._recover_operations()
            if skill_name is not None:
                _validate_skill_name(skill_name)
                names = [skill_name]
            else:
                names = self._skills_with_history()
            found: dict[str, list[str]] = {}
            for name in names:
                files = self._external_diff(name)
                if files:
                    found[name] = files
                    self._note_external_change(name, files)
            return found

    def adopt_external_changes(
        self, name: str, *, actor: str, reason: str = ""
    ) -> ChangeResult:
        """认账：把当前磁盘状态作为新基线落账，吸收壳外改动。

        这是壳外改动成为新基线的唯一路径——必须显式调用。落账后
        对账归零、写闸口放行；留痕一条（action="adopt_external"）。
        没有壳外改动时返回 changed=False，不提交、不留痕。
        补修轮加的闸（F3）：受保护技能认账同样硬拦并留 blocked 痕
        （保护以基线判定，现行文件删掉标记也没用）；认账前现行
        SKILL.md 必须存在且格式合法——残缺状态、整技能删除都不许
        靠认账吸收。actor 只是留痕字符串，不构成身份认证。
        """
        with self._locked():
            self._recover_operations()
            _validate_skill_name(name)
            files = self._external_diff(name)
            if not files:
                return ChangeResult(skill=name, changed=False, action="adopt_external")
            self._guard_write(name, actor, reason or "认账壳外改动")
            skill_file = self._skill_dir(name) / SKILL_FILE_NAME
            if not skill_file.is_file():
                raise SkillSafetyError(
                    f"技能 {name!r} 的 SKILL.md 不存在，拒绝认账："
                    "残缺状态（含整技能删除）不能靠认账吸收"
                )
            try:
                load_skill_md(skill_file)
            except (SkillFormatError, OSError) as exc:
                raise SkillSafetyError(
                    f"技能 {name!r} 的现行 SKILL.md 格式不合法，拒绝认账：{exc}"
                ) from exc
            commits = self._commits_for(name)
            before_commit = self._baseline_commit(name) or (
                commits[0] if commits else None
            )
            baseline_tree = (
                self._tree_at_commit_raw(before_commit, name) if before_commit else {}
            )
            current_tree = self._read_tree(name)
            op_id = self._start_operation(
                skill=name,
                action="adopt_external",
                actor=actor,
                reason=reason or "认账壳外改动",
                files=files,
                before_commit=before_commit,
                notification=None,
                before_hash=self._tree_hash(baseline_tree),
                after_hash=self._tree_hash(current_tree),
            )
            after_commit = self._mirror_and_commit(
                name,
                f"[skill-safety] {self._today()} adopt-external {name} by {actor}: "
                f"{reason or '认账壳外改动'}",
            )
            if after_commit is None:
                after_commit = self._head_commit()
            if after_commit is not None:
                self._set_baseline(name, after_commit)
            self._update_operation(op_id, "committed", after_commit=after_commit)
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill=name,
                    action="adopt_external",
                    actor=actor,
                    reason=reason or "认账壳外改动",
                    files=files,
                    before_commit=before_commit,
                    after_commit=after_commit,
                    op_id=op_id,
                )
            )
            self._update_operation(op_id, "done")
            return ChangeResult(
                skill=name,
                changed=True,
                action="adopt_external",
                before_commit=before_commit,
                after_commit=after_commit,
                files=files,
            )

    @staticmethod
    def _validate_change_path(rel: str) -> str:
        """校验改动路径（F1）：必须是技能目录内的 POSIX 相对路径——
        拒绝反斜杠、盘符、绝对路径、点段、双斜杠与 Windows 危险段名，
        保证同一条路径在 Windows 与 POSIX 上指向同一个文件、绝不越界。"""
        if not isinstance(rel, str) or not rel:
            raise SkillSafetyError(f"改动路径不合法（须是技能目录内相对路径）：{rel!r}")
        if "\\" in rel or rel.endswith("/") or "//" in rel or _DRIVE_PREFIX.match(rel):
            raise SkillSafetyError(f"改动路径不合法（须是技能目录内相对路径）：{rel!r}")
        pure = PurePosixPath(rel)
        if pure.is_absolute() or not pure.parts:
            raise SkillSafetyError(f"改动路径不合法（须是技能目录内相对路径）：{rel!r}")
        for part in pure.parts:
            _validate_segment(part, "改动路径")
        return pure.as_posix()

    def apply_change(
        self,
        name: str,
        changes: dict[str, str | None],
        *,
        actor: str,
        reason: str = "",
    ) -> ChangeResult:
        """受控自改：先快照、再落盘、校验通过才提交并留痕、产通知。

        changes：POSIX 相对路径 → 新内容（str）；值为 None 表示删该文件。
        流程（全程持锁，顺序即安全顺序）：
          0. 先恢复上次中断的操作（F4），再往下走；
          1. 保护名单硬拦（拦下留痕）；防绕行对账——现行目录与
             认可基线不一致（壳外改动未认账）同样硬闸拒绝；
          2. 在内存里算改后内容，与现状比对（两边都先归一化成
             LF 规范形，CRLF / LF 同一段文字算同一内容）——没差异
             直接返回 changed=False，不提交、不留痕、不通知；
          3. 改后的 SKILL.md 先在内存里过格式校验（且 name 不许变），
             整个目标文件树过路径预检（F7），不过就不落盘；
          4. 把改前状态提交成快照（回滚点），落操作意图（F4），
             再经暂存目录整树交换落盘、镜像提交新状态、推进基线；
          5. 留痕一条，通知入待发箱，返回一行通知。
        """
        with self._locked():
            self._recover_operations()
            return self._apply_change_impl(name, changes, actor=actor, reason=reason)

    def _apply_change_impl(
        self,
        name: str,
        changes: dict[str, str | None],
        *,
        actor: str,
        reason: str = "",
    ) -> ChangeResult:
        _validate_skill_name(name)
        self._guard_write(name, actor, reason)
        skill_file = self._skill_dir(name) / SKILL_FILE_NAME
        if not skill_file.is_file():
            raise SkillSafetyError(f"没有这个技能（缺 SKILL.md）：{name!r}")
        # 防绕行硬闸：现行目录与认可基线对不上（有人绕开壳改了
        # 文件）就拒绝执行，绝不把壳外状态默默当成改前基线。
        self._guard_no_external_changes(name)
        if not changes:
            return ChangeResult(skill=name, changed=False, action="change")

        before_tree = self._read_tree(name)
        after_tree = dict(before_tree)
        touched: list[str] = []
        for rel, content in changes.items():
            rel_posix = self._validate_change_path(rel)
            if content is None:
                if rel_posix == SKILL_FILE_NAME:
                    raise SkillSafetyError("不许删 SKILL.md：没有 SKILL.md 就不是技能了")
                if rel_posix in after_tree:
                    del after_tree[rel_posix]
                    touched.append(rel_posix)
            else:
                data = _normalize_text_bytes(content.encode("utf-8"))
                if after_tree.get(rel_posix) != data:
                    after_tree[rel_posix] = data
                    touched.append(rel_posix)
        if after_tree == before_tree:
            return ChangeResult(skill=name, changed=False, action="change")

        # 改后 SKILL.md 先在内存校验：格式合规范、name 与目录名一致（不许改名）。
        try:
            metadata, _ = parse_skill_md(
                after_tree[SKILL_FILE_NAME].decode("utf-8-sig"), dir_name=name
            )
        except (SkillFormatError, UnicodeDecodeError) as exc:
            raise SkillSafetyError(f"改后的 SKILL.md 校验不过，未落盘：{exc}") from exc
        if metadata.name != name:
            raise SkillSafetyError(
                f"自改不许改技能名：目录是 {name!r}，改后 frontmatter 是 {metadata.name!r}"
            )
        # 整树预检（F7）：路径冲突/非法名在落盘前拒绝，不留部分修改。
        self._validate_tree_paths(after_tree)

        before_commit = self._mirror_and_commit(
            name, f"[skill-safety] {self._today()} snapshot {name}: 自改前快照"
        )
        if before_commit is None:
            # 镜像与历史一致：最新提交就是改前状态的回滚点。
            existing = self._commits_for(name)
            before_commit = existing[0] if existing else None
        if name not in self._read_baselines() and before_commit is not None:
            # 首次经壳写入：改前状态即初始认可基线。
            self._set_baseline(name, before_commit)
        files = sorted(touched)
        notification = (
            f"技能「{name}」已自改（{self._today()}）：动了 {len(files)} 个文件"
            f"（{'、'.join(files)}），可回滚到 {(before_commit or '')[:8] or '无快照'}"
        )
        op_id = self._start_operation(
            skill=name,
            action="change",
            actor=actor,
            reason=reason,
            files=files,
            before_commit=before_commit,
            notification=notification,
            before_hash=self._tree_hash(before_tree),
            after_hash=self._tree_hash(after_tree),
        )
        self._write_tree(name, after_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} change {name} by {actor}: {reason or '自改'}",
        )
        if after_commit is not None:
            self._set_baseline(name, after_commit)
        self._update_operation(op_id, "committed", after_commit=after_commit)
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill=name,
                action="change",
                actor=actor,
                reason=reason,
                files=files,
                before_commit=before_commit,
                after_commit=after_commit,
                op_id=op_id,
            )
        )
        self._update_operation(op_id, "audited")
        self._enqueue_notification(name, "change", notification, op_id=op_id)
        self._update_operation(op_id, "done")
        return ChangeResult(
            skill=name,
            changed=True,
            action="change",
            before_commit=before_commit,
            after_commit=after_commit,
            files=files,
            notification=notification,
        )

    def rollback(
        self,
        name: str,
        *,
        actor: str,
        to_commit: str | None = None,
        reason: str = "",
    ) -> ChangeResult:
        """回滚：把技能恢复到某个历史提交的内容，作为新提交落账并留痕。

        to_commit 不传时回到「上一个版本」（碰过该技能的第二个提交）；
        只有一个版本时无处可回，报错。回滚本身也是写操作，受保护
        技能同样硬拦。目标内容与现状相同时返回 changed=False、不通知。
        目标版本的 SKILL.md 落盘前同样过格式校验；全程持锁并走
        操作日志（F4），中断后可恢复补齐通知。
        """
        with self._locked():
            self._recover_operations()
            return self._rollback_impl(
                name, actor=actor, to_commit=to_commit, reason=reason
            )

    def _rollback_impl(
        self,
        name: str,
        *,
        actor: str,
        to_commit: str | None = None,
        reason: str = "",
    ) -> ChangeResult:
        _validate_skill_name(name)
        self._guard_write(name, actor, reason)
        # 防绕行硬闸：同 apply_change，回滚前也先对账。
        self._guard_no_external_changes(name)
        commits = self._commits_for(name)
        if to_commit is None:
            if len(commits) < 2:
                raise SkillSafetyError(
                    f"技能 {name!r} 只有一个历史版本，没有可回滚的上一个版本"
                )
            target = commits[1]
        else:
            if to_commit not in commits:
                raise SkillSafetyError(
                    f"提交 {to_commit!r} 不在技能 {name!r} 的历史里，不能拿它回滚"
                )
            target = to_commit
        target_tree = self._tree_at_commit(target, name)
        # 目标内容落盘前过一遍格式校验，不把坏版本写回现行目录。
        try:
            parse_skill_md(
                target_tree[SKILL_FILE_NAME].decode("utf-8-sig"), dir_name=name
            )
        except (SkillFormatError, UnicodeDecodeError) as exc:
            raise SkillSafetyError(f"目标版本的 SKILL.md 校验不过，未回滚：{exc}") from exc
        self._validate_tree_paths(target_tree)
        current_tree = self._read_tree(name)
        if target_tree == current_tree:
            return ChangeResult(skill=name, changed=False, action="rollback")
        before_commit = commits[0] if commits else None
        changed_files = sorted(
            rel
            for rel in set(target_tree) | set(current_tree)
            if target_tree.get(rel) != current_tree.get(rel)
        )
        notification = (
            f"技能「{name}」已回滚（{self._today()}）：恢复到 {target[:8]} 的版本，"
            f"动了 {len(changed_files)} 个文件"
        )
        op_id = self._start_operation(
            skill=name,
            action="rollback",
            actor=actor,
            reason=reason or f"回滚到 {target[:8]}",
            files=changed_files,
            before_commit=before_commit,
            notification=notification,
            before_hash=self._tree_hash(current_tree),
            after_hash=self._tree_hash(target_tree),
        )
        self._write_tree(name, target_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} rollback {name} to {target[:8]} by {actor}: "
            f"{reason or '回滚'}",
        )
        if after_commit is not None:
            self._set_baseline(name, after_commit)
        self._update_operation(op_id, "committed", after_commit=after_commit)
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill=name,
                action="rollback",
                actor=actor,
                reason=reason or f"回滚到 {target[:8]}",
                files=changed_files,
                before_commit=before_commit,
                after_commit=after_commit,
                op_id=op_id,
            )
        )
        self._update_operation(op_id, "audited")
        self._enqueue_notification(name, "rollback", notification, op_id=op_id)
        self._update_operation(op_id, "done")
        return ChangeResult(
            skill=name,
            changed=True,
            action="rollback",
            before_commit=before_commit,
            after_commit=after_commit,
            files=changed_files,
            notification=notification,
        )
