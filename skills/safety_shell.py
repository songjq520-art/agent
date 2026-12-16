# skills/safety_shell.py（技能自改安全壳：快照 / 回滚 / 留痕 / 通知 / 保护名单）
# 作用：给「十二自改技能」加一层壳（方案追加决定十七，2026-11-26 用户 拍板）。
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
# 补修轮（2026-12-01，针对外部评审 letter33 复查 F1–F11）新增的硬保证：
#   - 路径与技能名统一校验（F1）：拒绝反斜杠、盘符、绝对路径、
#     「..」、Windows 保留名与尾点/尾空格等跨平台危险形状；技能
#     目录若是符号链接且指向根目录之外，拒绝操作；技能内部出现
#     符号链接同样拒绝（不跟随）。
#   - 全程跨进程文件锁（F6）：持锁的公开入口——snapshot /
#     detect_external_changes / adopt_external_changes /
#     apply_change / rollback / pending_notifications /
#     ack_notifications——先拿 .skill-safety/shell.lock（flock /
#     msvcrt），「基线核验→写现行→提交镜像→写审计→通知入箱」
#     全程串行，通知编号在锁内分配，不会重复；ack 水位也在锁
#     内原子单调更新。只读查询入口（snapshots / audit_trail /
#     is_protected / outbox_issues / recovery_issues）不拿锁、
#     不触发恢复，读到的是最近一次落盘状态（R2 报告 5.8 口径）。
#   - 操作日志与中断恢复（F4）：apply / rollback / adopt 动手前先
#     在 operations.jsonl 落一条操作意图（op_id、改前/改后内容
#     哈希、通知原文）；任一步失败，操作保持未完成状态，下一个
#     持锁写入口会先恢复：改动已落盘的补齐镜像提交、审计与通知，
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
# 补修第二轮（2026-12-01，针对外部评审第二轮复验 R2-F1–R2-F5）：
#   - 同一认可内容贯穿核验→构建→提交（R2-F1）：guard 返回它核验
#     当刻的现行内容，构建只用这份基准；落盘前复核现行与基准
#     一致、落盘后复核与目标一致、镜像提交后核对提交内容与基准 /
#     目标一致，任一处对不上就明确拒绝＋留痕，不静默认账。竞态
#     保证的准确口径（补修第三轮 R3-F1 收窄，见下）：保证只有两
#     条——持锁调用者之间完全串行、锁内无竞态；壳外写只要在任一
#     检查点（核验、落盘前复核、落盘后复核、提交后核对）时已经
#     落在现行目录里，必在该检查点被检出并拒绝。不在保证内的：
#     任意壳外写若正好落在最后一次复核之后、目录交换完成之前
#     的窗口内，可能被整树交换覆盖而不在检出保证内——被覆盖的
#     外写是被丢弃、不是被认账（基线只会推进到受控目标内容）；
#     交换完成后仍存活于现行目录的外写，由 detect_external_
#     changes 在下次对账时检出。本壳不宣称能阻止外写本身。
#   - 操作日志同标准修尾＋结构核对（R2-F3）：operations.jsonl
#     追加前与待发箱一样修尾（坏尾保全到 operations.corrupt.log、
#     隔离、留审计）；恢复时先核对意图结构（skill / action / 改前
#     改后哈希 / 文件清单 / 通知原文缺一不可），残缺的显式标
#     suspect；恢复出错留 recovery_failed 审计、不再静默吞，
#     suspect 与未恢复项可经 recovery_issues() 查到。
#   - 目录交换可跨进程恢复（R2-F4）：交换阶段与暂存 / 备份路径
#     随操作日志落盘；进程猝死在两次改名之间，新实例先按记录与
#     磁盘实况把交换完成或回滚，技能目录不会凭空消失。
#   - 基线记录从严（R2-F5）：baselines.json 存在但形状坏、指针
#     指向不存在的提交、或与操作日志里最后一次基线推进记录对
#     不上，一律按存疑处置——保全原件、留 baseline_suspect
#     审计、拒绝操作；只有文件整体不存在才按首次 / 迁移兼容。
#     基线每次推进同步在 operations.jsonl 留锚点记录供核对。
#     同样说清：这防的是损坏与误指，不抵御能任意篡改本机全部
#     状态文件的攻击者——那种可信锚不在本壳职责内。
# 补修第三轮（2026-12-01，针对外部评审第三轮复验 R3-F1–R3-F4）：
#   - 竞态保证口径收窄（R3-F1）：见上 R2-F1 条的准确表述——检查
#     点已落盘的外写必检出、锁内完全串行；最后复核后至交换完成
#     的窗口不在检出保证内，不再用「竞态必被检出」这类无限定
#     措辞。
#   - 交换恢复失败不终态化（R3-F2）：目录交换恢复出错、或磁盘
#     实况不凑手没能恢复完，该操作保持未终结，后续任一持锁入口
#     在故障解除后继续完成恢复，不许落进内容冲突判定被标
#     conflict 埋掉；未完成交换经 recovery_issues() 以
#     kind="swap_pending" 持续可见，恢复成功后自动消项。只有
#     交换记录已终结、磁盘实况确属第三种内容（既非改前也非改
#     后）才走 conflict 留人工。
#   - 恢复写基线前先核锚点（R3-F3）：_set_baseline 落笔前先核对
#     baselines.json 现存指针与 operations.jsonl 最后锚点的一致
#     性；不一致（锚点已落/指针未落的崩溃中间态、指针被回写、
#     文件缺条目而日志有记录）一律走存疑处置（保全原件、留
#     baseline_suspect 审计、抛错），恢复路径也不许静默补平——
#     兑现第二轮点名的中间态从严契约。
#   - 恢复补齐同样过提交后核对（R3-F4）：_recover_one 补镜像提
#     交后，提交内容哈希必须等于操作意图的改后哈希；对不上
#     （恢复期间壳外改动混入提交）不推进基线、不发通知，标
#     conflict 留痕待人工，与正常路径同一标准。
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
from typing import Callable, Iterable, NoReturn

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
    action: str  # "change" | "rollback" | "blocked" | "external_change" | "adopt_external" | "operation_failed" | "operation_conflict" | "outbox_quarantine" | "journal_quarantine" | "operation_suspect" | "recovery_failed" | "baseline_suspect" | "ack_reset"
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
        self.journal_quarantine_path = self.history_dir / "operations.corrupt.log"
        self._now_fn = now_fn or (lambda: datetime.now(SHANGHAI_TZ))

    # ---------- 跨进程文件锁（F6） ----------

    @contextlib.contextmanager
    def _locked(self):
        """全壳串行锁：覆盖一次公开操作的完整事务（核验→写→提交→留痕→入箱）。

        同一时刻只许一个进程/线程在壳里动手，持锁调用者之间杜绝
        编号重复、闸后竞态与镜像交错（不持锁的壳外写不在锁的管
        辖内，其保证口径见模块头 R3-F1）。锁文件常驻
        .skill-safety/shell.lock。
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

    @staticmethod
    def _read_dir_tree(base: Path) -> dict[str, bytes]:
        """读任意目录的内容映射（与 _read_tree 同口径：跳过缓存、
        文本归一化），供暂存目录回读校验与交换恢复比对哈希用。"""
        tree: dict[str, bytes] = {}
        if not base.is_dir():
            return tree
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = PurePosixPath(item.relative_to(base).as_posix())
            if _is_ignored(rel):
                continue
            tree[rel.as_posix()] = _normalize_text_bytes(item.read_bytes())
        return tree

    def _record_swap(
        self,
        op_id: str,
        state: str,
        *,
        phase: str,
        skill_dir: Path,
        staging_dir: Path,
        backup_dir: Path,
    ) -> None:
        """把目录交换的阶段与三方路径落进操作日志（R2-F4）：进程
        猝死后，新实例靠这条记录知道暂存/备份目录在哪、交换走到
        哪一步，才能把交换完成或回滚。"""
        self._update_operation(
            op_id,
            state,
            swap={
                "phase": phase,
                "skill_dir": str(skill_dir),
                "staging_dir": str(staging_dir),
                "backup_dir": str(backup_dir),
            },
        )

    def _write_tree(self, name: str, tree: dict[str, bytes], *, op_id: str = "") -> None:
        """把内存映射整体落盘（F7）：暂存目录完整构建＋回读校验后整目录交换。

        先预检整树，再在 .skill-safety/staging/ 里把目标内容全建好、
        逐字节回读核对，最后用两次改名把新目录换到位、旧目录删掉；
        中途失败自动把旧目录换回，现行目录不会停在部分修改状态。
        缓存文件（__pycache__ 等）不属于技能内容，从旧目录原样带过去。
        交换协议（R2-F4）：传了 op_id 时，每个交换阶段连同暂存/
        备份路径先落进操作日志再往下走；进程在两次改名之间猝死，
        下一个实例靠日志记录把交换完成或回滚（见 _recover_pending_swap），
        技能目录不会凭空消失、暂存目录不会无人认领。
        """
        self._validate_tree_paths(tree)
        skill_dir = self._checked_skill_dir(name)
        staging_base = self.root / HISTORY_DIR_NAME / "staging"
        staging_base.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=staging_base))
        backup = staging_base / f"{name}-old-{uuid.uuid4().hex[:12]}"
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
            if op_id:
                self._record_swap(
                    op_id,
                    "prepared",
                    phase="staged",
                    skill_dir=skill_dir,
                    staging_dir=staging,
                    backup_dir=backup,
                )
            moved_old = False
            if skill_dir.exists() or skill_dir.is_symlink():
                os.replace(skill_dir, backup)
                moved_old = True
                if op_id:
                    self._record_swap(
                        op_id,
                        "prepared",
                        phase="old_moved",
                        skill_dir=skill_dir,
                        staging_dir=staging,
                        backup_dir=backup,
                    )
            try:
                os.replace(staging, skill_dir)
            except OSError:
                if moved_old and backup.exists():
                    os.replace(backup, skill_dir)
                    moved_old = False
                raise
            if op_id:
                self._record_swap(
                    op_id,
                    "prepared",
                    phase="installed",
                    skill_dir=skill_dir,
                    staging_dir=staging,
                    backup_dir=backup,
                )
            if moved_old and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
                moved_old = False
            if op_id:
                self._record_swap(
                    op_id,
                    "prepared",
                    phase="done",
                    skill_dir=skill_dir,
                    staging_dir=staging,
                    backup_dir=backup,
                )
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not skill_dir.exists():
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

    def _read_baselines(self) -> tuple[dict[str, str], bool]:
        """读 baselines.json 并严格校验形状（R2-F5），返回（内容，文件是否存在）。

        文件整体不存在＝从未有基线文件（首次/迁移），返回空 dict；
        文件存在但 JSON 坏、不是对象、值不是非空字符串，一律按
        损坏存疑处置（_baseline_corrupt：保全原件、留审计、抛错），
        绝不静默当空、更不静默退回最新提交当认可基线。
        """
        if not self.baselines_path.is_file():
            return {}, False
        text = self.baselines_path.read_bytes().decode("utf-8", "replace")
        try:
            raw = json.loads(text)
        except ValueError:
            self._baseline_corrupt("baselines.json 不是合法 JSON")
        if not isinstance(raw, dict) or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not value
            for key, value in raw.items()
        ):
            self._baseline_corrupt(
                "baselines.json 形状不对（应是 技能名→提交号 的对象）"
            )
        return dict(raw), True

    def _baseline_corrupt(self, detail: str) -> NoReturn:
        """基线记录存疑时的从严处置（R2-F5）：原件按内容哈希保全、
        留一条 baseline_suspect 审计（同一份坏内容只记一次），然后
        抛错拒绝——损坏与误指不许静默兼容成「最新提交即基线」。"""
        self.history_dir.mkdir(parents=True, exist_ok=True)
        data = self.baselines_path.read_bytes() if self.baselines_path.is_file() else b""
        digest = hashlib.sha256(data).hexdigest()[:12]
        evidence = self.history_dir / f"baselines.corrupt-{digest}.json"
        if not evidence.exists():
            evidence.write_bytes(data)
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill="",
                    action="baseline_suspect",
                    actor="shell",
                    reason=(
                        f"认可基线记录存疑：{detail}；原件已保全到 "
                        f"{evidence.name}，请人工核对 baselines.json 与 "
                        "operations.jsonl 的基线推进记录后处理"
                    ),
                )
            )
        raise SkillSafetyError(
            f"认可基线记录存疑（{detail}），已保全原件并拒绝操作；"
            "请人工核对 baselines.json 与 operations.jsonl 后处理"
        )

    def _last_baseline_record(self, name: str) -> str | None:
        """操作日志里该技能最后一次基线推进记录的提交号（R2-F5 的核对锚）。

        坏行跳过（修尾在追加侧负责）；从未推进过返回 None。
        """
        if not self.journal_path.is_file():
            return None
        anchor = f"baseline:{name}"
        found: str | None = None
        for line in self.journal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(raw, dict)
                and raw.get("op_id") == anchor
                and isinstance(raw.get("baseline_commit"), str)
            ):
                found = raw["baseline_commit"]
        return found

    def _set_baseline(self, name: str, commit: str) -> None:
        """推进认可基线：只有 apply / rollback / adopt / 首次 snapshot
        完成时才许调用。先在操作日志落锚点记录、再落 baselines.json
        （R2-F5）：崩溃在中间只会让文件滞后于日志，下次核对按存疑
        处理，不会静默认账；两边都已是该值时直接返回（幂等）。

        落笔前先核一致性（R3-F3）：现存指针与日志最后锚点对不上
        （锚点已落/指针未落的崩溃中间态、指针被回写、文件缺条目
        而日志有推进记录），一律先走存疑处置再说，恢复路径也不
        许在这里把不一致静默补平——与 _baseline_commit 读侧同一
        口径（日志暂无锚点的旧仓库除外，那是迁移兼容）。"""
        baselines, file_exists = self._read_baselines()
        recorded = baselines.get(name)
        anchor = self._last_baseline_record(name)
        if recorded is not None and anchor is not None and recorded != anchor:
            self._baseline_corrupt(
                f"技能 {name!r} 的基线指针与操作日志最后一次基线推进记录对不上"
            )
        if recorded is None and file_exists and anchor is not None:
            self._baseline_corrupt(
                f"技能 {name!r} 在 baselines.json 里没有条目，但操作日志里有基线推进记录"
            )
        if recorded == commit and anchor == commit:
            return
        self._append_journal(
            {
                "op_id": f"baseline:{name}",
                "skill": name,
                "baseline_commit": commit,
                "state": "baseline",
                "timestamp": self._now_iso(),
            }
        )
        if recorded == commit:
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
        """该技能的已认可基线提交（R2-F5 从严口径）：

        - baselines.json 有指针：必须与操作日志最后一次基线推进
          记录一致（日志暂无记录的旧仓库除外，那是迁移兼容），且
          必须指向真实存在的提交；任一对不上按存疑拒绝；
        - 文件存在但缺该技能的条目、日志里却有推进记录：同样对
          不上，存疑拒绝；
        - 文件整体不存在（首次/迁移）：退回该技能最新提交兼容。
        """
        baselines, file_exists = self._read_baselines()
        recorded = baselines.get(name)
        journal_last = self._last_baseline_record(name)
        commits = self._commits_for(name)
        if recorded is not None:
            if journal_last is not None and journal_last != recorded:
                self._baseline_corrupt(
                    f"技能 {name!r} 的基线指针与操作日志最后一次基线推进记录对不上"
                )
            if recorded not in commits:
                self._baseline_corrupt(
                    f"技能 {name!r} 的基线指针指向不存在的提交"
                )
            return recorded
        if file_exists and journal_last is not None:
            self._baseline_corrupt(
                f"技能 {name!r} 在 baselines.json 里没有条目，但操作日志里有基线推进记录"
            )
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

    @staticmethod
    def _is_complete_journal_line(segment: bytes) -> bool:
        """一段字节是不是一整行完整的操作日志记录（JSON 对象）。"""
        try:
            raw = json.loads(segment.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        return isinstance(raw, dict)

    def _repair_journal_tail(self) -> None:
        """追加前修尾（R2-F3，与待发箱 F5 同标准）：文件尾若是没有
        换行结尾的残行——本身是完整记录的，只补一个换行把它收好；
        是崩溃半行/坏数据的，原文整段保全到 operations.corrupt.log、
        从日志里截断隔离并留审计，绝不让新记录粘在坏尾上被折叠
        解析整行吞掉（第一轮 outbox 的同族教训，日志这边同样适用）。"""
        if not self.journal_path.is_file():
            return
        data = self.journal_path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        last_nl = data.rfind(b"\n")
        tail = data[last_nl + 1 :]
        if self._is_complete_journal_line(tail):
            with self.journal_path.open("ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            return
        self.history_dir.mkdir(parents=True, exist_ok=True)
        with self.journal_quarantine_path.open("ab") as handle:
            handle.write(
                f"# {self._now_iso()} 隔离自 operations.jsonl 尾行\n".encode("utf-8")
            )
            handle.write(tail + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        with self.journal_path.open("r+b") as handle:
            handle.truncate(last_nl + 1)
            handle.flush()
            os.fsync(handle.fileno())
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill="",
                action="journal_quarantine",
                actor="shell",
                reason="操作日志尾行是崩溃留下的坏数据，已原文保全并隔离，防下一条记录被粘连吞掉",
            )
        )

    def _append_journal(self, record: dict) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self._repair_journal_tail()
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
        """读操作日志：同一 op_id 的多行按落盘顺序折叠成最新状态。

        基线锚点记录（op_id 形如 baseline:<技能>）不是操作意图，
        不进这个清单（它有自己的读取口 _last_baseline_record）。
        坏行跳过——尾行坏数据由追加侧修尾隔离（R2-F3），中间坏行
        折叠后若拼不出完整意图，会在恢复时被结构核对标 suspect。
        """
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
        return [
            folded[op_id] for op_id in order if not op_id.startswith("baseline:")
        ]

    @staticmethod
    def _operation_structure_issue(op: dict) -> str | None:
        """操作意图结构核对（R2-F3）：恢复要用的关键字段缺一不可——
        skill、action、改前/改后哈希、文件清单、通知原文（认账时
        为 None 也算在场）、actor。缺了就是日志损坏/粘连的残骸，
        显式存疑，不许当干净记录跳过、更不许拿残缺字段硬恢复。"""
        skill = op.get("skill")
        if not isinstance(skill, str) or not skill:
            return "操作意图缺 skill 字段"
        try:
            _validate_skill_name(skill)
        except SkillSafetyError:
            return f"操作意图的 skill 不合法：{skill!r}"
        if op.get("action") not in ("change", "rollback", "adopt_external"):
            return "操作意图缺 action 或动作不认识"
        for key in ("before_hash", "after_hash"):
            value = op.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value)
            ):
                return f"操作意图缺 {key} 或哈希形状不对"
        if not isinstance(op.get("files"), list):
            return "操作意图缺 files 清单"
        if "notification" not in op or not (
            op["notification"] is None or isinstance(op["notification"], str)
        ):
            return "操作意图缺 notification 原文"
        if not isinstance(op.get("actor"), str):
            return "操作意图缺 actor"
        return None

    def _mark_operation_suspect(self, op: dict, issue: str) -> None:
        """把结构残缺的操作意图显式标 suspect 并留痕（R2-F3）。"""
        op_id = op["op_id"]
        if not any(
            raw.get("op_id") == op_id and raw.get("action") == "operation_suspect"
            for raw in self._audit_raw_records()
        ):
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill=op.get("skill") if isinstance(op.get("skill"), str) else "",
                    action="operation_suspect",
                    actor="shell",
                    reason=f"操作意图结构不完整，已存疑待人工核对：{issue}",
                    op_id=op_id,
                )
            )
        self._update_operation(op_id, "suspect", issue=issue)

    def _note_recovery_failure(self, op: dict, exc: Exception) -> None:
        """恢复失败显式留痕（R2-F3）：同一操作同一原因只记一次，
        不刷屏；记录留在审计里，recovery_issues() 查得到，绝不
        再像旧版那样裸 except 静默吞掉、调用方无从知晓。"""
        op_id = op.get("op_id", "")
        reason = f"恢复未完成操作时出错：{type(exc).__name__}: {exc}"
        if any(
            raw.get("op_id") == op_id
            and raw.get("action") == "recovery_failed"
            and raw.get("reason") == reason
            for raw in self._audit_raw_records()
        ):
            return
        self._append_audit(
            AuditRecord(
                timestamp=self._now_iso(),
                date=self._today(),
                skill=op.get("skill") if isinstance(op.get("skill"), str) else "",
                action="recovery_failed",
                actor="shell",
                reason=reason,
                op_id=op_id,
            )
        )

    def recovery_issues(self) -> list[dict]:
        """恢复没能干净处理的操作清单（R2-F3）：结构存疑的意图
        （kind="suspect"）、恢复过程报错且仍未终结的操作
        （kind="recovery_failed"）、目录交换还没恢复完的操作
        （kind="swap_pending"，R3-F2——不许因为操作被标了别的
        状态就把未完成交换从清单里抹掉）。只读查询，不拿锁、
        不触发恢复本身；返回 [] 表示没有已知恢复问题。操作一旦
        走到终态（done/aborted/conflict），其旧 recovery_failed
        不再列出；交换恢复完成且操作终结后 swap_pending 自动
        消项。"""
        issues: list[dict] = []
        ops = {op["op_id"]: op for op in self._read_operations()}
        for op in ops.values():
            if op.get("state") == "suspect":
                issues.append(
                    {
                        "op_id": op["op_id"],
                        "skill": op.get("skill")
                        if isinstance(op.get("skill"), str)
                        else "",
                        "kind": "suspect",
                        "detail": op.get("issue") or "操作意图结构不完整",
                    }
                )
            swap = op.get("swap")
            if (
                op.get("state") not in ("done", "aborted", "conflict", "suspect")
                and isinstance(swap, dict)
                and swap.get("phase") not in (None, "done", "rolled_back")
            ):
                issues.append(
                    {
                        "op_id": op["op_id"],
                        "skill": op.get("skill")
                        if isinstance(op.get("skill"), str)
                        else "",
                        "kind": "swap_pending",
                        "detail": (
                            f"目录交换未完成（阶段 {swap.get('phase')}），"
                            "技能目录待恢复完成或人工处理"
                        ),
                    }
                )
        for raw in self._audit_raw_records():
            if raw.get("action") != "recovery_failed":
                continue
            op = ops.get(raw.get("op_id") or "")
            if op is not None and op.get("state") in (
                "done",
                "aborted",
                "conflict",
                "suspect",
            ):
                continue
            issues.append(
                {
                    "op_id": raw.get("op_id") or "",
                    "skill": raw.get("skill") or "",
                    "kind": "recovery_failed",
                    "detail": raw.get("reason") or "",
                }
            )
        return issues

    def _recover_pending_swap(self, op: dict) -> None:
        """目录交换跨进程恢复（R2-F4）：进程在两次改名之间猝死时，
        按操作日志的交换记录与磁盘实际状态把技能目录找回可用
        状态——技能目录还在，就清掉残留暂存/备份并对齐阶段；
        目录不在（死在改名之间），暂存内容完整等于改后内容就
        完成安装，否则把旧目录换回；暂存与备份都没了，退而用
        改前提交的内容重建。实在恢复不了就保持原样：操作保持
        未终结、经 recovery_issues() 持续可见，待后续入口重试
        或人工处理（R3-F2），不假装恢复成功、更不许被误标成
        内容冲突终态。"""
        swap = op["swap"]
        skill_dir = Path(swap["skill_dir"])
        staging_dir = Path(swap["staging_dir"])
        backup_dir = Path(swap["backup_dir"])
        state = op.get("state", "prepared")

        def set_phase(phase: str) -> None:
            self._record_swap(
                op["op_id"],
                state,
                phase=phase,
                skill_dir=skill_dir,
                staging_dir=staging_dir,
                backup_dir=backup_dir,
            )

        if skill_dir.exists():
            if backup_dir.exists():
                # 新树已装好、旧树还没删：交换其实已完成，清残留
                shutil.rmtree(backup_dir, ignore_errors=True)
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
                set_phase("done")
            elif staging_dir.exists():
                # 旧树原样还在、暂存没装上：交换没真正开始，清暂存
                shutil.rmtree(staging_dir, ignore_errors=True)
                set_phase("rolled_back")
            else:
                set_phase("done")
            return
        # 技能目录不在：正死在两次改名之间
        if staging_dir.is_dir() and (
            self._tree_hash(self._read_dir_tree(staging_dir)) == op.get("after_hash")
        ):
            os.replace(staging_dir, skill_dir)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            set_phase("done")
            return
        if backup_dir.exists():
            os.replace(backup_dir, skill_dir)
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            set_phase("rolled_back")
            return
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        before_commit = op.get("before_commit")
        name = skill_dir.name
        if before_commit:
            tree = self._tree_at_commit_raw(before_commit, name)
            if tree:
                skill_dir.mkdir(parents=True, exist_ok=True)
                for rel_posix, data in tree.items():
                    target = skill_dir.joinpath(*PurePosixPath(rel_posix).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                set_phase("rolled_back")

    def _recover_operations(self) -> None:
        """恢复未完成操作（每个持锁写入口在锁内先跑一遍）：

        - 先修操作日志尾行（R2-F3），再处理未完成的目录交换
          （R2-F4）：进程猝死留下的半截交换先把技能目录恢复到
          可用状态，后面的哈希判定才有意义；
        - 结构不完整的操作意图显式标 suspect 并留痕（R2-F3），
          不当干净跳过；恢复出错留 recovery_failed 审计（同因
          不重复记），recovery_issues() 查得到，不再静默吞；
        - 现行内容 == 改后哈希（改动已落盘）：补齐镜像提交、基线、
          审计与通知（按 op_id 去重），标 done；
        - 现行内容 == 改前哈希（没落盘）：留 operation_failed 痕，标 aborted；
        - 两边都对不上（其后又被人动过）：留 operation_conflict 痕，
          标 conflict，留待人工处理，不擅自覆盖。
        单个操作恢复出错不堵住其余操作与本次调用，下次入口再试。
        例外（R3-F2）：目录交换还没恢复完的操作不许走上面的哈希
        判定——交换恢复出错、或磁盘实况不凑手没恢复完时，技能
        目录可能正缺着，拿空目录去比哈希只会误判成内容冲突、
        一标 conflict 就再也没人重试。保持未终结、留痕，跳过本
        轮判定，下个持锁入口在故障解除后继续完成恢复；未完成
        交换经 recovery_issues() 的 swap_pending 持续可见。
        """
        self._repair_journal_tail()
        for op in self._read_operations():
            if op.get("state") in ("done", "aborted", "conflict", "suspect"):
                continue
            swap = op.get("swap")
            if isinstance(swap, dict) and swap.get("phase") not in (
                None,
                "done",
                "rolled_back",
            ):
                try:
                    self._recover_pending_swap(op)
                except Exception as exc:  # noqa: BLE001 - 失败要显式留痕，不堵其余恢复
                    self._note_recovery_failure(op, exc)
                    continue  # 交换未恢复完：不许落进内容冲突判定（R3-F2）
                fresh = {item["op_id"]: item for item in self._read_operations()}
                fresh_swap = fresh.get(op["op_id"], {}).get("swap")
                if isinstance(fresh_swap, dict) and fresh_swap.get("phase") not in (
                    None,
                    "done",
                    "rolled_back",
                ):
                    self._note_recovery_failure(
                        op,
                        SkillSafetyError(
                            "目录交换未能恢复完成（磁盘实况不凑手），"
                            "保持未终结待后续入口重试或人工处理"
                        ),
                    )
                    continue
            issue = self._operation_structure_issue(op)
            if issue is not None:
                self._mark_operation_suspect(op, issue)
                continue
            try:
                self._recover_one(op)
            except Exception as exc:  # noqa: BLE001 - 同上：留痕后继续下一个
                self._note_recovery_failure(op, exc)

    def _mark_operation_conflict(
        self, op: dict, reason: str, *, after_commit: str | None = None
    ) -> None:
        """把未完成操作标 conflict 留痕待人工（同一操作只留一条痕）。"""
        op_id = op["op_id"]
        if not any(
            raw.get("op_id") == op_id and raw.get("action") == "operation_conflict"
            for raw in self._audit_raw_records()
        ):
            self._append_audit(
                AuditRecord(
                    timestamp=self._now_iso(),
                    date=self._today(),
                    skill=op["skill"],
                    action="operation_conflict",
                    actor=op.get("actor", "shell"),
                    reason=reason,
                    files=list(op.get("files") or []),
                    before_commit=op.get("before_commit"),
                    after_commit=(
                        after_commit
                        if after_commit is not None
                        else op.get("after_commit")
                    ),
                    op_id=op_id,
                )
            )
        self._update_operation(op_id, "conflict", recovered=True)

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
                # 提交后核对（R3-F4，与正常路径同一标准）：恢复补齐
                # 的提交内容必须等于操作意图的改后内容。恢复期间
                # 混进壳外状态的提交不许拿来推进基线、更不许发
                # 通知——标 conflict 留痕待人工，对账照样报得出。
                committed_tree = self._tree_at_commit_raw(after_commit, name)
                if self._tree_hash(committed_tree) != op.get("after_hash"):
                    self._mark_operation_conflict(
                        op,
                        "恢复补齐的镜像提交内容与操作意图的改后内容对不上"
                        "（疑似恢复期间壳外改动混入提交），未推进基线，留待人工处理",
                        after_commit=after_commit,
                    )
                    return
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
            self._mark_operation_conflict(
                op, "操作中断后现行内容与改前/改后都对不上，留待人工处理"
            )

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

    def _external_diff(
        self, name: str, current: dict[str, bytes] | None = None
    ) -> list[str]:
        """现行目录与已认可基线逐文件比对，返回有出入的文件（排序后）。

        两边都走 LF 归一化口径，只有换行符不同的不算改动。没有
        基线时无从对账，返回空列表——首次写操作建立基线走壳的
        正常流程，不算「吸收壳外改动」。current 传了就用这份已
        读到的内容比对（R2-F1：核验与构建用同一份，不重复读盘）。
        """
        baseline_commit = self._baseline_commit(name)
        if baseline_commit is None:
            return []
        baseline = self._tree_at_commit_raw(baseline_commit, name)
        if current is None:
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

    def _guard_no_external_changes(self, name: str) -> dict[str, bytes]:
        """写操作前对账：有未认账的壳外改动就硬闸拒绝（先留痕再拒绝）。

        返回核验当刻读到的现行内容——调用方必须拿它当改前基准
        往下构建，不许再读一次盘（R2-F1：核验、构建、提交依据
        同一份已认可内容；闸后又被壳外改动的内容，靠落盘前复核
        检出并拒绝，绝不混进基准被静默认账）。"""
        current = self._read_tree(name)
        files = self._external_diff(name, current)
        if not files:
            return current
        self._note_external_change(name, files)
        raise SkillSafetyError(
            f"技能 {name!r} 有未确认的壳外改动（{'、'.join(files)}）："
            "有人绕开安全壳直接改了文件，已拒绝执行。"
            "先用 detect_external_changes 查看，确认无误后用 "
            "adopt_external_changes 认账，或把文件改回基线的样子"
        )

    def _assert_current_tree(
        self, name: str, expected: dict[str, bytes], stage: str
    ) -> None:
        """落盘前复核（R2-F1）：现行内容必须仍等于核验基准，期间被
        壳外改动过就留痕并明确拒绝——什么都不动，竞态不进构建。"""
        current = self._read_tree(name)
        if current == expected:
            return
        drift = self._external_diff(name, current)
        if drift:
            self._note_external_change(name, drift)
        raise SkillSafetyError(
            f"技能 {name!r} 在{stage}期间被壳外改动（现行内容与核验基准不一致），"
            "已拒绝执行、未动任何文件；先用 detect_external_changes 查看并处理"
        )

    def _assert_written_tree(self, name: str, expected: dict[str, bytes]) -> None:
        """落盘后复核（R2-F1）：现行内容必须等于刚落盘的目标内容，
        对不上（疑似壳外竞态在交换后又改了文件）就停在这里——不
        提交镜像、不推进基线、不记成功留痕；操作意图留在日志里，
        下个入口会按 conflict 留痕待人工，绝不静默认账。"""
        current = self._read_tree(name)
        if current != expected:
            raise SkillSafetyError(
                f"技能 {name!r} 落盘后复核不一致：现行内容与目标内容对不上"
                "（疑似壳外竞态），已停止提交与基线推进，操作留待恢复核对"
            )

    def _verify_committed_tree(
        self, name: str, commit: str, expected: dict[str, bytes], what: str
    ) -> None:
        """提交后核对（R2-F1）：镜像提交里的内容必须等于核验基准/
        目标内容，对不上说明提交那一刻读到的已是竞态内容——拒绝
        拿它推进基线；该提交只作历史记录保留，对账照样报得出。"""
        committed = self._tree_at_commit_raw(commit, name)
        if committed != expected:
            raise SkillSafetyError(
                f"技能 {name!r} 的{what}提交内容与核验基准不一致（疑似壳外竞态），"
                "已拒绝推进基线；该提交只作历史记录保留"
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
            # 必须二进制追加（R2-F2）：文本句柄写 bytes 必抛
            # TypeError，有效尾条永远补不上换行、通知一直补不出。
            with self.outbox_path.open("ab") as handle:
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
            # 一次读盘定乾坤（R2-F1）：对账、哈希、提交核对都用这
            # 一份现行内容，不给中途竞态留二次读盘的窗口。
            current_tree = self._read_tree(name)
            files = self._external_diff(name, current_tree)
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
                self._verify_committed_tree(name, after_commit, current_tree, "认账")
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
        # guard 返回的核验内容就是改前基准（R2-F1），下面构建只
        # 用这一份，不再二次读盘给竞态留窗口。
        before_tree = self._guard_no_external_changes(name)
        if not changes:
            return ChangeResult(skill=name, changed=False, action="change")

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

        # 落盘前复核（R2-F1）：核验之后现行内容又被壳外动过，就
        # 在这里拒绝——什么都不动，竞态内容不进快照、不进构建。
        self._assert_current_tree(name, before_tree, "自改构建")
        snap_commit = self._mirror_and_commit(
            name, f"[skill-safety] {self._today()} snapshot {name}: 自改前快照"
        )
        if snap_commit is not None:
            self._verify_committed_tree(name, snap_commit, before_tree, "自改前快照")
            before_commit = snap_commit
        else:
            # 镜像与历史一致：最新提交就是改前状态的回滚点。
            existing = self._commits_for(name)
            before_commit = existing[0] if existing else None
        baselines_now, _ = self._read_baselines()
        if name not in baselines_now and before_commit is not None:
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
        self._write_tree(name, after_tree, op_id=op_id)
        # 落盘后复核（R2-F1）：与目标对不上就停在这里，不提交、
        # 不推进基线，操作留待恢复按 conflict 核对。
        self._assert_written_tree(name, after_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} change {name} by {actor}: {reason or '自改'}",
        )
        if after_commit is not None:
            self._verify_committed_tree(name, after_commit, after_tree, "自改")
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
        # 防绕行硬闸：同 apply_change，回滚前也先对账；guard 返回
        # 的核验内容即现状基准（R2-F1），下面只用这一份。
        current_tree = self._guard_no_external_changes(name)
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
        # 落盘前复核（R2-F1）：核验之后现状又被壳外动过就拒绝。
        self._assert_current_tree(name, current_tree, "回滚构建")
        self._write_tree(name, target_tree, op_id=op_id)
        # 落盘后复核（R2-F1）：同 apply_change，对不上就停在这里。
        self._assert_written_tree(name, target_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} rollback {name} to {target[:8]} by {actor}: "
            f"{reason or '回滚'}",
        )
        if after_commit is not None:
            self._verify_committed_tree(name, after_commit, target_tree, "回滚")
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
