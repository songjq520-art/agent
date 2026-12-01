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
#      哪些文件、前后提交号），按日期可查。
#   ③ 真改了才通知——apply_change / rollback 真产生内容差异时，
#      返回值里带一行通知文本；内容没变（空改）不提交、不产生
#      通知（notification=None），绝不刷通知。
#   ④ 受保护区永不自改——构造时给定的保护名单（自带技能与核心 /
#      性情区技能由接线方传入），以及 SKILL.md frontmatter 里自带
#      metadata.protected = "true" 标记的技能，写路径（改、删、
#      回滚）一律硬拦；拦下的尝试也留痕，但不产生通知。
#   ⑤ 防绕行——壳管得住走壳的写入口，管不住有人绕开壳直接改磁盘
#      上的技能文件；所以每次写操作（自改 / 回滚）动手前先对账：
#      现行目录与最新快照不一致（壳外改动）就硬闸拒绝，绝不把
#      壳外状态默默当成新基线。壳外改动可随时用
#      detect_external_changes 查（发现即留痕、同一批不重复留痕）；
#      唯一吸收它的路是显式调用 adopt_external_changes 认账落账。
#   ⑥ 通知待发箱——真改动的通知除了返回值，还追加进
#      notification_outbox.jsonl 待发箱，不许只活在返回值里；
#      接线方用 pending_notifications 取未确认的、送达后用
#      ack_notifications 确认，确认状态单独落盘、重启不丢。
# 边界（不推翻决定九、十四）：本模块只做壳本身——不接聊天 / 主流程，
#   不实现「自生成技能自动转正」，第一批技能仍须人工点头转正；
#   apply_change 是以后放权自动改时预留的唯一写入口，本块不接调用方。
# 关系：改后校验依赖 skills/skill_format.py；目录布局与
#   skills/registry.py 的发现口径一致（root 的一级子目录、含 SKILL.md）。
#   历史仓库与审计日志默认放在 root/.skill-safety/ 下；该目录没有
#   SKILL.md，registry 的 discover 天然跳过它，不会混进技能索引。
# 换行符口径：壳内统一以 LF 为文本规范形——十二跑在 Windows 上，
#   技能文件落盘常是 CRLF，若逐字节比对会把「没改」误判成「改了」
#   （假通知、假留痕）。读现行内容、读历史内容、编码传入内容三处
#   都先归一化（\r\n → \n）再比对 / 提交 / 落盘；只有能按 UTF-8
#   解码的内容才归一化，二进制文件按原始字节处理、绝不动。

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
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

SKILL_FILE_NAME = "SKILL.md"
HISTORY_DIR_NAME = ".skill-safety"
_GIT_IDENTITY = ("-c", "user.name=shier-skill-safety", "-c", "user.email=skill-safety@localhost")
# 与 registry.activate 的资源口径一致：缓存不是技能内容，不进历史版本。
_IGNORED_PARTS = {"__pycache__"}
_IGNORED_SUFFIXES = {".pyc"}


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
    action: str  # "change" | "rollback" | "blocked" | "external_change" | "adopt_external"
    actor: str
    reason: str
    files: list[str] = field(default_factory=list)
    before_commit: str | None = None
    after_commit: str | None = None
    fingerprint: str = ""  # 仅 external_change 用：这批壳外改动的内容指纹，去重靠它


@dataclass
class NotificationEntry:
    """通知待发箱里的一条（notification_outbox.jsonl 的一行）。"""

    id: int  # 待发箱内单调递增序号，ack 按它确认
    timestamp: str  # ISO 8601，北京时间
    date: str  # YYYY-MM-DD，北京时间
    skill: str
    action: str  # "change" | "rollback"
    notification: str  # 通知原文（一行）


def _is_ignored(rel: PurePosixPath) -> bool:
    return any(part in _IGNORED_PARTS for part in rel.parts) or rel.suffix in _IGNORED_SUFFIXES


def _normalize_text_bytes(data: bytes) -> bytes:
    """把文本内容归一化成 LF 规范形（\\r\\n → \\n）。

    只有能按 UTF-8 严格解码的内容才归一化；解不开的按二进制
    原样返回——二进制文件里出现的 \\r\\n 字节是内容本身，绝不能动。
    """
    if b"\r\n" not in data:
        return data
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return data
    return text.replace("\r\n", "\n").encode("utf-8")


class SkillSafetyShell:
    """技能自改安全壳：管一个技能根目录的快照、受控改写、回滚与留痕。

    root：技能根目录（一级子目录各是一个技能，与 SkillRegistry.discover 同口径）。
    protected_names：保护名单（技能 name）。自带技能、核心/性情区技能
        由接线方在这里传入；名单之外，SKILL.md 自带 protected 标记的
        技能同样受保护。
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
        self._now_fn = now_fn or (lambda: datetime.now(SHANGHAI_TZ))

    # ---------- 保护名单 ----------

    def is_protected(self, name: str) -> bool:
        """技能是否受保护：名单命中，或其 SKILL.md 带 protected 标记。

        SKILL.md 读不出来 / 校验不过时从严处理：只要名单命中就拦；
        标记读不到不额外拦（文件本身坏了另有校验管）。
        """
        if name in self._protected:
            return True
        skill_file = self.root / name / SKILL_FILE_NAME
        if skill_file.is_file():
            try:
                metadata, _ = load_skill_md(skill_file)
            except (SkillFormatError, OSError):
                return False
            return metadata.metadata.get("protected", "").strip().lower() == "true"
        return False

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
        return self.root / name

    def _read_tree(self, name: str) -> dict[str, bytes]:
        """读技能目录的全部内容文件（跳过缓存），键是 POSIX 相对路径。"""
        skill_dir = self._skill_dir(name)
        tree: dict[str, bytes] = {}
        if not skill_dir.is_dir():
            return tree
        for item in sorted(skill_dir.rglob("*")):
            if not item.is_file():
                continue
            rel = PurePosixPath(item.relative_to(skill_dir).as_posix())
            if _is_ignored(rel):
                continue
            tree[rel.as_posix()] = _normalize_text_bytes(item.read_bytes())
        return tree

    def _write_tree(self, name: str, tree: dict[str, bytes]) -> None:
        """把内存映射整体落盘：先清掉现行内容文件，再逐个写回。

        只动内容文件（缓存目录原样保留），保证落盘结果与映射严格一致，
        被删的文件不会残留。
        """
        skill_dir = self._skill_dir(name)
        skill_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(skill_dir.rglob("*"), reverse=True):
            if item.is_file():
                rel = PurePosixPath(item.relative_to(skill_dir).as_posix())
                if not _is_ignored(rel):
                    item.unlink()
        for rel_posix, data in tree.items():
            target = skill_dir.joinpath(*PurePosixPath(rel_posix).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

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
        """取某个提交里该技能的内容，不校验 SKILL.md 是否齐全（对账用）。"""
        proc = self._git(
            "ls-tree", "-r", "--name-only", commit, "--", name, check=False
        )
        if proc.returncode != 0:
            raise SkillSafetyError(f"找不到提交 {commit!r}")
        tree: dict[str, bytes] = {}
        prefix = f"{name}/"
        for line in proc.stdout.decode("utf-8", "replace").splitlines():
            entry = line.strip()
            if not entry.startswith(prefix):
                continue
            rel = entry[len(prefix) :]
            content = self._git("show", f"{commit}:{entry}").stdout
            tree[rel] = _normalize_text_bytes(content)
        return tree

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
            },
            ensure_ascii=False,
        )
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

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
                )
            )
        return records

    # ---------- 防绕行：壳外改动对账 ----------

    def _skills_with_history(self) -> list[str]:
        """历史仓库里有镜像目录的技能名（即有快照基线可对账的）。"""
        if not self.repo_dir.is_dir():
            return []
        return sorted(
            child.name
            for child in self.repo_dir.iterdir()
            if child.is_dir() and child.name != ".git"
        )

    def _external_diff(self, name: str) -> list[str]:
        """现行目录与最新快照逐文件比对，返回有出入的文件（排序后）。

        两边都走 LF 归一化口径，只有换行符不同的不算改动。没有
        快照基线时无从对账，返回空列表——首次写操作建立基线走
        壳的正常流程，不算「吸收壳外改动」。
        """
        commits = self._commits_for(name)
        if not commits:
            return []
        baseline = self._tree_at_commit_raw(commits[0], name)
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
            "adopt_external_changes 认账，或把文件改回快照的样子"
        )

    # ---------- 通知待发箱 ----------

    def _read_outbox(self) -> list[NotificationEntry]:
        if not self.outbox_path.is_file():
            return []
        entries: list[NotificationEntry] = []
        for line in self.outbox_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue  # 崩溃写坏的半行跳过，别让一条坏行堵死整个待发箱
            entries.append(
                NotificationEntry(
                    id=int(raw["id"]),
                    timestamp=raw["timestamp"],
                    date=raw["date"],
                    skill=raw["skill"],
                    action=raw["action"],
                    notification=raw["notification"],
                )
            )
        return entries

    def _enqueue_notification(self, name: str, action: str, notification: str) -> None:
        """把一行通知追加进待发箱（只追加不删行，落盘刷盘防崩溃丢）。"""
        self.history_dir.mkdir(parents=True, exist_ok=True)
        entry = NotificationEntry(
            id=max((e.id for e in self._read_outbox()), default=0) + 1,
            timestamp=self._now_iso(),
            date=self._today(),
            skill=name,
            action=action,
            notification=notification,
        )
        line = json.dumps(
            {
                "id": entry.id,
                "timestamp": entry.timestamp,
                "date": entry.date,
                "skill": entry.skill,
                "action": entry.action,
                "notification": entry.notification,
            },
            ensure_ascii=False,
        )
        with self.outbox_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _read_acked_through(self) -> int:
        try:
            raw = json.loads(self.ack_path.read_text(encoding="utf-8"))
            return int(raw.get("acked_through") or 0)
        except (OSError, ValueError, AttributeError):
            return 0  # 确认状态读不出来时从严：当作都没确认，通知重新待发，不丢

    def _write_acked_through(self, value: int) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.ack_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"acked_through": value}), encoding="utf-8"
        )
        os.replace(tmp_path, self.ack_path)  # 临时文件 + 替换，写一半崩了也不坏原状态

    def pending_notifications(self) -> list[NotificationEntry]:
        """还没确认送达的通知，按产生顺序。重启后照样读得到。"""
        acked = self._read_acked_through()
        return [e for e in self._read_outbox() if e.id > acked]

    def ack_notifications(self, through_id: int | None = None) -> int:
        """确认送达：id ≤ through_id 的通知不再待发，返回新确认的条数。

        through_id 不传＝确认当前全部。确认状态落盘、重启不丢；
        重复确认同一批幂等（返回 0）。through_id 超过现有最大 id
        时只确认到现有最大，不预确认未来的通知。
        """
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
        return self._commits_for(name)

    def snapshot(self, name: str, *, actor: str = "shell", reason: str = "") -> ChangeResult:
        """给技能当前状态拍快照：镜像进历史仓库，有变化才提交。

        快照是只读备份动作，不受保护名单限制（保护拦的是「改」，
        不是「备」）；但技能不存在时报错。
        """
        if not (self._skill_dir(name) / SKILL_FILE_NAME).is_file():
            raise SkillSafetyError(f"没有这个技能（缺 SKILL.md）：{name!r}")
        before = self._commits_for(name)
        commit = self._mirror_and_commit(
            name, f"[skill-safety] {self._today()} snapshot {name}: {reason or '快照备份'}"
        )
        if commit is None:
            return ChangeResult(skill=name, changed=False, action="snapshot")
        return ChangeResult(
            skill=name,
            changed=True,
            action="snapshot",
            before_commit=before[0] if before else None,
            after_commit=commit,
        )

    def detect_external_changes(
        self, skill_name: str | None = None
    ) -> dict[str, list[str]]:
        """对账：找出被绕开壳直接改过的技能及文件。

        skill_name 不传就查全部有快照基线的技能。返回 {技能: [文件]}
        只含真有出入的技能。发现改动即留痕（action="external_change"，
        同一批改动不重复留痕）。只读对账：不改任何文件、不动基线。
        """
        names = (
            [skill_name]
            if skill_name is not None
            else self._skills_with_history()
        )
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
        """认账：把当前磁盘状态作为新快照落账，吸收壳外改动。

        这是壳外改动成为新基线的唯一路径——必须显式调用。落账后
        对账归零、写闸口放行；留痕一条（action="adopt_external"）。
        没有壳外改动时返回 changed=False，不提交、不留痕。
        """
        files = self._external_diff(name)
        if not files:
            return ChangeResult(skill=name, changed=False, action="adopt_external")
        commits = self._commits_for(name)
        before_commit = commits[0] if commits else None
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} adopt-external {name} by {actor}: "
            f"{reason or '认账壳外改动'}",
        )
        if after_commit is None:
            return ChangeResult(skill=name, changed=False, action="adopt_external")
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
            )
        )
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
        """校验改动路径：必须是技能目录内的 POSIX 相对路径，不许越界。"""
        pure = PurePosixPath(rel)
        if pure.is_absolute() or not pure.parts or any(
            part in ("..", "") for part in pure.parts
        ):
            raise SkillSafetyError(f"改动路径不合法（须是技能目录内相对路径）：{rel!r}")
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
        流程（顺序即安全顺序）：
          1. 保护名单硬拦（拦下留痕）；防绕行对账——现行目录与
             最新快照不一致（壳外改动未认账）同样硬闸拒绝；
          2. 在内存里算改后内容，与现状比对（两边都先归一化成
             LF 规范形，CRLF / LF 同一段文字算同一内容）——没差异
             直接返回 changed=False，不提交、不留痕、不通知；
          3. 改后的 SKILL.md 先在内存里过格式校验（且 name 不许变），
             不过就不落盘；
          4. 把改前状态提交成快照（回滚点），再落盘、镜像提交新状态；
          5. 留痕一条，返回一行通知。
        """
        self._guard_write(name, actor, reason)
        skill_file = self._skill_dir(name) / SKILL_FILE_NAME
        if not skill_file.is_file():
            raise SkillSafetyError(f"没有这个技能（缺 SKILL.md）：{name!r}")
        # 防绕行硬闸：现行目录与最新快照对不上（有人绕开壳改了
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

        before_commit = self._mirror_and_commit(
            name, f"[skill-safety] {self._today()} snapshot {name}: 自改前快照"
        )
        if before_commit is None:
            # 镜像与历史一致：最新提交就是改前状态的回滚点。
            existing = self._commits_for(name)
            before_commit = existing[0] if existing else None
        self._write_tree(name, after_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} change {name} by {actor}: {reason or '自改'}",
        )
        files = sorted(touched)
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
            )
        )
        notification = (
            f"技能「{name}」已自改（{self._today()}）：动了 {len(files)} 个文件"
            f"（{'、'.join(files)}），可回滚到 {(before_commit or '')[:8] or '无快照'}"
        )
        self._enqueue_notification(name, "change", notification)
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
        """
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
        current_tree = self._read_tree(name)
        if target_tree == current_tree:
            return ChangeResult(skill=name, changed=False, action="rollback")
        before_commit = commits[0] if commits else None
        self._write_tree(name, target_tree)
        after_commit = self._mirror_and_commit(
            name,
            f"[skill-safety] {self._today()} rollback {name} to {target[:8]} by {actor}: "
            f"{reason or '回滚'}",
        )
        changed_files = sorted(
            rel
            for rel in set(target_tree) | set(current_tree)
            if target_tree.get(rel) != current_tree.get(rel)
        )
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
            )
        )
        notification = (
            f"技能「{name}」已回滚（{self._today()}）：恢复到 {target[:8]} 的版本，"
            f"动了 {len(changed_files)} 个文件"
        )
        self._enqueue_notification(name, "rollback", notification)
        return ChangeResult(
            skill=name,
            changed=True,
            action="rollback",
            before_commit=before_commit,
            after_commit=after_commit,
            files=changed_files,
            notification=notification,
        )
