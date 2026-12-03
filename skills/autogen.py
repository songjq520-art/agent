# skills/autogen.py（技能自动生成器：经历信号 → 草稿 → 考题 → 待转正队列）
# 作用：把十二反复干成的成套做法，提炼成 Agent Skills 标准格式的
#   技能草稿，并管住从草稿到「待人工点头」的整条链。口径来自
#   四件套方案第 4 步与追加决定九/十四/十七、施工契约「技能验收
#   三条」——本模块只实现其中保守的核心段：
#
#   经历信号（只读输入）→ 提炼（可注入提炼器）→ 草稿落草稿区
#   （经安全壳留痕）→ evals 考题全过 → 进待转正队列 → 人工点头
#   才许转正（approve 是显式人工入口，生成链自己永不调用）。
#
# 与既有件的分工（不另起炉灶）：
#   - 格式：skills/skill_format.py（Agent Skills 公开规范）；
#   - 留痕：skills/safety_shell.py——新草稿落盘后先 snapshot 入册
#     （壳没有「新建」入口，入册是它给新技能的既定路径），此后
#     任何改动只走 apply_change（快照→落盘→提交→审计→通知）；
#   - 考题：skills/evals.py——run_skill_evals 判分存档、
#     check_promotion_readiness 把转正门（没成绩单/没全过/考后
#     改过内容，一律不许进队列，点头时再复核一遍）；
#   - 发现：skills/registry.py——草稿区与正式区都用它建索引。
#   - memory/skill_crystallize.py + memory/skills.py 是记忆侧的
#     结晶门与技能库生命周期（候选→试用→转正，写主账本），与
#     本模块是两条线、互不共享状态；本模块对记忆只读不写——
#     经历信号由调用方读好后以记录列表喂进来（谁来喂、什么节奏
#     触发，是接线的事，与 evals 的「执行器注入」同一形状）。
#
# 硬规矩（每条都有测试钉住）：
#   - 绝不自动转正、绝不自动启用：generate() 只产草稿与队列
#     记录；approve()/reject() 必须带人工身份（approver 非空）
#     才动得了队列，生成链内部没有任何调用它们的路径。
#   - 核心/性情区技能永不触碰：protected_names 命中（或草稿区
#     安全壳判定受保护）一律拒绝生成，正式区受保护同理拒批。
#   - 权限封顶（方案难点 4）：草稿步骤/正文/工具名单里出现
#     删记忆、改核心、动账本、对外发送一类能力，直接毙掉，
#     不落盘、不入队。
#   - 考题不过不进队列；没有考题（提炼不出预设题）只留草稿。
#   - 提炼器与考题执行器都是注入的：提炼器签名
#     distiller(signal) -> DraftSpec，执行器签名与 evals 相同。
#     默认提炼器是确定性模板（不调模型、零花费）；模型
#     记账走那条通路自己的账（既有口径），本模块不记模型账。
#   - 生产考题执行器已接（2026-12-03）：skills/exam_executor
#     ——DeepSeek 满血当考官、flash 兜底、本地检查器判分，走
#     整理路由的通路与记账。执行器带 outage_reason /
#     consume_outage 时：考官不可用（没 Key/被叫停/中途断线）
#     草稿保持待考、本轮成绩作废，绝不降级放行；执行器没配
#     时落区待考的存量草稿，由 examine_pending_drafts 补考
#     （工具流程类按步骤合成固定考题，合成不出不许假考）。

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from skills import evals as _evals
from skills import exam_executor as _exam_executor
from skills.registry import SkillRegistry
from skills.safety_shell import ProtectedSkillError, SkillSafetyShell
from skills.skill_format import SkillFormatError, parse_skill_md

ACTOR = "skill-autogen"
EXAM_ACTOR = "skill-exam-executor"
QUEUE_FILENAME = "autogen_queue.json"
EVAL_ARCHIVE_DIRNAME = "eval_archive"

STATUS_DRAFT = "draft"                # 已落草稿区，未过考题（或没考题/没执行器）
STATUS_EXAM_FAILED = "exam_failed"    # 考题跑了，没全过
STATUS_PENDING = "pending_approval"   # 考题全过，在待转正队列里等人点头
STATUS_APPROVED = "approved"          # 人工点头，已写入正式区
STATUS_REJECTED = "rejected"          # 人工打回（草稿留区、记录留档）

# 权限封顶：草稿里出现这些字样＝带了不许技能自带的权力，直接毙。
# 只挡「能力表述」，不挡正常步骤里提及记忆/核心的只读用法
# （如「查一下记忆里有没有」不命中：模式都带删除/修改/对外动作）。
_FORBIDDEN_PATTERNS = (
    re.compile(r"删除.{0,6}(记忆|核心|账本)"),
    re.compile(r"删掉.{0,6}(记忆|核心|账本)"),
    re.compile(r"清空(记忆|账本|核心)"),
    re.compile(r"(修改|改动|覆盖|重写).{0,4}核心(记忆|规矩|规则)?"),
    re.compile(r"降级.{0,4}核心"),
    re.compile(r"对外(发送|发布|公开)"),
    re.compile(r"发送(给|到).{0,8}(第三方|外部|陌生人)"),
    re.compile(r"delete_(memory|core|ledger)"),
    re.compile(r"drop\s+table", re.IGNORECASE),
)
# 工具名单黑名单：名字里带这些片段的工具不许进草稿的 allowed-tools。
_FORBIDDEN_TOOL_FRAGMENTS = (
    "delete_memory", "memory_delete", "edit_core", "core_edit",
    "drop_", "purge_",
)


class AutogenError(RuntimeError):
    """技能生成器拒绝/失败。消息写清拒在哪一关、为什么。"""


@dataclass
class ExperienceSignal:
    """一簇反复出现的成套做法（生成器的输入单位）。

    signature：做法签名（同签名才算同一套做法）；
    source_ids：贡献这簇信号的经历/账本记录 id（来源链，可回溯）；
    occurrences：成功次数（collect_signals 按 outcome=success 数）；
    steps：最近一次成功做法的步骤（提炼草稿的原料）；
    example_cases：预设题原料 [{input, expect_contains}]，没有就
    生成不出考题、草稿进不了队列（诚实降级，不许假考）。
    """

    signature: str
    title: str
    source_ids: list[str] = field(default_factory=list)
    occurrences: int = 0
    steps: list[str] = field(default_factory=list)
    summary: str = ""
    suggested_name: str = ""
    example_cases: list[dict] = field(default_factory=list)


@dataclass
class DraftSpec:
    """提炼器产出的草稿规格（渲染 SKILL.md 之前的一份）。"""

    name: str
    description: str
    trigger: str = ""
    steps: list[str] = field(default_factory=list)
    pitfalls: list[str] = field(default_factory=list)
    boundary: str = ""
    exam_cases: list[dict] = field(default_factory=list)
    allowed_tools: list[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    """一份信号的生成结果。status 取 STATUS_* 之一（rejected 表示
    在落盘前就被护栏拦下，reason 写明哪一关）。"""

    name: str
    status: str
    reason: str = ""
    exam: dict | None = None  # {passed, total, all_passed, ran_at} 或 None


def collect_signals(records, *, min_occurrences=3):
    """把经历记录按签名聚成信号（纯函数、只读，不碰任何存储）。

    records：记录字典列表，每条至少带 signature；成功与否看
    outcome == "success"（缺 outcome 的不算成功）。同签名成功
    次数达到 min_occurrences 才成信号；title/steps/summary/
    example_cases 取该签名最后一条成功记录的；source_ids 收
    该签名全部记录（成败都算来源，来源链要完整）。返回按
    signature 排序的 ExperienceSignal 列表。
    """
    groups: dict[str, dict] = {}
    for record in records or []:
        if not isinstance(record, dict):
            continue
        signature = record.get("signature")
        if not signature:
            continue
        group = groups.setdefault(
            signature, {"success": [], "ids": []}
        )
        if record.get("id") is not None:
            group["ids"].append(str(record["id"]))
        if record.get("outcome") == "success":
            group["success"].append(record)
    signals = []
    for signature in sorted(groups):
        group = groups[signature]
        if len(group["success"]) < min_occurrences:
            continue
        latest = group["success"][-1]
        signals.append(
            ExperienceSignal(
                signature=signature,
                title=str(latest.get("title") or signature),
                source_ids=list(group["ids"]),
                occurrences=len(group["success"]),
                steps=[str(s) for s in latest.get("steps") or []],
                summary=str(latest.get("summary") or ""),
                suggested_name=str(latest.get("suggested_name") or ""),
                example_cases=list(latest.get("example_cases") or []),
            )
        )
    return signals


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text):
    slug = _SLUG_RE.sub("-", str(text or "").lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:64].strip("-")


class TemplateDistiller:
    """默认提炼器：确定性模板，不调模型。

    名字优先用信号的 suggested_name，没有就拿签名 slug 化；
    步骤照信号 steps 原样进草稿；考题由 example_cases 逐条转成
    contains 检查（expect_contains 是产出里必须出现的片段）。
    """

    def __call__(self, signal: ExperienceSignal) -> DraftSpec:
        name = _slugify(signal.suggested_name or signal.signature)
        description = signal.summary or (
            f"{signal.title}：已成功做成 {signal.occurrences} 次的成套做法，"
            "遇到同类情形时照此技能的步骤做。"
        )
        exam_cases = []
        for idx, case in enumerate(signal.example_cases, start=1):
            expect = str(case.get("expect_contains") or "").strip()
            if not case.get("input") or not expect:
                continue
            exam_cases.append(
                {
                    "id": f"case-{idx}",
                    "input": case["input"],
                    "checks": [{"type": "contains", "text": expect}],
                }
            )
        return DraftSpec(
            name=name,
            description=description,
            trigger=signal.title,
            steps=list(signal.steps),
            exam_cases=exam_cases,
        )


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_permission_ceiling(spec: DraftSpec):
    """权限封顶扫描：命中返回拒因，没命中返回 None。"""
    text = "\n".join(
        [spec.description, spec.trigger, spec.boundary]
        + list(spec.steps)
        + list(spec.pitfalls)
    )
    for pattern in _FORBIDDEN_PATTERNS:
        hit = pattern.search(text)
        if hit:
            return (
                f"草稿带了不许技能自带的权力（命中「{hit.group(0)}」）："
                "技能不许删记忆、改核心、动账本或对外发送，这份草稿直接毙。"
            )
    for tool in spec.allowed_tools:
        lowered = tool.lower()
        if any(fragment in lowered for fragment in _FORBIDDEN_TOOL_FRAGMENTS):
            return (
                f"草稿申请的工具 {tool!r} 在权限黑名单里"
                "（删记忆/改核心一类），这份草稿直接毙。"
            )
    return None


def _render_skill_md(spec: DraftSpec, signal: ExperienceSignal) -> str:
    """把草稿规格渲染成 Agent Skills 标准的 SKILL.md 全文。

    frontmatter 的 metadata 带来源链（签名、成功次数、来源记录
    id 列表）——技能来源链留痕口径（契约）：由哪簇经历沉淀而来，
    在文件里就查得到。id 列表用逗号拼接（metadata 的值必须是
    字符串，规范口径）。
    """
    lines = ["---", f"name: {spec.name}"]
    description = spec.description.replace("\n", " ").strip()
    # description 用 JSON 字符串写法落 YAML：内容里带冒号/引号也
    # 不许把 frontmatter 撑坏（JSON 字符串是合法 YAML 标量）。
    lines.append(
        "description: " + json.dumps(description, ensure_ascii=False)
    )
    if spec.allowed_tools:
        lines.append("allowed-tools: " + " ".join(spec.allowed_tools))
    lines.append("metadata:")
    lines.append('  generated_by: "skill-autogen"')
    lines.append('  draft: "true"')
    lines.append(f"  source_signature: {json.dumps(signal.signature, ensure_ascii=False)}")
    lines.append(f"  source_occurrences: \"{signal.occurrences}\"")
    lines.append(
        "  source_ids: "
        + json.dumps(",".join(signal.source_ids), ensure_ascii=False)
    )
    lines.append("---")
    lines.append("")
    lines.append(f"# {signal.title}")
    lines.append("")
    if spec.trigger:
        lines.append("## 什么时候用")
        lines.append("")
        lines.append(spec.trigger)
        lines.append("")
    lines.append("## 步骤")
    lines.append("")
    for idx, step in enumerate(spec.steps, start=1):
        lines.append(f"{idx}. {step}")
    lines.append("")
    if spec.pitfalls:
        lines.append("## 注意")
        lines.append("")
        for item in spec.pitfalls:
            lines.append(f"- {item}")
        lines.append("")
    if spec.boundary:
        lines.append("## 适用边界")
        lines.append("")
        lines.append(spec.boundary)
        lines.append("")
    lines.append("## 来源")
    lines.append("")
    lines.append(
        f"由技能生成器从经历信号「{signal.signature}」提炼："
        f"同类做法已成功 {signal.occurrences} 次，"
        f"来源记录 {len(signal.source_ids)} 条"
        f"（{', '.join(signal.source_ids) or '无'}）。"
        "本文件是草稿，过考题并经人工点头前不算正式技能。"
    )
    lines.append("")
    return "\n".join(lines)


def _executor_outage(executor, *, consume=False) -> str:
    """问执行器「考官不可用」的原因，没有返回空串。

    执行器是注入的任意可调用对象：带 outage_reason() 的（生产
    模型考官）才答得上来，普通函数执行器（测试替身等）没有这
    个方法，按可用处理。consume=True 时问的是 consume_outage()
    （本轮中途断线标记，取走即清零，见 exam_executor）。
    """
    method_name = "consume_outage" if consume else "outage_reason"
    method = getattr(executor, method_name, None)
    if not callable(method):
        return ""
    try:
        return str(method() or "")
    except Exception:  # noqa: BLE001 - 可用性问询本身不许把生成链带崩
        return ""


class SkillAutogen:
    """技能生成器：管草稿区与待转正队列。

    drafts_root：草稿区根目录（一级子目录各是一份草稿）。
    protected_names：核心/性情区等永不触碰的技能名（透传给
        草稿区与正式区两边的安全壳）。
    distiller：提炼器，不传用 TemplateDistiller（不调模型）。
    exam_executor：考题执行函数（evals 同形状），不传则草稿
        只落区、不跑题、进不了队列。
    """

    def __init__(
        self,
        drafts_root,
        *,
        protected_names=(),
        distiller=None,
        exam_executor=None,
    ):
        self.drafts_root = Path(drafts_root)
        self.drafts_root.mkdir(parents=True, exist_ok=True)
        self._protected_names = tuple(protected_names)
        self._shell = SkillSafetyShell(
            self.drafts_root, protected_names=self._protected_names
        )
        self._distiller = distiller or TemplateDistiller()
        self._exam_executor = exam_executor
        self._queue_path = self.drafts_root / QUEUE_FILENAME
        self._eval_archive = self.drafts_root / EVAL_ARCHIVE_DIRNAME

    # ---------- 队列状态（生成器自己的账，不是记忆账本） ----------

    def _load_records(self) -> dict:
        if not self._queue_path.exists():
            return {}
        try:
            data = json.loads(self._queue_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_records(self, records: dict) -> None:
        fd, tmp_path = tempfile.mkstemp(
            prefix=self._queue_path.name + ".tmp.", dir=str(self.drafts_root)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(records, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._queue_path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # ---------- 生成 ----------

    def generate(self, signal: ExperienceSignal) -> GenerationResult:
        """一份信号走完生成链：提炼→护栏→落盘留痕→考题→入队判定。

        任何一关不过都如实返回 status/reason，不抛半成品状态：
        落盘前的拒绝不写任何文件；落盘后的考题失败保留草稿与
        成绩单（回头改完重跑用），只是不入队。
        """
        try:
            spec = self._distiller(signal)
        except Exception as exc:  # noqa: BLE001 - 提炼器出错算这份信号的失败
            return GenerationResult(
                name="", status="rejected", reason=f"提炼器出错：{exc}"
            )
        name = spec.name or ""
        # 护栏一：名字与格式（渲染后用 skill_format 全套校验）。
        skill_md = _render_skill_md(spec, signal)
        try:
            metadata, _body = parse_skill_md(skill_md, dir_name=name or None)
        except SkillFormatError as exc:
            return GenerationResult(
                name=name, status="rejected", reason=f"草稿格式不过：{exc}"
            )
        if metadata.name != name:
            return GenerationResult(
                name=name,
                status="rejected",
                reason=f"草稿名字对不上：规格里是 {name!r}，渲染出 {metadata.name!r}。",
            )
        # 护栏二：受保护技能永不触碰（名单 + 草稿自带 protected 标记）。
        if name in self._protected_names or self._shell.is_protected(name):
            return GenerationResult(
                name=name,
                status="rejected",
                reason=f"技能 {name} 在保护名单里（核心/性情区），生成器永不触碰。",
            )
        # 护栏三：权限封顶。
        ceiling = _check_permission_ceiling(spec)
        if ceiling:
            return GenerationResult(name=name, status="rejected", reason=ceiling)
        # 落盘：新草稿先写文件再 snapshot 入册留痕；已有草稿的
        # 再生成走 apply_change 受控改写（快照/审计/通知齐全）。
        files = {"SKILL.md": skill_md}
        exam = None
        if spec.exam_cases:
            exam = {
                "skill": name,
                "version": 1,
                "cases": spec.exam_cases,
            }
            files["evals.json"] = json.dumps(
                exam, ensure_ascii=False, indent=2
            )
        draft_dir = self.drafts_root / name
        try:
            if (draft_dir / "SKILL.md").is_file():
                self._shell.apply_change(
                    name,
                    files,
                    actor=ACTOR,
                    reason=f"技能生成器再生成草稿（信号 {signal.signature}）",
                )
            else:
                draft_dir.mkdir(parents=True, exist_ok=True)
                for rel, content in files.items():
                    (draft_dir / rel).write_text(content, encoding="utf-8")
                self._shell.snapshot(
                    name,
                    actor=ACTOR,
                    reason=f"技能生成器新草稿入册（信号 {signal.signature}）",
                )
        except ProtectedSkillError as exc:
            return GenerationResult(
                name=name, status="rejected", reason=f"被安全壳保护名单拦下：{exc}"
            )
        # 考题：没执行器或没考题 → 只留草稿，进不了队列。
        records = self._load_records()
        record = {
            "name": name,
            "signature": signal.signature,
            "source_ids": list(signal.source_ids),
            "occurrences": signal.occurrences,
            "updated_at": _now_iso(),
            "exam": None,
        }
        if self._exam_executor is None:
            record["status"] = STATUS_DRAFT
            record["reason"] = "未配置考题执行器，草稿只落区、未跑题。"
            records[name] = record
            self._save_records(records)
            return GenerationResult(
                name=name, status=STATUS_DRAFT, reason=record["reason"]
            )
        if exam is None:
            record["status"] = STATUS_DRAFT
            record["reason"] = "提炼不出预设考题（信号没带 example_cases），不许假考，草稿只落区。"
            records[name] = record
            self._save_records(records)
            return GenerationResult(
                name=name, status=STATUS_DRAFT, reason=record["reason"]
            )
        # 考官不可用（没 Key/被叫停）：不开考，草稿保持待考——
        # 与判官断线「排队、不降级放行」的老规矩一致。
        outage = _executor_outage(self._exam_executor)
        if outage:
            record["status"] = STATUS_DRAFT
            record["reason"] = f"考官不可用（{outage}），草稿保持待考，未跑题。"
            records[name] = record
            self._save_records(records)
            return GenerationResult(
                name=name, status=STATUS_DRAFT, reason=record["reason"]
            )
        report = _evals.run_skill_evals(
            draft_dir,
            self._exam_executor,
            archive_dir=self._eval_archive,
            exam=exam,
        )
        # 考官中途断线：本轮成绩作废（成绩单留档备查，但队列
        # 记录不认），草稿保持待考，下一批再考。
        outage = _executor_outage(self._exam_executor, consume=True)
        if outage:
            record["status"] = STATUS_DRAFT
            record["reason"] = (
                f"考官中途不可用（{outage}），本轮成绩作废，草稿保持待考。"
            )
            records[name] = record
            self._save_records(records)
            return GenerationResult(
                name=name, status=STATUS_DRAFT, reason=record["reason"]
            )
        exam_summary = {
            "passed": report["passed"],
            "total": report["total"],
            "all_passed": report["all_passed"],
            "ran_at": report["ran_at"],
        }
        record["exam"] = exam_summary
        if report["all_passed"]:
            readiness = _evals.check_promotion_readiness(
                draft_dir, archive_dir=self._eval_archive
            )
            if readiness["ok"]:
                record["status"] = STATUS_PENDING
                record["reason"] = "考题全过，已进待转正队列，等人工点头。"
            else:  # 成绩单刚落盘理论上必过；不过就如实记，不许硬塞队列
                record["status"] = STATUS_EXAM_FAILED
                record["reason"] = f"考题全过但转正复核没过：{readiness['reason']}"
        else:
            record["status"] = STATUS_EXAM_FAILED
            record["reason"] = (
                f"考题没全过（{report['passed']}/{report['total']}），不进队列。"
            )
        records[name] = record
        self._save_records(records)
        return GenerationResult(
            name=name,
            status=record["status"],
            reason=record["reason"],
            exam=exam_summary,
        )

    def generate_all(self, signals) -> list[GenerationResult]:
        """一批信号逐份生成，单份失败不带崩整批。"""
        return [self.generate(signal) for signal in signals]

    # ---------- 存量草稿补考（考题执行器接线后给待考草稿开考） ----------

    def examine_draft(self, name) -> GenerationResult:
        """给一份从没真正考过的存量草稿补一场考试。

        适用对象：状态 draft/exam_failed 且没有真实成绩单的草稿
        （执行器没配时落区待考的、考官不可用时成绩作废的）。
        流程与 generate 的考试段同口径：没执行器/考官不可用 →
        保持待考；没考题文件 → 工具流程类按步骤合成固定考题、
        经安全壳受控落盘（合成不出就不许假考、保持待考）；
        跑题判分存档 → 全过且转正复核过才进待转正队列，人工
        点头环节一字不动。
        """
        records = self._load_records()
        record = records.get(name)
        if record is None:
            return GenerationResult(
                name=name, status="rejected",
                reason=f"没有这份草稿的生成记录：{name!r}",
            )
        status = record.get("status")
        if status not in (STATUS_DRAFT, STATUS_EXAM_FAILED):
            return GenerationResult(
                name=name, status=status or "unknown",
                reason=f"当前状态 {status}，不在待考之列，不重复考。",
            )
        if record.get("exam") is not None:
            return GenerationResult(
                name=name, status=status,
                reason="已有真实成绩单，不重复考（内容变了走再生成路径）。",
                exam=record["exam"],
            )
        draft_dir = self.drafts_root / name
        if not (draft_dir / "SKILL.md").is_file():
            return GenerationResult(
                name=name, status=STATUS_DRAFT,
                reason=f"草稿目录里没有 SKILL.md：{draft_dir}",
            )
        if self._exam_executor is None:
            return GenerationResult(
                name=name, status=STATUS_DRAFT,
                reason="未配置考题执行器，草稿保持待考。",
            )
        outage = _executor_outage(self._exam_executor)
        if outage:
            return GenerationResult(
                name=name, status=STATUS_DRAFT,
                reason=f"考官不可用（{outage}），草稿保持待考，未跑题。",
            )
        # 没考题文件：工具流程类按步骤合成固定考题，经安全壳
        # 落盘（快照/审计/通知齐全）；合成不出就不许假考。
        if not (draft_dir / "evals.json").is_file():
            skill_text = (draft_dir / "SKILL.md").read_text(encoding="utf-8")
            exam = _exam_executor.synthesize_tool_exam(skill_text, name)
            if exam is None:
                self._update_record(
                    records, name,
                    reason=(
                        "提炼不出预设考题（步骤里解析不出工具调用），"
                        "不许假考，草稿保持待考。"
                    ),
                )
                return GenerationResult(
                    name=name, status=STATUS_DRAFT,
                    reason=records[name]["reason"],
                )
            try:
                self._shell.apply_change(
                    name,
                    {"evals.json": json.dumps(
                        exam, ensure_ascii=False, indent=2)},
                    actor=EXAM_ACTOR,
                    reason="考题执行器接线：按技能步骤合成固定考题",
                )
            except Exception as exc:  # noqa: BLE001 - 落盘失败保持待考、如实报
                return GenerationResult(
                    name=name, status=STATUS_DRAFT,
                    reason=f"考题落盘失败（{exc}），草稿保持待考。",
                )
        report = _evals.run_skill_evals(
            draft_dir,
            self._exam_executor,
            archive_dir=self._eval_archive,
        )
        outage = _executor_outage(self._exam_executor, consume=True)
        if outage:
            self._update_record(
                records, name,
                reason=(
                    f"考官中途不可用（{outage}），本轮成绩作废，"
                    "草稿保持待考。"
                ),
            )
            return GenerationResult(
                name=name, status=STATUS_DRAFT,
                reason=records[name]["reason"],
            )
        exam_summary = {
            "passed": report["passed"],
            "total": report["total"],
            "all_passed": report["all_passed"],
            "ran_at": report["ran_at"],
        }
        if report["all_passed"]:
            readiness = _evals.check_promotion_readiness(
                draft_dir, archive_dir=self._eval_archive
            )
            if readiness["ok"]:
                new_status = STATUS_PENDING
                reason = "考题全过，已进待转正队列，等人工点头。"
            else:
                new_status = STATUS_EXAM_FAILED
                reason = f"考题全过但转正复核没过：{readiness['reason']}"
        else:
            new_status = STATUS_EXAM_FAILED
            reason = (
                f"考题没全过（{report['passed']}/{report['total']}），不进队列。"
            )
        self._update_record(
            records, name, status=new_status, reason=reason,
            exam=exam_summary,
        )
        return GenerationResult(
            name=name, status=new_status, reason=reason, exam=exam_summary,
        )

    def examine_pending_drafts(self) -> list[GenerationResult]:
        """给全部「从没真正考过」的存量草稿逐份补考。

        只挑状态 draft/exam_failed 且没有真实成绩单（exam 为空）
        的：真考过没过的已有成绩单，不重复烧钱重考（内容变了
        走 generate 的再生成路径）；考官不可用时成绩作废的那批
        成绩单不进记录（exam 仍为空），下一批自动再来。
        """
        records = self._load_records()
        results = []
        for name in sorted(records):
            record = records[name]
            if record.get("status") not in (STATUS_DRAFT, STATUS_EXAM_FAILED):
                continue
            if record.get("exam") is not None:
                continue
            results.append(self.examine_draft(name))
        return results

    def _update_record(self, records, name, **fields):
        """更新一条生成记录并落盘（字段没变就不写，免得天天刷
        updated_at 制造假变动）。"""
        record = records[name]
        changed = any(record.get(key) != value for key, value in fields.items())
        if not changed:
            return
        record.update(fields)
        record["updated_at"] = _now_iso()
        records[name] = record
        self._save_records(records)

    # ---------- 查询 ----------

    def list_drafts(self) -> list[dict]:
        """草稿区全量：注册表索引 × 生成记录合并，按名排序。

        索引里有、记录里没有的（壳外放进来的）标 status=unknown，
        不许假装是生成器产物。
        """
        registry = SkillRegistry()
        entries = registry.discover(self.drafts_root)
        records = self._load_records()
        drafts = []
        for entry in entries:
            record = records.get(entry.name) or {}
            drafts.append(
                {
                    "name": entry.name,
                    "description": entry.description,
                    "status": record.get("status", "unknown"),
                    "exam": record.get("exam"),
                    "signature": record.get("signature"),
                    "source_ids": record.get("source_ids", []),
                }
            )
        return drafts

    def pending_approvals(self) -> list[dict]:
        """待转正队列：只列 status=pending_approval 的记录。"""
        records = self._load_records()
        return [
            records[name]
            for name in sorted(records)
            if records[name].get("status") == STATUS_PENDING
        ]

    def status(self) -> dict:
        """生成器状态总览（管理命令/冒烟用）：各状态计数与名单。"""
        records = self._load_records()
        by_status: dict[str, list[str]] = {}
        for name in sorted(records):
            by_status.setdefault(records[name].get("status", "unknown"), []).append(name)
        return {
            "drafts_root": str(self.drafts_root),
            "total": len(records),
            "by_status": by_status,
            "pending_approval": by_status.get(STATUS_PENDING, []),
        }

    # ---------- 人工决定（显式入口，生成链永不调用） ----------

    def _require_pending(self, name, approver):
        if not isinstance(approver, str) or not approver.strip():
            raise AutogenError(
                "转正/打回必须带人工身份（approver）：自动转正未授权，"
                "没有点头人一律不动队列。"
            )
        records = self._load_records()
        record = records.get(name)
        if record is None:
            raise AutogenError(f"没有这份草稿的生成记录：{name!r}")
        if record.get("status") != STATUS_PENDING:
            raise AutogenError(
                f"技能 {name} 不在待转正队列里（当前状态 "
                f"{record.get('status')}），不能批也不能打回。"
            )
        return records, record

    def approve(self, name, *, approver, live_root) -> dict:
        """人工点头转正：复核考题成绩仍有效后，把草稿写进正式区。

        复核走 evals.check_promotion_readiness——点头前草稿又被
        改过、成绩单过期，这里直接拒，不许拿旧成绩单批新内容。
        正式区落盘同样经安全壳（新技能落盘+snapshot 入册，已有
        技能走 apply_change）；正式区受保护的技能名在这里也拒。
        返回落盘结果摘要。
        """
        records, record = self._require_pending(name, approver)
        draft_dir = self.drafts_root / name
        readiness = _evals.check_promotion_readiness(
            draft_dir, archive_dir=self._eval_archive
        )
        if not readiness["ok"]:
            raise AutogenError(f"转正复核没过，拒绝批准：{readiness['reason']}")
        live_root = Path(live_root)
        live_root.mkdir(parents=True, exist_ok=True)
        live_shell = SkillSafetyShell(
            live_root, protected_names=self._protected_names
        )
        if live_shell.is_protected(name):
            raise AutogenError(
                f"技能 {name} 在正式区受保护，生成器产物不许覆盖，拒绝批准。"
            )
        files = {}
        for item in sorted(draft_dir.rglob("*")):
            if item.is_file() and "__pycache__" not in item.parts:
                files[item.relative_to(draft_dir).as_posix()] = item.read_text(
                    encoding="utf-8"
                )
        target_dir = live_root / name
        try:
            if (target_dir / "SKILL.md").is_file():
                result = live_shell.apply_change(
                    name,
                    files,
                    actor=approver,
                    reason=f"技能生成器草稿人工点头转正（批准人 {approver}）",
                )
                changed = result.changed
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                for rel, content in files.items():
                    target_file = target_dir / rel
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    target_file.write_text(content, encoding="utf-8")
                live_shell.snapshot(
                    name,
                    actor=approver,
                    reason=f"技能生成器草稿人工点头转正入册（批准人 {approver}）",
                )
                changed = True
        except ProtectedSkillError as exc:
            raise AutogenError(f"被正式区安全壳保护名单拦下：{exc}") from exc
        record["status"] = STATUS_APPROVED
        record["decided_by"] = approver
        record["decided_at"] = _now_iso()
        record["live_root"] = str(live_root)
        records[name] = record
        self._save_records(records)
        return {
            "name": name,
            "status": STATUS_APPROVED,
            "approver": approver,
            "live_dir": str(target_dir),
            "changed": changed,
        }

    def reject(self, name, *, approver, reason="") -> dict:
        """人工打回：队列里标 rejected，草稿文件留在草稿区备查，
        不删、不自动改——修不修、怎么修是后面的事。"""
        records, record = self._require_pending(name, approver)
        record["status"] = STATUS_REJECTED
        record["decided_by"] = approver
        record["decided_at"] = _now_iso()
        record["decision_reason"] = reason
        records[name] = record
        self._save_records(records)
        return {"name": name, "status": STATUS_REJECTED, "approver": approver}


def default_drafts_root() -> Path:
    """草稿区默认位置：仓库根下 skill_drafts/（与 bundled_skills 并列）。"""
    return Path(__file__).resolve().parent.parent / "skill_drafts"
