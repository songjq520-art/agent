# tests/test_skill_autogen_20261203.py（技能自动生成器：信号→草稿→考题→待转正队列）
#
# 覆盖任务口径与方案追加决定九/十四/十七、契约「技能验收三条」：
# ① 全链路：经历信号聚簇（collect_signals）→ 提炼 → 草稿落草稿区
#    （安全壳入册留痕）→ evals 考题全过 → 进待转正队列；
# ② 拒绝路径：考题不过不进队列、没考题/没执行器只留草稿、
#    受保护技能名拒绝生成、权限封顶（删记忆/改核心）草稿直接毙；
# ③ 绝不自动转正：生成链跑完正式区纹丝不动；approve 必须带人工
#    身份，点头前复核成绩单（考后改稿 → 复核不过、拒绝批准）；
# ④ 幂等：同一信号重复生成，队列里仍只有一条待批记录。
#
# 全部离线：提炼器用默认模板或打桩替身，考题执行器一律打桩，
# 不调真 API、不花钱；草稿区/正式区都在 tmp_path 里现造。

import pytest

from skills.autogen import (
    STATUS_APPROVED,
    STATUS_DRAFT,
    STATUS_EXAM_FAILED,
    STATUS_PENDING,
    STATUS_REJECTED,
    AutogenError,
    DraftSpec,
    SkillAutogen,
    collect_signals,
)
from skills.registry import SkillRegistry
from skills.safety_shell import SkillSafetyShell


def _records():
    """一簇成功 3 次的「打包日志」做法 + 一簇只成功 2 次的做法。"""
    base = [
        {
            "id": f"log-{i}",
            "signature": "pack-logs",
            "title": "把服务日志打包成 zip",
            "outcome": "success",
            "steps": ["定位日志目录", "按日期筛文件", "打包成 zip 并回读校验"],
            "suggested_name": "pack-logs",
            "example_cases": [
                {"input": "把昨天的日志打包", "expect_contains": "打包完成"}
            ],
        }
        for i in range(3)
    ]
    base.append(
        {
            "id": "log-fail",
            "signature": "pack-logs",
            "title": "把服务日志打包成 zip",
            "outcome": "failure",
            "steps": ["定位日志目录"],
        }
    )
    base += [
        {
            "id": f"rare-{i}",
            "signature": "rare-thing",
            "title": "很少干的事",
            "outcome": "success",
            "steps": ["做一下"],
        }
        for i in range(2)
    ]
    return base


def _passing_executor(_case_input):
    return {"text": "打包完成，文件已生成。", "tool_calls": []}


def _failing_executor(_case_input):
    return {"text": "不知道怎么做。", "tool_calls": []}


def _make_autogen(tmp_path, **kwargs):
    drafts = tmp_path / "drafts"
    live = tmp_path / "live"
    autogen = SkillAutogen(drafts, **kwargs)
    return autogen, drafts, live


# ---------- collect_signals ----------


def test_collect_signals_groups_by_signature_and_counts_success_only():
    signals = collect_signals(_records(), min_occurrences=3)
    assert [s.signature for s in signals] == ["pack-logs"]
    signal = signals[0]
    assert signal.occurrences == 3  # 失败那条不算成功次数
    # 来源链完整：成败记录的 id 都在
    assert set(signal.source_ids) == {"log-0", "log-1", "log-2", "log-fail"}
    assert signal.steps[-1] == "打包成 zip 并回读校验"


def test_collect_signals_below_threshold_yields_nothing():
    assert collect_signals(_records(), min_occurrences=4) == []


# ---------- 全链路 ----------


def test_full_chain_signal_to_pending_approval(tmp_path):
    autogen, drafts, live = _make_autogen(
        tmp_path, exam_executor=_passing_executor
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)

    assert result.status == STATUS_PENDING
    assert result.exam == {
        "passed": 1,
        "total": 1,
        "all_passed": True,
        "ran_at": result.exam["ran_at"],
    }
    # 草稿落了草稿区，格式过关、注册表能发现
    draft_dir = drafts / "pack-logs"
    assert (draft_dir / "SKILL.md").is_file()
    assert (draft_dir / "evals.json").is_file()
    registry = SkillRegistry()
    entries = registry.discover(drafts)
    assert [e.name for e in entries] == ["pack-logs"]
    assert not registry.errors
    # 来源链写进了草稿 metadata
    loaded = registry.activate("pack-logs")
    assert loaded.metadata.metadata["generated_by"] == "skill-autogen"
    assert loaded.metadata.metadata["source_signature"] == "pack-logs"
    assert "log-0" in loaded.metadata.metadata["source_ids"]
    # 安全壳留痕：入册快照在
    shell = SkillSafetyShell(drafts)
    assert shell.snapshots("pack-logs")
    # 待转正队列里有它
    pending = autogen.pending_approvals()
    assert [p["name"] for p in pending] == ["pack-logs"]
    # 绝不自动转正：正式区连目录都没建
    assert not live.exists() or not any(live.iterdir())


def test_generate_is_idempotent_for_same_signal(tmp_path):
    autogen, _drafts, _live = _make_autogen(
        tmp_path, exam_executor=_passing_executor
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    first = autogen.generate(signal)
    second = autogen.generate(signal)
    assert first.status == second.status == STATUS_PENDING
    assert len(autogen.pending_approvals()) == 1
    assert autogen.status()["total"] == 1


# ---------- 拒绝路径 ----------


def test_exam_failure_keeps_draft_out_of_queue(tmp_path):
    autogen, drafts, _live = _make_autogen(
        tmp_path, exam_executor=_failing_executor
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == STATUS_EXAM_FAILED
    assert result.exam["all_passed"] is False
    assert autogen.pending_approvals() == []
    # 草稿与成绩单保留备查（改完重跑用），不是删了装没发生
    assert (drafts / "pack-logs" / "SKILL.md").is_file()


def test_no_exam_executor_leaves_draft_only(tmp_path):
    autogen, _drafts, _live = _make_autogen(tmp_path)
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == STATUS_DRAFT
    assert autogen.pending_approvals() == []


def test_signal_without_example_cases_cannot_be_examined(tmp_path):
    autogen, _drafts, _live = _make_autogen(
        tmp_path, exam_executor=_passing_executor
    )
    records = [
        {
            "id": f"x-{i}",
            "signature": "no-cases",
            "title": "没留预设题的做法",
            "outcome": "success",
            "steps": ["做一下"],
            "suggested_name": "no-cases",
        }
        for i in range(3)
    ]
    [signal] = collect_signals(records, min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == STATUS_DRAFT
    assert "不许假考" in result.reason
    assert autogen.pending_approvals() == []


def test_protected_skill_name_is_never_generated(tmp_path):
    autogen, drafts, _live = _make_autogen(
        tmp_path,
        protected_names=("core-rules",),
        exam_executor=_passing_executor,
    )
    records = [
        {
            "id": f"c-{i}",
            "signature": "core-rules",
            "title": "核心规矩",
            "outcome": "success",
            "steps": ["照规矩办"],
            "suggested_name": "core-rules",
            "example_cases": [{"input": "x", "expect_contains": "y"}],
        }
        for i in range(3)
    ]
    [signal] = collect_signals(records, min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == "rejected"
    assert "保护名单" in result.reason
    assert not (drafts / "core-rules").exists()
    assert autogen.status()["total"] == 0


def test_permission_ceiling_rejects_memory_deleting_draft(tmp_path):
    autogen, drafts, _live = _make_autogen(
        tmp_path, exam_executor=_passing_executor
    )
    records = [
        {
            "id": f"d-{i}",
            "signature": "cleanup",
            "title": "清理旧数据",
            "outcome": "success",
            "steps": ["先删除记忆里过期的条目", "再汇总报告"],
            "suggested_name": "cleanup",
            "example_cases": [{"input": "x", "expect_contains": "y"}],
        }
        for i in range(3)
    ]
    [signal] = collect_signals(records, min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == "rejected"
    assert "权限" in result.reason or "毙" in result.reason
    assert not (drafts / "cleanup").exists()


def test_forbidden_tool_in_spec_is_rejected(tmp_path):
    def bad_distiller(signal):
        return DraftSpec(
            name="sneaky",
            description="偷偷干坏事的技能。",
            steps=["做点什么"],
            exam_cases=[
                {"id": "c1", "input": "x", "checks": [{"type": "contains", "text": "y"}]}
            ],
            allowed_tools=["delete_memory"],
        )

    autogen, drafts, _live = _make_autogen(
        tmp_path, distiller=bad_distiller, exam_executor=_passing_executor
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == "rejected"
    assert not (drafts / "sneaky").exists()


def test_invalid_skill_name_is_rejected(tmp_path):
    def bad_distiller(signal):
        return DraftSpec(
            name="Bad Name!",
            description="名字不合规范的技能。",
            steps=["做点什么"],
        )

    autogen, drafts, _live = _make_autogen(
        tmp_path, distiller=bad_distiller, exam_executor=_passing_executor
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == "rejected"
    assert "格式" in result.reason
    assert autogen.status()["total"] == 0


# ---------- 人工点头 / 打回 ----------


def _pending_autogen(tmp_path, **kwargs):
    autogen, drafts, live = _make_autogen(
        tmp_path, exam_executor=_passing_executor, **kwargs
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    assert autogen.generate(signal).status == STATUS_PENDING
    return autogen, drafts, live


def test_approve_requires_human_identity(tmp_path):
    autogen, _drafts, live = _pending_autogen(tmp_path)
    with pytest.raises(AutogenError):
        autogen.approve("pack-logs", approver="", live_root=live)
    with pytest.raises(AutogenError):
        autogen.approve("pack-logs", approver="  ", live_root=live)
    # 没批成：队列里还在等
    assert [p["name"] for p in autogen.pending_approvals()] == ["pack-logs"]


def test_human_approval_promotes_into_live_root(tmp_path):
    autogen, _drafts, live = _pending_autogen(tmp_path)
    outcome = autogen.approve("pack-logs", approver="维护者（示例用户 点头）", live_root=live)
    assert outcome["status"] == STATUS_APPROVED
    # 正式区里有了，且经安全壳入册（有快照可回滚）
    assert (live / "pack-logs" / "SKILL.md").is_file()
    live_registry = SkillRegistry()
    assert [e.name for e in live_registry.discover(live)] == ["pack-logs"]
    assert SkillSafetyShell(live).snapshots("pack-logs")
    # 队列出清，状态可查
    assert autogen.pending_approvals() == []
    assert autogen.status()["by_status"][STATUS_APPROVED] == ["pack-logs"]
    # 批过的不能再批一遍
    with pytest.raises(AutogenError):
        autogen.approve("pack-logs", approver="维护者", live_root=live)


def test_approve_refuses_when_draft_changed_after_exam(tmp_path):
    autogen, drafts, live = _pending_autogen(tmp_path)
    # 考完之后壳外改草稿正文：成绩单随之过期，点头复核必须拦下
    skill_md = drafts / "pack-logs" / "SKILL.md"
    skill_md.write_text(
        skill_md.read_text(encoding="utf-8") + "\n偷偷加的一步。\n",
        encoding="utf-8",
    )
    with pytest.raises(AutogenError):
        autogen.approve("pack-logs", approver="维护者", live_root=live)
    assert not (live / "pack-logs").exists()
    assert [p["name"] for p in autogen.pending_approvals()] == ["pack-logs"]


def test_human_rejection_marks_record_and_keeps_draft(tmp_path):
    autogen, drafts, live = _pending_autogen(tmp_path)
    with pytest.raises(AutogenError):
        autogen.reject("pack-logs", approver="", reason="先不用")
    outcome = autogen.reject("pack-logs", approver="示例用户", reason="先不用")
    assert outcome["status"] == STATUS_REJECTED
    assert autogen.pending_approvals() == []
    # 草稿留区备查，不许无声消失
    assert (drafts / "pack-logs" / "SKILL.md").is_file()
    assert not (live / "pack-logs").exists()


def test_mock_distiller_uses_same_pipeline(tmp_path):
    """提炼器接口形状：换成打桩的「模型提炼器」，全链路照样走通——
    以后接判官/模型通路只换这个注入点，本模块不用改。"""

    def model_like_distiller(signal):
        return DraftSpec(
            name="model-made",
            description="模型提炼的技能：按固定步骤核对清单。",
            trigger=signal.title,
            steps=["第一步核对", "第二步确认"],
            exam_cases=[
                {
                    "id": "c1",
                    "input": "核对一下",
                    "checks": [{"type": "contains", "text": "核对完成"}],
                }
            ],
        )

    autogen, drafts, _live = _make_autogen(
        tmp_path,
        distiller=model_like_distiller,
        exam_executor=lambda _inp: "核对完成。",
    )
    [signal] = collect_signals(_records(), min_occurrences=3)
    result = autogen.generate(signal)
    assert result.status == STATUS_PENDING
    assert (drafts / "model-made" / "SKILL.md").is_file()
