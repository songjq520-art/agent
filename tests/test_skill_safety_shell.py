# tests/test_skill_safety_shell.py（技能自改安全壳：快照/回滚/留痕/通知/保护名单）
# 全部离线：技能包与历史仓库都在 tmp_path 里现造，git 只操作本地临时仓库，
# 不联网、不调模型、不产生费用。对应方案追加决定十七的壳四件。

import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from skills.registry import SkillRegistry
from skills.safety_shell import (
    ProtectedSkillError,
    SkillSafetyError,
    SkillSafetyShell,
)

FIXED_NOW = datetime(2026, 12, 1, 10, 30, 0, tzinfo=timezone(timedelta(hours=8)))

SKILL_MD_V1 = """---
name: pdf-tools
description: 处理 PDF 文件：合并、拆分、提取文字。用户提到 PDF 时使用。
---

# PDF 工具

第一步：先确认合并还是拆分。
"""

SKILL_MD_V2 = """---
name: pdf-tools
description: 处理 PDF 文件：合并、拆分、提取文字。用户提到 PDF 时使用。
---

# PDF 工具

第一步：先确认合并还是拆分。
第二步：改完以后回读校验页数。
"""

PROTECTED_SKILL_MD = """---
name: core-rules
description: 核心规矩技能，永不自改。
metadata:
  protected: "true"
---

# 核心规矩
"""


def make_skill(root, dir_name, content, extra_files=None):
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    for rel, text in (extra_files or {}).items():
        target = skill_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return skill_dir


def make_shell(root, **kwargs):
    kwargs.setdefault("now_fn", lambda: FIXED_NOW)
    return SkillSafetyShell(root, **kwargs)


@pytest.fixture()
def root(tmp_path):
    make_skill(
        tmp_path,
        "pdf-tools",
        SKILL_MD_V1,
        extra_files={"scripts/run.py": "print('v1')\n", "references/notes.md": "备注 v1\n"},
    )
    return tmp_path


# ---------- ① 快照：改前备份、有变化才提交 ----------


def test_snapshot_creates_first_commit(root):
    shell = make_shell(root)
    result = shell.snapshot("pdf-tools", reason="首次备份")
    assert result.changed is True
    assert result.after_commit
    assert shell.snapshots("pdf-tools") == [result.after_commit]


def test_snapshot_without_changes_makes_no_new_commit(root):
    shell = make_shell(root)
    first = shell.snapshot("pdf-tools")
    second = shell.snapshot("pdf-tools")
    assert second.changed is False
    assert second.after_commit is None
    assert shell.snapshots("pdf-tools") == [first.after_commit]


def test_snapshot_after_external_edit_does_not_absorb_drift(root):
    # 契约变更（补修轮 F2）：旧行为是「漂移后快照再拍一个提交、静默
    # 吸收壳外改动」；新契约是快照永不推进认可基线——已有基线且
    # 现行内容漂移时，快照直接拒绝，detect 照样报得出来，只有
    # adopt 能认账。原 test_snapshot_after_edit_creates_second_commit
    # 编码的正是旧行为，已按新契约改写为本条。
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    (root / "pdf-tools" / "scripts" / "run.py").write_text("print('v2')\n", encoding="utf-8")
    with pytest.raises(SkillSafetyError):
        shell.snapshot("pdf-tools")
    assert len(shell.snapshots("pdf-tools")) == 1  # 没借快照之名落新基线
    assert shell.detect_external_changes() == {"pdf-tools": ["scripts/run.py"]}
    # 认账之后基线推进，快照恢复正常（无变化即静默）
    shell.adopt_external_changes("pdf-tools", actor="boos")
    assert shell.snapshot("pdf-tools").changed is False


def test_snapshot_missing_skill_raises(root):
    shell = make_shell(root)
    with pytest.raises(SkillSafetyError):
        shell.snapshot("no-such-skill")


def test_snapshot_ignores_pycache(root):
    skill_dir = root / "pdf-tools"
    cache = skill_dir / "__pycache__"
    cache.mkdir()
    (cache / "run.cpython-312.pyc").write_bytes(b"\x00\x01")
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    (cache / "run.cpython-312.pyc").write_bytes(b"\x02\x03")
    result = shell.snapshot("pdf-tools")
    assert result.changed is False  # 只有缓存变了，不算技能内容变化


# ---------- ③+② 自改：真改才提交、留痕、产一行通知 ----------


def test_apply_change_writes_commits_audits_and_notifies(root):
    shell = make_shell(root)
    result = shell.apply_change(
        "pdf-tools",
        {"SKILL.md": SKILL_MD_V2},
        actor="self-review",
        reason="复盘后补一步校验",
    )
    assert result.changed is True
    assert result.before_commit and result.after_commit
    assert result.before_commit != result.after_commit
    assert result.files == ["SKILL.md"]
    # 通知恰好一行，点名技能与日期
    assert result.notification is not None
    assert "\n" not in result.notification
    assert "pdf-tools" in result.notification
    assert "2026-12-01" in result.notification
    # 落盘内容已变
    assert "第二步" in (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8")
    # 留痕一条，字段齐全
    trail = shell.audit_trail("pdf-tools")
    assert len(trail) == 1
    record = trail[0]
    assert record.action == "change"
    assert record.date == "2026-12-01"
    assert record.actor == "self-review"
    assert record.reason == "复盘后补一步校验"
    assert record.files == ["SKILL.md"]
    assert record.before_commit == result.before_commit
    assert record.after_commit == result.after_commit


def test_apply_change_add_and_delete_files(root):
    shell = make_shell(root)
    result = shell.apply_change(
        "pdf-tools",
        {"scripts/run.py": None, "scripts/new.py": "print('new')\n"},
        actor="self-review",
    )
    assert result.changed is True
    assert result.files == ["scripts/new.py", "scripts/run.py"]
    assert not (root / "pdf-tools" / "scripts" / "run.py").exists()
    assert (root / "pdf-tools" / "scripts" / "new.py").read_text(encoding="utf-8") == "print('new')\n"


def test_apply_change_noop_is_silent(root):
    shell = make_shell(root)
    result = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V1}, actor="self-review"
    )
    assert result.changed is False
    assert result.notification is None
    assert shell.snapshots("pdf-tools") == []  # 没提交
    assert shell.audit_trail("pdf-tools") == []  # 没留痕


def test_apply_change_empty_changes_is_silent(root):
    shell = make_shell(root)
    result = shell.apply_change("pdf-tools", {}, actor="self-review")
    assert result.changed is False
    assert result.notification is None


def test_apply_change_invalid_skill_md_rejected_before_writing(root):
    shell = make_shell(root)
    bad = "---\nname: pdf-tools\n---\n\n正文\n"  # 缺 description
    with pytest.raises(SkillSafetyError):
        shell.apply_change("pdf-tools", {"SKILL.md": bad}, actor="self-review")
    # 磁盘原样、没有提交、没有留痕
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1
    assert shell.snapshots("pdf-tools") == []
    assert shell.audit_trail("pdf-tools") == []


def test_apply_change_cannot_rename_skill(root):
    shell = make_shell(root)
    renamed = SKILL_MD_V2.replace("name: pdf-tools", "name: other-name")
    with pytest.raises(SkillSafetyError):
        shell.apply_change("pdf-tools", {"SKILL.md": renamed}, actor="self-review")
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1


def test_apply_change_cannot_delete_skill_md(root):
    shell = make_shell(root)
    with pytest.raises(SkillSafetyError):
        shell.apply_change("pdf-tools", {"SKILL.md": None}, actor="self-review")


def test_apply_change_path_traversal_rejected(root):
    shell = make_shell(root)
    with pytest.raises(SkillSafetyError):
        shell.apply_change(
            "pdf-tools", {"../evil.md": "x"}, actor="self-review"
        )
    with pytest.raises(SkillSafetyError):
        shell.apply_change(
            "pdf-tools", {"/abs/path.md": "x"}, actor="self-review"
        )
    assert not (root / "evil.md").exists()


def test_apply_change_missing_skill_raises(root):
    shell = make_shell(root)
    with pytest.raises(SkillSafetyError):
        shell.apply_change("ghost", {"SKILL.md": SKILL_MD_V1}, actor="self-review")


# ---------- ④ 保护名单：写路径硬拦、拦下留痕 ----------


def test_protected_by_configured_name_blocked_and_audited(root):
    shell = make_shell(root, protected_names={"pdf-tools"})
    assert shell.is_protected("pdf-tools") is True
    with pytest.raises(ProtectedSkillError):
        shell.apply_change(
            "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review", reason="试改"
        )
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1
    trail = shell.audit_trail("pdf-tools")
    assert len(trail) == 1
    assert trail[0].action == "blocked"


def test_protected_by_frontmatter_marker_blocked(root):
    make_skill(root, "core-rules", PROTECTED_SKILL_MD)
    shell = make_shell(root)  # 名单里没传 core-rules，靠自带标记拦
    assert shell.is_protected("core-rules") is True
    changed = PROTECTED_SKILL_MD.replace("核心规矩", "被改的规矩")
    with pytest.raises(ProtectedSkillError):
        shell.apply_change("core-rules", {"SKILL.md": changed}, actor="self-review")


def test_protected_skill_can_still_be_snapshotted(root):
    # 保护拦的是「改」，不是「备」：快照是只读备份，允许。
    shell = make_shell(root, protected_names={"pdf-tools"})
    result = shell.snapshot("pdf-tools")
    assert result.changed is True


def test_protected_rollback_blocked(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    guarded = make_shell(root, protected_names={"pdf-tools"})
    with pytest.raises(ProtectedSkillError):
        guarded.rollback("pdf-tools", actor="self-review")


# ---------- ① 回滚：恢复旧版、作为新提交落账 ----------


def test_rollback_restores_previous_version(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    result = shell.rollback("pdf-tools", actor="self-review", reason="改坏了，退回")
    assert result.changed is True
    assert result.notification is not None and "\n" not in result.notification
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1
    # 历史只追加：快照 + 改后 + 回滚，共 3 个提交
    assert len(shell.snapshots("pdf-tools")) == 3
    actions = [r.action for r in shell.audit_trail("pdf-tools")]
    assert actions == ["change", "rollback"]


def test_rollback_restores_deleted_and_removes_added_files(root):
    shell = make_shell(root)
    shell.apply_change(
        "pdf-tools",
        {"scripts/run.py": None, "scripts/new.py": "print('new')\n"},
        actor="self-review",
    )
    shell.rollback("pdf-tools", actor="self-review")
    assert (root / "pdf-tools" / "scripts" / "run.py").read_text(encoding="utf-8") == "print('v1')\n"
    assert not (root / "pdf-tools" / "scripts" / "new.py").exists()


def test_rollback_to_explicit_commit(root):
    shell = make_shell(root)
    first = shell.snapshot("pdf-tools")
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    result = shell.rollback("pdf-tools", actor="self-review", to_commit=first.after_commit)
    assert result.changed is True
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1


def test_rollback_without_previous_version_raises(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    with pytest.raises(SkillSafetyError):
        shell.rollback("pdf-tools", actor="self-review")


def test_rollback_to_explicit_change_commit(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    back = shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V1}, actor="self-review")
    # back.before_commit 是改回 V1 之前那一刻（V2 内容）的提交，
    # 显式回滚到它，应当真把内容变回 V2。
    result = shell.rollback(
        "pdf-tools", actor="self-review", to_commit=back.before_commit
    )
    assert result.changed is True
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V2


def test_rollback_to_same_content_commit_is_noop(root):
    shell = make_shell(root)
    snap = shell.snapshot("pdf-tools")  # V1 提交
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.rollback("pdf-tools", actor="self-review")  # 回到 V1（默认上一个版本）
    # 现状已是 V1，再显式回滚到 V1 的提交 → 无差异、静默
    result = shell.rollback("pdf-tools", actor="self-review", to_commit=snap.after_commit)
    assert result.changed is False
    assert result.notification is None


def test_rollback_unknown_commit_raises(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    with pytest.raises(SkillSafetyError):
        shell.rollback("pdf-tools", actor="self-review", to_commit="0" * 40)


# ---------- 留痕与衔接 ----------


def test_audit_trail_filters_by_skill(root):
    make_skill(root, "note-taker", SKILL_MD_V1.replace("pdf-tools", "note-taker"))
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="a")
    shell.apply_change(
        "note-taker",
        {"SKILL.md": SKILL_MD_V2.replace("pdf-tools", "note-taker")},
        actor="a",
    )
    assert len(shell.audit_trail()) == 2
    assert len(shell.audit_trail("pdf-tools")) == 1
    assert shell.audit_trail("note-taker")[0].skill == "note-taker"


def test_history_dir_not_discovered_as_skill(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    registry = SkillRegistry()
    entries = registry.discover(root)
    assert [e.name for e in entries] == ["pdf-tools"]


def test_registry_activate_sees_new_body_after_change(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    registry = SkillRegistry()
    registry.discover(root)
    loaded = registry.activate("pdf-tools")
    assert "第二步" in loaded.body


# ---------- 换行符规范形：CRLF / LF 同一段文字视为同一内容 ----------
# 十二跑在 Windows 上，技能文件落盘常是 CRLF；壳若逐字节比对，
# 会把「没改」误判成「改了」（假通知、假留痕）。以下用例一律用
# write_bytes 直接写 \r\n 字节造 CRLF，不靠平台文本模式，
# 保证 Linux 上也能复现 Windows 的场景。


def _crlf_bytes(text):
    return text.replace("\n", "\r\n").encode("utf-8")


def make_skill_bytes(root, dir_name, content_bytes, extra_bytes=None):
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_bytes(content_bytes)
    for rel, data in (extra_bytes or {}).items():
        target = skill_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return skill_dir


def test_crlf_on_disk_same_content_apply_change_is_noop(tmp_path):
    make_skill_bytes(tmp_path, "pdf-tools", _crlf_bytes(SKILL_MD_V1))
    shell = make_shell(tmp_path)
    result = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V1}, actor="self-review"
    )
    assert result.changed is False
    assert result.notification is None
    assert shell.snapshots("pdf-tools") == []  # 没提交
    assert shell.audit_trail("pdf-tools") == []  # 没留痕


def test_crlf_skill_real_change_writes_lf_and_rollback_restores(tmp_path):
    make_skill_bytes(tmp_path, "pdf-tools", _crlf_bytes(SKILL_MD_V1))
    shell = make_shell(tmp_path)
    changed = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
    )
    assert changed.changed is True
    # 真改落盘是 LF 规范形
    assert (tmp_path / "pdf-tools" / "SKILL.md").read_bytes() == SKILL_MD_V2.encode(
        "utf-8"
    )
    back = shell.rollback("pdf-tools", actor="self-review")
    assert back.changed is True
    # 回滚恢复的也是 LF 规范形，与原文逐字节一致
    assert (tmp_path / "pdf-tools" / "SKILL.md").read_bytes() == SKILL_MD_V1.encode(
        "utf-8"
    )


def test_crlf_extra_file_same_content_is_noop(tmp_path):
    # 资源文件（非 SKILL.md）同样按规范形比对
    make_skill_bytes(
        tmp_path,
        "pdf-tools",
        SKILL_MD_V1.encode("utf-8"),
        extra_bytes={"references/notes.md": "备注 v1\r\n第二行\r\n".encode("utf-8")},
    )
    shell = make_shell(tmp_path)
    result = shell.apply_change(
        "pdf-tools", {"references/notes.md": "备注 v1\n第二行\n"}, actor="self-review"
    )
    assert result.changed is False
    assert result.notification is None
    assert shell.audit_trail("pdf-tools") == []


# ---------- ⑤ 防绕行：壳外改动对账、硬闸与认账 ----------
# 壳管得住走壳的写入口，管不住有人绕开壳直接改磁盘文件。以下
# 用例都先用壳建立快照基线，再直接写磁盘（绕开壳）造壳外改动。


def _external_edit(root, rel, text):
    """绕开壳直接改技能文件（模拟壳外改动）。"""
    (root / "pdf-tools" / rel).write_text(text, encoding="utf-8")


def test_detect_external_change_flags_files_and_audits_once(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")  # 基线
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    found = shell.detect_external_changes()
    assert found == {"pdf-tools": ["scripts/run.py"]}
    records = [
        r for r in shell.audit_trail("pdf-tools") if r.action == "external_change"
    ]
    assert len(records) == 1
    assert records[0].files == ["scripts/run.py"]
    # 重复检测：同一批改动不重复留痕，返回值照样报得出来
    again = shell.detect_external_changes()
    assert again == {"pdf-tools": ["scripts/run.py"]}
    records = [
        r for r in shell.audit_trail("pdf-tools") if r.action == "external_change"
    ]
    assert len(records) == 1


def test_detect_external_change_clean_state_is_empty(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    assert shell.detect_external_changes() == {}
    assert [r for r in shell.audit_trail() if r.action == "external_change"] == []


def test_detect_external_change_added_and_deleted_files(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    (root / "pdf-tools" / "references" / "notes.md").unlink()
    _external_edit(root, "scripts/sneaky.py", "print('x')\n")
    found = shell.detect_external_changes("pdf-tools")
    assert found == {"pdf-tools": ["references/notes.md", "scripts/sneaky.py"]}


def test_detect_external_change_ignores_crlf_only_difference(root):
    # 对账走 LF 归一化口径：只把换行改成 CRLF 不算壳外改动
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    (root / "pdf-tools" / "SKILL.md").write_bytes(_crlf_bytes(SKILL_MD_V1))
    assert shell.detect_external_changes() == {}


def test_external_change_blocks_apply_change(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    commits_before = shell.snapshots("pdf-tools")
    with pytest.raises(SkillSafetyError) as excinfo:
        shell.apply_change(
            "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
        )
    assert "scripts/run.py" in str(excinfo.value)  # 错误信息带改动文件清单
    # 内容与账本都不动：磁盘还是壳外版本、没有新提交、没有 change 留痕
    assert (root / "pdf-tools" / "scripts" / "run.py").read_text(
        encoding="utf-8"
    ) == "print('hacked')\n"
    assert (root / "pdf-tools" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == SKILL_MD_V1
    assert shell.snapshots("pdf-tools") == commits_before
    assert [r for r in shell.audit_trail("pdf-tools") if r.action == "change"] == []


def test_external_change_blocks_rollback(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    with pytest.raises(SkillSafetyError):
        shell.rollback("pdf-tools", actor="self-review")
    assert "第二步" in (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8")


def test_adopt_external_changes_rebases_and_unblocks(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    result = shell.adopt_external_changes(
        "pdf-tools", actor="boos", reason="人工核对过，是我改的"
    )
    assert result.changed is True
    assert result.files == ["scripts/run.py"]
    adopt_records = [
        r for r in shell.audit_trail("pdf-tools") if r.action == "adopt_external"
    ]
    assert len(adopt_records) == 1
    assert adopt_records[0].actor == "boos"
    # 基线已更新到壳外状态：对账归零、再快照无变化
    assert shell.detect_external_changes() == {}
    assert shell.snapshot("pdf-tools").changed is False
    # 闸口放行：自改恢复正常，且没把认账的内容冲掉
    changed = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
    )
    assert changed.changed is True
    assert (root / "pdf-tools" / "scripts" / "run.py").read_text(
        encoding="utf-8"
    ) == "print('hacked')\n"


def test_adopt_without_external_changes_is_noop(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    result = shell.adopt_external_changes("pdf-tools", actor="boos")
    assert result.changed is False
    assert shell.audit_trail("pdf-tools") == []


def test_external_change_after_adopt_is_audited_again(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    _external_edit(root, "scripts/run.py", "print('one')\n")
    shell.detect_external_changes()
    shell.adopt_external_changes("pdf-tools", actor="boos")
    _external_edit(root, "scripts/run.py", "print('two')\n")
    found = shell.detect_external_changes()
    assert found == {"pdf-tools": ["scripts/run.py"]}
    records = [
        r for r in shell.audit_trail("pdf-tools") if r.action == "external_change"
    ]
    assert len(records) == 2  # 认账之后出现的新一批，要重新留痕


# ---------- ⑥ 通知待发箱：落盘、待确认、确认幂等、重启不丢 ----------


def test_change_notification_lands_in_outbox(root):
    shell = make_shell(root)
    result = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
    )
    pending = shell.pending_notifications()
    assert len(pending) == 1
    entry = pending[0]
    assert entry.skill == "pdf-tools"
    assert entry.action == "change"
    assert entry.notification == result.notification
    assert entry.date == "2026-12-01"


def test_rollback_notification_lands_in_outbox(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.rollback("pdf-tools", actor="self-review")
    pending = shell.pending_notifications()
    assert [e.action for e in pending] == ["change", "rollback"]


def test_noop_change_writes_no_notification(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V1}, actor="self-review")
    assert shell.pending_notifications() == []
    assert not shell.outbox_path.exists()  # 空改连待发箱文件都不建


def test_ack_notifications_marks_delivered_and_is_idempotent(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    entry = shell.pending_notifications()[0]
    assert shell.ack_notifications(entry.id) == 1
    assert shell.pending_notifications() == []
    assert shell.ack_notifications(entry.id) == 0  # 重复确认幂等
    # 新通知只剩新的一条待发；不传 id＝确认当前全部
    shell.rollback("pdf-tools", actor="self-review")
    pending = shell.pending_notifications()
    assert len(pending) == 1
    assert pending[0].action == "rollback"
    assert shell.ack_notifications() == 1
    assert shell.pending_notifications() == []


def test_outbox_survives_new_shell_instance(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    reopened = make_shell(root)  # 模拟重启：新开一个壳实例，状态全靠落盘
    pending = reopened.pending_notifications()
    assert len(pending) == 1
    assert reopened.ack_notifications(pending[0].id) == 1
    assert make_shell(root).pending_notifications() == []


def test_binary_file_bytes_never_normalized(tmp_path):
    # 二进制文件（UTF-8 解不开）按原始字节处理：内含 \r\n 字节也不能动
    blob = b"\x89PNG\r\n\x1a\n\x00\xff\xfe\r\n\x89"
    make_skill_bytes(
        tmp_path,
        "pdf-tools",
        SKILL_MD_V1.encode("utf-8"),
        extra_bytes={"assets/pic.bin": blob},
    )
    shell = make_shell(tmp_path)
    shell.snapshot("pdf-tools")
    again = shell.snapshot("pdf-tools")
    assert again.changed is False  # 二进制原样，不报假差异
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    # 整体落盘后二进制仍逐字节原样
    assert (tmp_path / "pdf-tools" / "assets" / "pic.bin").read_bytes() == blob


# ---------- 补修轮回归（贵妃 letter33 复查 F1–F11 的反向断言） ----------
# 每条对应报告第五节复验清单的一项：旧代码下这些断言应当失败，
# 修好后必须全过。


# F1：路径越界——反斜杠/盘符/绝对路径一律拒绝，且技能外不落任何文件
def test_f1_backslash_and_drive_paths_rejected_no_escape(root):
    shell = make_shell(root)
    for bad in (r"..\escape.txt", r"sub\evil.txt", r"C:\evil.txt", "/abs.txt", "a//b.txt"):
        with pytest.raises(SkillSafetyError):
            shell.apply_change("pdf-tools", {bad: "x"}, actor="self-review")
    assert not (root / "escape.txt").exists()
    assert not (root / "pdf-tools" / "sub").exists()
    assert shell.snapshots("pdf-tools") == []
    assert shell.audit_trail("pdf-tools") == []


def test_f1_skill_name_with_path_shapes_rejected(root):
    shell = make_shell(root)
    for bad_name in (r"..\evil", "a/b", r"a\b", "..", ".hidden"):
        with pytest.raises(SkillSafetyError):
            shell.snapshot(bad_name)
        with pytest.raises(SkillSafetyError):
            shell.apply_change(bad_name, {"SKILL.md": SKILL_MD_V1}, actor="x")


# F3：adopt 必须过保护闸——名单保护的技能认账被拦并留 blocked 痕
def test_f3_adopt_protected_by_name_blocked_and_audited(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    guarded = make_shell(root, protected_names={"pdf-tools"})
    with pytest.raises(ProtectedSkillError):
        guarded.adopt_external_changes("pdf-tools", actor="any")
    blocked = [r for r in guarded.audit_trail("pdf-tools") if r.action == "blocked"]
    assert len(blocked) == 1
    # 基线没被认账推进：对账照样报、写闸照样拦
    assert guarded.detect_external_changes() == {"pdf-tools": ["scripts/run.py"]}
    with pytest.raises(ProtectedSkillError):
        guarded.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="x")


def test_f3_adopt_frontmatter_protected_after_marker_removed_still_blocked(root):
    # 保护以基线判定：壳外把 frontmatter 的 protected 标记删掉，
    # 保护不失效，adopt 照样被拦
    make_skill(root, "core-rules", PROTECTED_SKILL_MD)
    shell = make_shell(root)
    shell.snapshot("core-rules")
    stripped = PROTECTED_SKILL_MD.replace('  protected: "true"\n', "")
    (root / "core-rules" / "SKILL.md").write_text(stripped, encoding="utf-8")
    assert shell.is_protected("core-rules") is True
    with pytest.raises(ProtectedSkillError):
        shell.adopt_external_changes("core-rules", actor="any")
    assert shell.detect_external_changes("core-rules") == {"core-rules": ["SKILL.md"]}


def test_f3_adopt_rejects_broken_skill_md(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    (root / "pdf-tools" / "SKILL.md").write_text(
        "---\nname: pdf-tools\n---\n\n正文\n", encoding="utf-8"
    )  # 缺 description，格式不合法
    with pytest.raises(SkillSafetyError):
        shell.adopt_external_changes("pdf-tools", actor="boos")
    # 没认账：对账照样报得出来
    assert shell.detect_external_changes() == {"pdf-tools": ["SKILL.md"]}


# F4：通知入箱失败后，改动已落盘——下个入口恢复补齐，不许永久缺失
def test_f4_failed_enqueue_recovers_notification_on_next_call(root):
    shell = make_shell(root)
    original = shell._enqueue_notification

    def boom(*args, **kwargs):
        raise OSError("模拟入箱崩溃")

    shell._enqueue_notification = boom
    with pytest.raises(OSError):
        shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    # 改动确实落盘了
    assert "第二步" in (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8")
    shell._enqueue_notification = original
    # 下个入口先恢复：通知补进待发箱、审计恰好一条 change
    pending = shell.pending_notifications()
    assert len(pending) == 1
    assert pending[0].action == "change"
    assert "pdf-tools" in pending[0].notification
    changes = [r for r in shell.audit_trail("pdf-tools") if r.action == "change"]
    assert len(changes) == 1
    # 重试同一改动是空改，且不重复产生通知
    retry = shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    assert retry.changed is False
    assert len(shell.pending_notifications()) == 1
    # 基线已随恢复推进：对账干净
    assert shell.detect_external_changes() == {}


# F5：outbox 尾行半行先隔离保全，下一条通知不被粘连吞掉
def test_f5_truncated_outbox_tail_does_not_swallow_next_notification(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    first = shell.pending_notifications()[0]
    assert shell.ack_notifications(first.id) == 1
    with shell.outbox_path.open("a", encoding="utf-8") as handle:
        handle.write('{"id":2,')  # 崩溃半行，无换行结尾
    shell.rollback("pdf-tools", actor="self-review")
    pending = shell.pending_notifications()
    assert len(pending) == 1
    assert pending[0].action == "rollback"
    # 坏行原文被保全到隔离文件，且留了审计
    assert '{"id":2,' in shell.quarantine_path.read_text(encoding="utf-8")
    assert any(r.action == "outbox_quarantine" for r in shell.audit_trail())


def test_f5_outbox_issues_reports_corrupt_lines(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    with shell.outbox_path.open("a", encoding="utf-8") as handle:
        handle.write("this is not json\n")
    assert shell.outbox_issues() == ["this is not json"]
    # 坏行不堵死正常待发读取
    assert len(shell.pending_notifications()) == 1


# F6：并发调用编号唯一、ack 不误吞
def test_f6_concurrent_changes_get_unique_notification_ids(root):
    make_skill(root, "note-taker", SKILL_MD_V1.replace("pdf-tools", "note-taker"))
    shell_a = make_shell(root)
    shell_b = make_shell(root)
    barrier = threading.Barrier(2)
    errors = []

    def work(shell, name, md):
        try:
            barrier.wait(timeout=10)
            shell.apply_change(name, {"SKILL.md": md}, actor="self-review")
        except Exception as exc:  # noqa: BLE001 - 收齐线程异常统一断言
            errors.append(exc)

    threads = [
        threading.Thread(target=work, args=(shell_a, "pdf-tools", SKILL_MD_V2)),
        threading.Thread(
            target=work,
            args=(shell_b, "note-taker", SKILL_MD_V2.replace("pdf-tools", "note-taker")),
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    pending = shell_a.pending_notifications()
    assert len(pending) == 2
    assert sorted(e.id for e in pending) == [1, 2]  # 编号唯一、不重复
    # 确认一条只确认一条，不误吞另一条
    assert shell_a.ack_notifications(1) == 1
    rest = shell_a.pending_notifications()
    assert len(rest) == 1 and rest[0].id == 2


# F7：整树路径冲突在落盘前拒绝，现行内容一字不动、无留痕
def test_f7_tree_conflict_rejected_before_writing(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"a.txt": "old"}, actor="self-review")
    commits_before = shell.snapshots("pdf-tools")
    with pytest.raises(SkillSafetyError):
        shell.apply_change(
            "pdf-tools",
            {"a.txt": "new", "a.txt/child": "x"},
            actor="self-review",
        )
    assert (root / "pdf-tools" / "a.txt").read_text(encoding="utf-8") == "old"
    assert shell.snapshots("pdf-tools") == commits_before
    assert len(shell.audit_trail("pdf-tools")) == 1  # 只有第一次成功的 change


# F8：中文文件名——快照后无假外改，回滚不漏文件
def test_f8_chinese_filename_no_false_drift_and_rollback_keeps_it(tmp_path):
    make_skill(
        tmp_path,
        "pdf-tools",
        SKILL_MD_V1,
        extra_files={"备注.md": "中文备注 v1\n"},
    )
    shell = make_shell(tmp_path)
    shell.snapshot("pdf-tools")
    assert shell.detect_external_changes() == {}  # 不许把中文名报成假外改
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    assert shell.detect_external_changes() == {}
    shell.rollback("pdf-tools", actor="self-review")
    assert (tmp_path / "pdf-tools" / "备注.md").read_text(encoding="utf-8") == "中文备注 v1\n"
    assert shell.detect_external_changes() == {}


# F9：含 NUL 的「可解码二进制」逐字节保全，不被 LF 归一化动字节
def test_f9_nul_binary_preserved_byte_for_byte(tmp_path):
    blob = b"\x00payload\r\n"
    make_skill_bytes(
        tmp_path,
        "pdf-tools",
        SKILL_MD_V1.encode("utf-8"),
        extra_bytes={"assets/asset.bin": blob},
    )
    shell = make_shell(tmp_path)
    shell.snapshot("pdf-tools")
    assert shell.snapshot("pdf-tools").changed is False
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    assert (tmp_path / "pdf-tools" / "assets" / "asset.bin").read_bytes() == blob
    assert shell.detect_external_changes() == {}


# F10：ack 水位损坏从严——超界/布尔水位一律不算数，全部重新待确认
def test_f10_ack_watermark_beyond_max_ignored(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.ack_path.write_text('{"acked_through": 999}', encoding="utf-8")
    pending = shell.pending_notifications()
    assert len(pending) == 1  # 坏水位没把现有通知吞掉
    shell.rollback("pdf-tools", actor="self-review")
    assert len(shell.pending_notifications()) == 2  # 也没预确认未来通知


def test_f10_ack_watermark_bool_ignored_and_evidence_kept(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.ack_path.write_text('{"acked_through": true}', encoding="utf-8")
    assert len(shell.pending_notifications()) == 1  # True 不许被 int() 成 1
    evidence = list(shell.history_dir.glob("notification_ack.corrupt-*.json"))
    assert len(evidence) == 1
    assert any(r.action == "ack_reset" for r in shell.audit_trail())


# F11：全量 detect 的技能全集来自 git 历史——镜像工作目录没了也漏不掉
def test_f11_detect_all_uses_git_history_not_mirror_workdir(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    shutil.rmtree(shell.repo_dir / "pdf-tools")  # 镜像工作目录被清掉
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    assert shell.detect_external_changes() == {"pdf-tools": ["scripts/run.py"]}


# ---------- 补修第二轮回归（贵妃第二轮复验 R2-F1–R2-F5 的反向断言） ----------
# 每条对应第二轮报告的一项：旧代码下这些断言应当失败，修好后必须全过。


# R2-F1：guard 通过后、落盘前混进来的壳外写——必须检出并拒绝，
# 壳什么都不动，基线不被洗，竞态内容不进构建
def test_r2f1_external_write_after_guard_blocks_apply_and_changes_nothing(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    original_guard = shell._guard_no_external_changes

    def guard_then_external_write(name):
        tree = original_guard(name)
        # 闸刚过就有人绕开壳直接改文件（复刻 P11 的注入点）
        (root / "pdf-tools" / "scripts" / "run.py").write_text(
            "print('EXTERNAL')\n", encoding="utf-8"
        )
        return tree

    shell._guard_no_external_changes = guard_then_external_write
    try:
        with pytest.raises(SkillSafetyError):
            shell.apply_change("pdf-tools", {"b.txt": "new"}, actor="self-review")
    finally:
        shell._guard_no_external_changes = original_guard
    # 壳什么都没动：新文件没落盘、SKILL.md 还是原样、没有新提交
    assert not (root / "pdf-tools" / "b.txt").exists()
    assert (root / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8") == SKILL_MD_V1
    assert len(shell.snapshots("pdf-tools")) == 1
    # 壳外写原样留在盘上（那是外写者的内容，壳不擅自覆盖），基线
    # 没被洗：对账照样报、留痕有 external_change、没有 change
    assert (root / "pdf-tools" / "scripts" / "run.py").read_text(
        encoding="utf-8"
    ) == "print('EXTERNAL')\n"
    assert shell.detect_external_changes() == {"pdf-tools": ["scripts/run.py"]}
    actions = [r.action for r in shell.audit_trail("pdf-tools")]
    assert "change" not in actions
    assert "external_change" in actions


# R2-F2：outbox 尾条完整有效、只缺换行——补换行不再抛 TypeError，
# 第二条通知正常入箱、跨实例读得全（旧代码此分支必抛错）
def test_r2f2_outbox_valid_tail_without_newline_repaired(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    data = shell.outbox_path.read_bytes()
    assert data.endswith(b"\n")
    shell.outbox_path.write_bytes(data[:-1])  # 剥掉尾部换行，JSON 保持完整
    result = shell.apply_change("pdf-tools", {"a.txt": "x"}, actor="self-review")
    assert result.changed is True
    assert [e.id for e in shell.pending_notifications()] == [1, 2]
    # 跨实例照样读得全：补发路径不再撞同一个错误
    assert [e.id for e in make_shell(root).pending_notifications()] == [1, 2]


# R2-F3（修尾）：operations.jsonl 尾行半行先隔离保全，新操作的
# prepared 记录不被粘连吞掉，恢复能把通知补齐
def test_r2f3_journal_partial_tail_quarantined_and_recovery_completes(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.ack_notifications()
    with shell.journal_path.open("ab") as handle:
        handle.write(b'{"op_id":"partial",')  # 崩溃半行，无换行结尾
    original = shell._enqueue_notification

    def boom(*args, **kwargs):
        raise OSError("模拟入箱崩溃")

    shell._enqueue_notification = boom
    with pytest.raises(OSError):
        shell.apply_change("pdf-tools", {"a.txt": "new"}, actor="self-review")
    shell._enqueue_notification = original
    # 半行原文进了隔离文件、留了审计，没把 prepared 粘住
    assert "partial" in shell.journal_quarantine_path.read_text(encoding="utf-8")
    assert any(r.action == "journal_quarantine" for r in shell.audit_trail())
    # 新实例恢复：通知补齐、对账干净、没有恢复问题
    reopened = make_shell(root)
    pending = reopened.pending_notifications()
    assert len(pending) == 1
    assert pending[0].action == "change"
    assert reopened.detect_external_changes() == {}
    assert reopened.recovery_issues() == []


# R2-F3（结构核对）：只有 op_id/state 的残缺意图不许当干净跳过，
# 显式标 suspect、留痕，recovery_issues 查得到
def test_r2f3_structurally_incomplete_operation_marked_suspect(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    with shell.journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"op_id": "deadbeefcafe", "state": "prepared"}\n')
    shell.pending_notifications()  # 任一持锁入口触发恢复
    issues = shell.recovery_issues()
    suspect = [i for i in issues if i["op_id"] == "deadbeefcafe"]
    assert len(suspect) == 1
    assert suspect[0]["kind"] == "suspect"
    assert any(
        r.action == "operation_suspect" and r.op_id == "deadbeefcafe"
        for r in shell.audit_trail()
    )
    # 正常待发不受牵连
    assert len(shell.pending_notifications()) == 1


# R2-F3（失败显式化）：恢复持续失败时不再静默——recovery_issues
# 报得出来、审计留痕且同因不刷屏；修好后恢复完成、清单清空
def test_r2f3_recovery_failure_is_visible_and_clears_after_repair(root):
    shell = make_shell(root)
    original = shell._enqueue_notification

    def boom(*args, **kwargs):
        raise OSError("模拟入箱持续崩溃")

    shell._enqueue_notification = boom
    with pytest.raises(OSError):
        shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    assert shell.pending_notifications() == []  # 通知还没补上
    issues = shell.recovery_issues()
    failed = [i for i in issues if i["kind"] == "recovery_failed"]
    assert len(failed) == 1
    assert failed[0]["skill"] == "pdf-tools"
    shell.pending_notifications()  # 再触发一次恢复：同因不重复留痕
    assert len([r for r in shell.audit_trail() if r.action == "recovery_failed"]) == 1
    shell._enqueue_notification = original
    assert len(shell.pending_notifications()) == 1  # 恢复完成
    assert shell.recovery_issues() == []  # 操作终结后旧失败不再列出


# R2-F4：子进程在目录交换第一次改名后猝死（os._exit，非异常），
# 技能目录消失；新实例靠交换记录恢复到可用状态（旧树或新树完整其一）
def test_r2f4_process_death_mid_swap_recovers_skill_dir(root, tmp_path):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    v2_path = tmp_path / "skill_v2.md"
    v2_path.write_text(SKILL_MD_V2, encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    child = tmp_path / "die_mid_swap.py"
    child.write_text(
        textwrap.dedent(
            """
            import os
            import sys
            from pathlib import Path

            sys.path.insert(0, sys.argv[3])
            from skills.safety_shell import SkillSafetyShell

            root = Path(sys.argv[1])
            content = Path(sys.argv[2]).read_text(encoding="utf-8")
            shell = SkillSafetyShell(root)
            real_replace = os.replace

            def dying_replace(src, dst):
                result = real_replace(src, dst)
                if Path(src).name == "pdf-tools" and "-old-" in Path(dst).name:
                    os._exit(74)
                return result

            os.replace = dying_replace
            shell.apply_change("pdf-tools", {"SKILL.md": content}, actor="child")
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(child), str(root), str(v2_path), str(repo_root)],
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 74, proc.stderr.decode("utf-8", "replace")
    assert not (root / "pdf-tools").exists()  # 正死在两次改名之间
    reopened = make_shell(root)
    reopened.pending_notifications()  # 任一持锁入口先跑恢复
    skill_dir = root / "pdf-tools"
    assert skill_dir.is_dir()  # 目录回来了，不许凭空消失
    content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    assert content in (SKILL_MD_V1, SKILL_MD_V2)  # 旧树或新树，完整其一
    assert reopened.detect_external_changes() == {}
    staging_base = root / ".skill-safety" / "staging"
    assert not staging_base.exists() or list(staging_base.iterdir()) == []


# R2-F5：baselines.json 坏 JSON——从严拒绝、原件保全、留痕，
# 坏文件本身不被静默重置（旧代码是静默退回最新提交当基线）
def test_r2f5_baselines_corrupt_json_refused_and_preserved(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    shell.baselines_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(SkillSafetyError):
        shell.apply_change("pdf-tools", {"a.txt": "x"}, actor="self-review")
    with pytest.raises(SkillSafetyError):
        shell.detect_external_changes()
    evidence = list(shell.history_dir.glob("baselines.corrupt-*.json"))
    assert len(evidence) == 1
    assert evidence[0].read_text(encoding="utf-8") == "{not json"
    assert shell.baselines_path.read_text(encoding="utf-8") == "{not json"
    assert any(r.action == "baseline_suspect" for r in shell.audit_trail())


# R2-F5：指针被改回旧的合法提交——与日志锚点对不上，detect 不许
# 变回 {} 静默吸收，必须显式拒绝（复刻报告实证一）
def test_r2f5_baseline_pointer_rolled_back_to_old_commit_refused(root):
    shell = make_shell(root)
    first = shell.snapshot("pdf-tools")
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    _external_edit(root, "scripts/run.py", "print('hacked')\n")
    assert shell.detect_external_changes() == {"pdf-tools": ["scripts/run.py"]}
    baselines = json.loads(shell.baselines_path.read_text(encoding="utf-8"))
    baselines["pdf-tools"] = first.after_commit
    shell.baselines_path.write_text(json.dumps(baselines), encoding="utf-8")
    with pytest.raises(SkillSafetyError):
        shell.detect_external_changes()
    with pytest.raises(SkillSafetyError):
        shell.apply_change("pdf-tools", {"a.txt": "x"}, actor="self-review")


# R2-F5：指针指向不存在的提交——同样存疑拒绝，不当认可依据
def test_r2f5_baseline_pointer_to_nonexistent_commit_refused(root):
    shell = make_shell(root)
    shell.apply_change("pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review")
    baselines = json.loads(shell.baselines_path.read_text(encoding="utf-8"))
    baselines["pdf-tools"] = "deadbeef" * 5
    shell.baselines_path.write_text(json.dumps(baselines), encoding="utf-8")
    with pytest.raises(SkillSafetyError):
        shell.detect_external_changes()


# R2-F5（兼容边界）：基线文件整体不存在是首次/迁移，不是损坏——
# 退回最新提交兼容，写操作照常，基线随之重新落盘
def test_r2f5_missing_baselines_file_is_migration_not_corruption(root):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    shell.baselines_path.unlink()  # 模拟旧仓库：有历史提交、没有基线文件
    assert shell.detect_external_changes() == {}
    result = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
    )
    assert result.changed is True
    assert shell.baselines_path.is_file()
    assert shell.detect_external_changes() == {}


# ---------- 补修第三轮（R3-F1–F4） ----------


def _die_mid_swap_child(tmp_path):
    """造一个「在目录交换第一次改名后 os._exit(74)」的子进程脚本。"""
    child = tmp_path / "die_mid_swap.py"
    child.write_text(
        textwrap.dedent(
            """
            import os
            import sys
            from pathlib import Path

            sys.path.insert(0, sys.argv[3])
            from skills.safety_shell import SkillSafetyShell

            root = Path(sys.argv[1])
            content = Path(sys.argv[2]).read_text(encoding="utf-8")
            shell = SkillSafetyShell(root)
            real_replace = os.replace

            def dying_replace(src, dst):
                result = real_replace(src, dst)
                if Path(src).name == "pdf-tools" and "-old-" in Path(dst).name:
                    os._exit(74)
                return result

            os.replace = dying_replace
            shell.apply_change("pdf-tools", {"SKILL.md": content}, actor="child")
            """
        ),
        encoding="utf-8",
    )
    return child


# R3-F2：交换恢复时撞上一次临时 IO 故障——不许被误标 conflict
# 终态埋掉：操作保持未终结、recovery_issues 持续可见（swap_
# pending），故障解除后下个持锁入口能把恢复做完、清单自动清空
def test_r3f2_swap_recovery_transient_io_failure_stays_retryable(root, tmp_path):
    shell = make_shell(root)
    shell.snapshot("pdf-tools")
    v2_path = tmp_path / "skill_v2.md"
    v2_path.write_text(SKILL_MD_V2, encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    child = _die_mid_swap_child(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(child), str(root), str(v2_path), str(repo_root)],
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 74, proc.stderr.decode("utf-8", "replace")
    assert not (root / "pdf-tools").exists()  # 残留交换：目录缺失、暂存/备份都在

    reopened = make_shell(root)
    real_replace = os.replace
    tripped = {"done": False}

    def flaky_replace(src, dst):
        if not tripped["done"]:
            tripped["done"] = True
            raise OSError("模拟恢复时临时 IO 故障")
        return real_replace(src, dst)

    os.replace = flaky_replace
    try:
        reopened.pending_notifications()  # 第一次恢复尝试：撞故障
    finally:
        os.replace = real_replace
    # 没被误标终态：操作仍未终结，技能目录仍缺着待恢复
    ops = reopened._read_operations()
    assert ops and all(
        op["state"] not in ("done", "aborted", "conflict") for op in ops
    )
    assert not (root / "pdf-tools").exists()
    assert not any(
        r.action == "operation_conflict" for r in reopened.audit_trail()
    )
    # 未完成交换在清单里看得见，不许归零掩盖
    issues = reopened.recovery_issues()
    swap_pending = [i for i in issues if i["kind"] == "swap_pending"]
    assert len(swap_pending) == 1
    assert swap_pending[0]["skill"] == "pdf-tools"
    # 故障解除后再进任一持锁入口：恢复完成、通知补齐、清单清空
    pending = reopened.pending_notifications()
    assert (root / "pdf-tools" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == SKILL_MD_V2
    assert len(pending) == 1
    assert reopened.recovery_issues() == []
    assert reopened.detect_external_changes() == {}


# R3-F3：锚点已落、指针未落的崩溃中间态，且留有未完成操作——
# 恢复路径不许把指针静默补平：detect 抛存疑、指针保持原样、
# 原件保全与 baseline_suspect 审计齐全（兑现 letter35 点名契约）
def test_r3f3_recovery_does_not_wash_baseline_anchor_mismatch(root):
    shell = make_shell(root)
    first = shell.apply_change(
        "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
    )
    old_pointer = json.loads(shell.baselines_path.read_text(encoding="utf-8"))[
        "pdf-tools"
    ]
    assert old_pointer == first.after_commit
    real_replace = os.replace

    def fail_baseline_replace(src, dst):
        if Path(dst) == shell.baselines_path:
            raise OSError("模拟基线落盘崩溃（锚点已落、指针未落）")
        return real_replace(src, dst)

    os.replace = fail_baseline_replace
    try:
        with pytest.raises(OSError):
            shell.apply_change("pdf-tools", {"a.txt": "new"}, actor="self-review")
    finally:
        os.replace = real_replace
    # 中间态成立：指针还停在旧提交、留有一个未完成操作
    assert (
        json.loads(shell.baselines_path.read_text(encoding="utf-8"))["pdf-tools"]
        == old_pointer
    )
    assert any(
        op["state"] not in ("done", "aborted", "conflict", "suspect")
        for op in shell._read_operations()
    )
    # 新实例 detect：恢复先行也不能洗平——抛存疑，指针原样不动
    reopened = make_shell(root)
    with pytest.raises(SkillSafetyError):
        reopened.detect_external_changes()
    assert (
        json.loads(shell.baselines_path.read_text(encoding="utf-8"))["pdf-tools"]
        == old_pointer
    )
    assert list(shell.history_dir.glob("baselines.corrupt-*.json"))
    assert any(r.action == "baseline_suspect" for r in reopened.audit_trail())


# R3-F4：恢复补镜像那一刻混进壳外写——提交内容与操作意图对不上，
# 不许推进基线、不许补发通知，标 conflict 留痕，对账照样报得出
def test_r3f4_recovery_mirror_external_write_not_baselined(root):
    shell = make_shell(root)
    snap = shell.snapshot("pdf-tools")
    original_mirror = shell._mirror_and_commit

    def crash_after_write(name, message):
        if " change " in message:
            raise OSError("模拟落盘后镜像崩溃")
        return original_mirror(name, message)

    shell._mirror_and_commit = crash_after_write
    with pytest.raises(OSError):
        shell.apply_change(
            "pdf-tools", {"SKILL.md": SKILL_MD_V2}, actor="self-review"
        )
    shell._mirror_and_commit = original_mirror
    # 操作留在未完成态：盘上已是改后内容、没有镜像提交、基线未动
    assert (
        json.loads(shell.baselines_path.read_text(encoding="utf-8"))["pdf-tools"]
        == snap.after_commit
    )

    def mirror_with_external_write(name, message):
        _external_edit(root, "z.txt", "EXTERNAL\n")
        return original_mirror(name, message)

    shell._mirror_and_commit = mirror_with_external_write
    try:
        # 恢复跑过：含外写的提交不许被认可，通知也不许补发
        assert shell.pending_notifications() == []
    finally:
        shell._mirror_and_commit = original_mirror
    assert (
        json.loads(shell.baselines_path.read_text(encoding="utf-8"))["pdf-tools"]
        == snap.after_commit
    )
    assert any(op["state"] == "conflict" for op in shell._read_operations())
    assert any(
        r.action == "operation_conflict" for r in shell.audit_trail("pdf-tools")
    )
    # 对账报得出差异：改后的 SKILL.md 与混入的 z.txt 都不在基线里
    assert shell.detect_external_changes() == {"pdf-tools": ["SKILL.md", "z.txt"]}
