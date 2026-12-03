# tests/test_bad_seed_units_20261203.py（坏种子根治：单元层，2026-12-03）
# 覆盖根治机制的纯函数与账本折叠层：
#   环 1 进核心硬校验 check_core_admission（断头拦/缺依据拦/亲口根放行）；
#   环 2/4 审计优先名单 audit_priority_list（扇出加权排序）；
#   环 3 隔离状态折叠（quarantine/release 事件、pre_state 恢复、
#        project_and_filter 默认排除、history 模式标注）；
#   派生索引 build_index（四路并边：derived_from / supersede /
#        inference basis / 技能 L1 refs；对不上账本的 refs 记
#        unresolved 不猜不补；老数据影响面清单明标「已知范围」）；
#   self_check 第 9 项扇出加权取样（高扇出必入样、给不出扇出图时
#        回退均匀取样）。
# 全部离线纯函数/临时账本，不联网、不花钱。

import pytest

from memory import core_cap as _cap
from memory import derivation as _dv
from memory import ledger as _ledger
from memory import self_check as _sc


# ---------------- 环 3：账本隔离折叠 ----------------


def _add_event(key, text="一句话事实", **extra):
    event = {
        "type": _ledger.LEDGER_EVENT_ADD,
        "key": key,
        "memory_id": key,
        "text": text,
        "meta": {"source": "user", "user_confirmed": True},
    }
    event.update(extra)
    return event


def test_quarantine_release_folding_restores_pre_state(tmp_path):
    path = tmp_path / "ledger.jsonl"
    _ledger.append_event(path, _add_event("k1"))
    _ledger.append_event(path, _add_event("k2"))
    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_SUPERSEDE, "key": "k1",
         "current_key": "k2", "memory_id": "k2", "supersedes_id": "k1"},
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    assert state["key_states"]["k1"] == _ledger.LEDGER_STATE_SUPERSEDED

    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_QUARANTINE, "key": "k1",
         "memory_id": "k1", "reason": "suspect", "batch": "k1"},
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    assert state["key_states"]["k1"] == _ledger.LEDGER_STATE_QUARANTINED
    entry = state["by_id"]["k1"]
    assert entry["state"] == _ledger.LEDGER_STATE_QUARANTINED
    # 隔离前的状态留痕：release 要靠它恢复，不许凭空变回 current。
    assert entry["pre_state"] == _ledger.LEDGER_STATE_SUPERSEDED
    assert entry["batch"] == "k1"

    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_RELEASE, "key": "k1",
         "memory_id": "k1"},
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    assert state["key_states"]["k1"] == _ledger.LEDGER_STATE_SUPERSEDED


def test_quarantine_key_only_events_restore_pre_state(tmp_path):
    """quarantine/release 只带 key（不带 memory_id）时，release 也必须
    恢复到隔离前的状态——恢复依据按 key 记，不靠 by_id 镜像碰运气。"""
    path = tmp_path / "ledger.jsonl"
    _ledger.append_event(path, _add_event("k1"))
    _ledger.append_event(path, _add_event("k2"))
    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_SUPERSEDE, "key": "k1",
         "current_key": "k2", "memory_id": "k2", "supersedes_id": "k1"},
    )
    _ledger.append_event(
        path, {"type": _ledger.LEDGER_EVENT_QUARANTINE, "key": "k1"}
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    assert state["key_states"]["k1"] == _ledger.LEDGER_STATE_QUARANTINED
    _ledger.append_event(
        path, {"type": _ledger.LEDGER_EVENT_RELEASE, "key": "k1"}
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    assert state["key_states"]["k1"] == _ledger.LEDGER_STATE_SUPERSEDED


def test_project_and_filter_excludes_quarantined(tmp_path):
    path = tmp_path / "ledger.jsonl"
    _ledger.append_event(path, _add_event("k1", text="被隔离的"))
    _ledger.append_event(path, _add_event("k2", text="正常的"))
    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_QUARANTINE, "key": "k1",
         "memory_id": "k1"},
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    items = [
        {"id": "k1", "text": "被隔离的", "metadata": {}},
        {"id": "k2", "text": "正常的", "metadata": {}},
    ]
    visible = _ledger.project_and_filter(items, state)
    assert [i["id"] for i in visible] == ["k2"]
    history = _ledger.project_and_filter(items, state, include_history=True)
    by_id = {i["id"]: i for i in history}
    assert by_id["k1"]["is_history"] is True
    assert by_id["k1"]["history_state"] == _ledger.LEDGER_STATE_QUARANTINED


def test_add_event_records_derived_from_and_old_event_stays_none(tmp_path):
    """新 add 带 derived_from 透传；老事件（没这字段）折出来是 None，
    区分「记了是根节点（空列表）」与「压根没记（None）」。"""
    path = tmp_path / "ledger.jsonl"
    _ledger.append_event(path, _add_event("old"))
    _ledger.append_event(
        path, _add_event("new", derived_from=[{"key": "old", "via": "manual"}])
    )
    _ledger.append_event(path, _add_event("root", derived_from=[]))
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    adds = {a["key"]: a for a in state["adds"]}
    assert adds["old"]["derived_from"] is None
    assert adds["new"]["derived_from"] == [{"key": "old", "via": "manual"}]
    assert adds["root"]["derived_from"] == []


def test_quarantined_core_memory_frees_its_seat(tmp_path):
    """铁律对照第 6 行：隔离条目不占核心座位（与 superseded 同口径）。
    core_cap 按账本重算座位时，quarantined 必须与 superseded/deleted
    一样按不活处理——不然隔离一颗坏核心，座位还被它占着。"""
    path = tmp_path / "ledger.jsonl"
    _ledger.append_event(path, _add_event("core-1"))
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    snap = _cap.count_seats_from_ledger(events, state["key_states"])
    assert snap["seats_used"] == 1
    _ledger.append_event(
        path,
        {"type": _ledger.LEDGER_EVENT_QUARANTINE, "key": "core-1",
         "memory_id": "core-1"},
    )
    events, _ = _ledger.read_events(path)
    state = _ledger.resolve_state(events)
    snap = _cap.count_seats_from_ledger(events, state["key_states"])
    assert snap["seats_used"] == 0


# ---------------- 派生索引 ----------------


def _events_for_index():
    return [
        _add_event("root"),
        _add_event("child", derived_from=["root"]),
        _add_event("grandchild", derived_from=[{"key": "child", "via": "x"}]),
        _add_event("newer"),
        {"type": _ledger.LEDGER_EVENT_SUPERSEDE, "key": "root2",
         "current_key": "newer", "memory_id": "newer",
         "supersedes_id": "root2"},
        _add_event("root2"),
        {"type": _ledger.LEDGER_EVENT_INFERENCE, "key": "inf-1",
         "basis_keys": ["child"]},
    ]


def test_build_index_merges_four_edge_kinds():
    events = _events_for_index()
    state = _ledger.resolve_state(events)
    skills = [
        {
            "skill_id": "sk-1",
            "source_chain": {
                "levels": [
                    {"level": "L1", "refs": ["grandchild", {"id": "child"}]},
                    {"level": "L2", "practice_id": "p1"},
                ]
            },
        },
        {
            "skill_id": "sk-2",
            "source_chain": {
                "levels": [{"level": "L1", "refs": ["task-999"]}]
            },
        },
    ]
    index = _dv.build_index(events, state=state, skill_records=skills)
    nodes = {c["node"] for c in index.children_of("root")}
    assert nodes == {"child", "grandchild", "inf-1", "skill:sk-1"}
    assert index.fanout("root") == 4
    # supersede 边：root2 → newer。
    assert {c["node"] for c in index.children_of("root2")} == {"newer"}
    # 对不上账本的技能 refs 记 unresolved，不猜不补、不许崩。
    assert index.unresolved_refs == [{"skill_id": "sk-2", "ref": "task-999"}]
    # 路径带全：root → child → grandchild。
    paths = {c["node"]: c["path"] for c in index.children_of("root")}
    assert paths["grandchild"] == ["root", "child", "grandchild"]


def test_impact_list_marks_old_root_scope():
    """根条目是派生记录上线前的老数据（add 没 derived_from 字段）时，
    影响面清单必须明标「已知范围」，不假装全。"""
    events = [_add_event("oldroot"), _add_event("kid", derived_from=["oldroot"])]
    state = _ledger.resolve_state(events)
    index = _dv.build_index(events, state=state)
    impact = _dv.impact_list(index, state, "oldroot")
    assert impact["scope_note"] and "已知范围" in impact["scope_note"]
    assert [m["key"] for m in impact["memories"]] == ["kid"]

    events2 = [
        _add_event("newroot", derived_from=[]),
        _add_event("kid2", derived_from=["newroot"]),
    ]
    state2 = _ledger.resolve_state(events2)
    index2 = _dv.build_index(events2, state=state2)
    impact2 = _dv.impact_list(index2, state2, "newroot")
    assert impact2["scope_note"] is None


# ---------------- 环 1：进核心硬校验 ----------------


def test_core_admission_blocks_dangling_parent():
    ok, reasons = _dv.check_core_admission(
        {"source": "inferred", "user_confirmed": False,
         "protection_tier": "pinned"},
        [{"key": "ghost", "via": "manual"}],
        known_keys={"real"},
    )
    assert not ok and any("断头" in r for r in reasons)


def test_core_admission_blocks_pinned_without_basis():
    ok, reasons = _dv.check_core_admission(
        {"source": "inferred", "user_confirmed": False,
         "protection_tier": "temp_pinned"},
        [],
        known_keys=set(),
    )
    assert not ok and reasons


def test_core_admission_allows_boos_root_statement():
    ok, reasons = _dv.check_core_admission(
        {"source": "user", "user_confirmed": True,
         "protection_tier": "pinned"},
        [],
        known_keys=set(),
    )
    assert ok and reasons == []


def test_core_admission_allows_pinned_with_real_basis():
    ok, _ = _dv.check_core_admission(
        {"source": "inferred", "user_confirmed": False,
         "protection_tier": "pinned"},
        ["real"],
        known_keys={"real"},
    )
    assert ok


def test_core_admission_plain_memory_untouched():
    """不进受保护档、没派生来源的普通记忆不归这道闸管。"""
    ok, _ = _dv.check_core_admission(
        {"source": "inferred", "user_confirmed": False,
         "protection_tier": None},
        [],
        known_keys=set(),
    )
    assert ok


# ---------------- 环 2/4：审计优先名单 ----------------


def test_audit_priority_ranks_high_fanout_first():
    events = [
        _add_event("hub"),
        _add_event("leaf1", derived_from=["hub"]),
        _add_event("leaf2", derived_from=["hub"]),
        _add_event("solo"),
    ]
    state = _ledger.resolve_state(events)
    index = _dv.build_index(events, state=state)
    ranked = _dv.audit_priority_list(index, state)
    keys = [e["key"] for e in ranked]
    assert keys.index("hub") < keys.index("solo")
    hub = next(e for e in ranked if e["key"] == "hub")
    assert hub["fanout"] == 2
    # 被取代/隔离的不占抽审名额。
    events.append(
        {"type": _ledger.LEDGER_EVENT_QUARANTINE, "key": "hub"}
    )
    state = _ledger.resolve_state(events)
    index = _dv.build_index(events, state=state)
    ranked = _dv.audit_priority_list(index, state)
    assert "hub" not in [e["key"] for e in ranked]


# ---------------- 环 4：self_check 扇出加权取样 ----------------


def _items(n):
    return [
        {"id": f"m{i:02d}", "text": f"记忆 {i}", "metadata": {}}
        for i in range(n)
    ]


def test_fanout_weighted_sample_always_includes_top_fanout():
    items = _items(30)
    fanout = {item["id"]: 0 for item in items}
    fanout["m17"] = 9
    fanout["m03"] = 5
    sampled = _sc._fanout_weighted_sample(items, 6, fanout)
    ids = [i["id"] for i in sampled]
    assert "m17" in ids and "m03" in ids
    assert len(ids) == 6 and len(set(ids)) == 6
    # 确定性：同输入同输出。
    again = _sc._fanout_weighted_sample(items, 6, fanout)
    assert [i["id"] for i in again] == ids


def test_model_sample_falls_back_to_uniform_without_fanout():
    items = _items(30)
    seen = []

    def judge(system, user):
        seen.append(user)
        return {"accurate": True, "evidence": ""}

    result = _sc._check_model_sample(items, judge, 5, fanout_map=None)
    uniform = _sc._deterministic_sample(items, 5)
    assert [f["id"] for f in result["findings"]] == [
        i["id"] for i in uniform
    ]
    # 全零扇出图同样回退均匀取样（没有派生信息时不冒充加权）。
    seen.clear()
    result = _sc._check_model_sample(
        items, judge, 5, fanout_map={i["id"]: 0 for i in items}
    )
    assert [f["id"] for f in result["findings"]] == [
        i["id"] for i in uniform
    ]


def test_model_sample_weighted_when_fanout_present():
    items = _items(30)

    def judge(system, user):
        return {"accurate": True, "evidence": ""}

    fanout = {item["id"]: 0 for item in items}
    fanout["m29"] = 7
    result = _sc._check_model_sample(items, judge, 4, fanout_map=fanout)
    assert "m29" in [f["id"] for f in result["findings"]]
