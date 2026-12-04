# tests/test_bad_seed_p1_p3_regression_20261203.py
# 坏种子根治 letter42 评审（十一）P1/P3 的回归测试，2026-12-03：
#   P1：账本兜底检索此前不排除 quarantined——主路结果不足
#       top_k 时，被隔离记忆会以「账本原话」形式从兜底路回到
#       检索结果里，隔离在这一路漏风（评审探针实测复现）。
#       本文件构造「投影缺行、只剩账本」的线上触发形态，断言
#       隔离条目主路＋兜底路都搜不到、未隔离条目兜底仍可补回。
#   P3：环 1 硬校验此前只挂 add 路径，自动晋升（PROMOTE）不
#       过闸。本轮把同一道闸接到两条自动晋升路（复现晋升、
#       同文去重升级）：依据链断头、或无依据进受保护档 →
#       不晋升＋挂待问。BOOS 本人当场裁决的落点（待问答进
#       核心、授权核实确认、受控入口改保护档）不接此闸——
#       逐点判定见 memory/sqlite_store.py
#       _promotion_admission_reasons 的 docstring 留痕。
# 全部离线：向量/判官由 conftest 打桩，不联网、不花钱。

import json

import pytest

from memory import decay as _decay
from memory import ledger as _ledger

from tests.conftest import make_sqlite_store

GUARD_TEXT = "对照事实：BOOS 喜欢喝酸梅汤"
TARGET_TEXT = "隔离目标事实：BOOS 的幸运数字是 13"
CONTROL_TEXT = "现行事实：BOOS 的幸运数字是 21"


def _add(store, text, **kwargs):
    kwargs.setdefault("decay_kind", "episodic")
    result = store.add_memory_text(text, **kwargs)
    assert result.get("event") == "ADD", result
    return result["id"]


def _drop_projection(store, text):
    """模拟投影缺失：只删 SQLite 投影行，账本原样不动（账本是
    真相源，兜底补查正是为这种场景存在的）。"""
    store._conn.execute("DELETE FROM memories WHERE text=?", (text,))
    store._conn.commit()


def _row_meta(store, memory_id):
    row = store._conn.execute(
        "SELECT metadata_json FROM memories WHERE id=?", (memory_id,)
    ).fetchone()
    assert row is not None
    return json.loads(row[0] or "{}")


def _inject_meta(store, memory_id, **fields):
    """把字段直接写进投影行 meta（模拟闸上线前/外来写入留下的
    既存状态——晋升闸要拦的正是这类存量）。账本不动。"""
    meta = _row_meta(store, memory_id)
    meta.update(fields)
    store._conn.execute(
        "UPDATE memories SET metadata_json=? WHERE id=?",
        (json.dumps(meta, ensure_ascii=False), memory_id),
    )
    store._conn.commit()


def _decay_kind(store, memory_id):
    row = store._conn.execute(
        "SELECT decay_kind FROM memories WHERE id=?", (memory_id,)
    ).fetchone()
    return row[0]


def _promote_events(store, memory_id):
    events, _ = _ledger.read_events(store.ledger_path)
    return [
        e for e in events
        if e.get("type") == _ledger.LEDGER_EVENT_PROMOTE
        and e.get("key") == memory_id
    ]


def _admission_questions(store, memory_id):
    return [
        q for q in store.pending_questions.list_unanswered()
        if q.get("kind") == "core_admission"
        and q.get("memory_id") == memory_id
    ]


def _all_result_texts(results):
    return [r.get("text") or "" for r in results]


# ---------------- P1：兜底路不许漏隔离 ----------------


def test_p1_quarantined_not_searchable_via_ledger_fallback(tmp_path):
    store = make_sqlite_store(tmp_path)
    _add(store, GUARD_TEXT, source="user")
    target_id = _add(store, TARGET_TEXT, source="user")
    store.quarantine_memory(target_id, reason="regression", actor="test")
    states = store.ledger_state()["key_states"]
    assert states[target_id] == _ledger.LEDGER_STATE_QUARANTINED
    # 投影里删掉目标行：主路彻底没了它，只剩账本原话——兜底路
    # 是唯一能把它捞回来的路，必须也搜不到。
    _drop_projection(store, TARGET_TEXT)
    for query in ("幸运数字", TARGET_TEXT):
        results = store.search(query)
        assert all(
            TARGET_TEXT not in text for text in _all_result_texts(results)
        ), (query, results)
        assert not any(
            r.get("source") == "ledger"
            and TARGET_TEXT in (r.get("text") or "")
            for r in results
        ), (query, results)


def test_p1_quarantined_not_searchable_via_main_path(tmp_path):
    store = make_sqlite_store(tmp_path)
    _add(store, GUARD_TEXT, source="user")
    target_id = _add(store, TARGET_TEXT, source="user")
    store.quarantine_memory(target_id, reason="regression", actor="test")
    # 投影行还在（隔离只改账本态）：主路不许返回它；且主路
    # 结果不足 top_k 时兜底会补跑，两路合起来都得干净（本测
    # 在 P1 回退时同样变红，红的就是补跑的兜底路）。
    for query in ("幸运数字", TARGET_TEXT):
        results = store.search(query)
        assert all(
            TARGET_TEXT not in text for text in _all_result_texts(results)
        ), (query, results)


def test_p1_fallback_still_returns_unquarantined(tmp_path):
    """正对照：未隔离的现行记录投影缺行时，兜底仍能补回——
    P1 的过滤不许误伤正常兜底。"""
    store = make_sqlite_store(tmp_path)
    _add(store, GUARD_TEXT, source="user")
    _add(store, CONTROL_TEXT, source="user")
    _drop_projection(store, CONTROL_TEXT)
    results = store.search("幸运数字")
    assert any(
        r.get("source") == "ledger"
        and CONTROL_TEXT in (r.get("text") or "")
        for r in results
    ), results


# ---------------- P3：自动晋升过环 1 闸 ----------------


@pytest.fixture
def always_promote(monkeypatch):
    """把「够格晋升」的计数判定打桩成恒真，只测闸本身。"""
    monkeypatch.setattr(_decay, "should_promote", lambda *a, **k: True)


def test_p3_recurrence_promotion_blocked_by_dangling_parent(
    tmp_path, always_promote
):
    store = make_sqlite_store(tmp_path)
    mid = _add(store, "一条带断头依据链的推断记忆", source="inferred")
    _inject_meta(
        store, mid, derived_from=[{"key": "ghost-key-not-in-ledger"}]
    )
    meta = _row_meta(store, mid)
    promoted = store._record_occurrence(mid, meta, "2026-12-04", "s1")
    assert promoted is False
    assert _decay_kind(store, mid) == "episodic"
    assert _promote_events(store, mid) == []
    assert len(_admission_questions(store, mid)) == 1


def test_p3_recurrence_promotion_blocked_pinned_without_basis(
    tmp_path, always_promote
):
    store = make_sqlite_store(tmp_path)
    mid = _add(store, "一条没依据却挂着受保护档的推断记忆", source="inferred")
    _inject_meta(store, mid, protection_tier="pinned")
    meta = _row_meta(store, mid)
    promoted = store._record_occurrence(mid, meta, "2026-12-04", "s1")
    assert promoted is False
    assert _decay_kind(store, mid) == "episodic"
    assert _promote_events(store, mid) == []
    assert len(_admission_questions(store, mid)) == 1


def test_p3_recurrence_promotion_passes_normally(
    tmp_path, always_promote
):
    """正对照：普通记忆（无断头、无受保护档）照常晋升，闸不
    误伤既有通道。"""
    store = make_sqlite_store(tmp_path)
    mid = _add(store, "一条普通的推断记忆", source="inferred")
    meta = _row_meta(store, mid)
    promoted = store._record_occurrence(mid, meta, "2026-12-04", "s1")
    assert promoted is True
    assert _decay_kind(store, mid) == _decay.DECAY_KIND_STABLE
    assert len(_promote_events(store, mid)) == 1
    assert _admission_questions(store, mid) == []


def test_p3_dedupe_upgrade_blocked_by_dangling_parent(tmp_path):
    store = make_sqlite_store(tmp_path)
    mid = _add(store, "BOOS 每天定投五块买纳指", source="inferred")
    _inject_meta(
        store, mid, derived_from=[{"key": "ghost-key-not-in-ledger"}]
    )
    # 同文的亲口确认版后到：去重升级本会把行顶成已确认——
    # 依据链断头时闸拦下，只记出现、不升级、挂待问。
    store.add_memory_text(
        "BOOS 每天定投五块买纳指", source="user", user_confirmed=True
    )
    row = store._conn.execute(
        "SELECT source, user_confirmed FROM memories WHERE id=?", (mid,)
    ).fetchone()
    assert row[0] == "inferred" and not row[1], row
    assert len(_admission_questions(store, mid)) == 1


def test_p3_dedupe_upgrade_passes_normally(tmp_path):
    """正对照：无断头时去重升级照常（行被顶成亲口已确认）。"""
    store = make_sqlite_store(tmp_path)
    mid = _add(store, "BOOS 每天定投五块买恒生", source="inferred")
    store.add_memory_text(
        "BOOS 每天定投五块买恒生", source="user", user_confirmed=True
    )
    row = store._conn.execute(
        "SELECT source, user_confirmed FROM memories WHERE id=?", (mid,)
    ).fetchone()
    assert row[0] == "user" and row[1], row
    assert _admission_questions(store, mid) == []
