# tests/test_ledger_fallback_quarantined_regression_20261204.py
# 回归（2026-12-04）：某分支 的 sqlite_store.py 里混进 1 行
# 坏种子分支代码——_search_inner 账本兜底段引用了本版 ledger.py 不存在的
# 常量 _ledger.LEDGER_STATE_QUARANTINED。兜底段整体被 try/except 包着，
# AttributeError 被吞成一条警告：主检索不足 top_k 时「账本兜底补查」静默
# 失效，VM＋沙盒两轮全套都没抓到（没有任何现存断言会因此变红）。
# 本文件堵这个盲区：构造「账本有、投影缺」的场景，断言兜底真能把账本
# 原话补回来（source="ledger"）；污染行在时该断言必红（异常被吞、补不
# 回来），删行后转绿。另断言被取代的账本记录不被兜底补回（状态过滤
# 元组恢复 7337e28 两项后的行为对齐）。
# 场景要点：_search_inner 在投影全空时提前返回、走不到兜底段，所以每测
# 都留一条无关的「守门」记忆在投影里，只删目标事实的投影行——这正是
# 线上触发形态（库里有别的活记忆、目标事实只剩账本原话）。
# 全部离线：向量打桩成 None，用 tmp_path，不碰真账本、不联网。

import pytest

from memory.sqlite_store import SQLiteStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    """干净的 SQLiteStore；向量打桩成 None（只走原样/关键词路）。"""
    monkeypatch.setattr(SQLiteStore, "_embed_text", lambda self, text: None)
    return SQLiteStore(memory_dir=str(tmp_path / "memory"))


def _plant_historical(store, text, slot=None, write_seq=10 ** 6):
    """直接种历史遗留行（2026-12-13 后正常入口不会再制造双活/问句行）。"""
    from memory.timeutil import _now_iso
    meta = {"source": "user", "confidence": 1.0, "user_confirmed": True,
            "created_at": _now_iso(), "write_seq": write_seq, "turn_id": None,
            "slot": slot, "is_rule": False, "curated": False,
            "decay_kind": "stable", "importance": "high", "event_date": None}
    key = store._append_new_memory(text, meta)
    return {"id": key, "memory": text, "event": "ADD"}


def _drop_projection(store, text):
    """模拟投影缺失：只删 SQLite 投影行，账本原样不动（账本是真相源，
    兜底补查正是为这种场景存在的）。"""
    store._conn.execute("DELETE FROM memories WHERE text=?", (text,))
    store._conn.commit()


def _live_texts(store):
    return [item["text"] for item in store.get_all()]


def test_search_falls_back_to_ledger_when_projection_misses(store):
    """主检索不足 top_k 时，兜底必须把账本原话补回来、不许抛错被吞。"""
    store.add_memory_text("我喜欢吃米线", source="user")
    store.add_memory_text("我有一把紫色的雨伞", source="user")
    _drop_projection(store, "我有一把紫色的雨伞")
    # 投影里只剩守门记忆，目标事实只能从账本兜底回来。
    assert _live_texts(store) == ["我喜欢吃米线"]

    results = store.search("紫色雨伞", top_k=5)

    hits = [
        r for r in results
        if r.get("source") == "ledger" and "紫色的雨伞" in (r.get("text") or "")
    ]
    assert hits, f"账本兜底补查失效：结果里没有账本原话，results={results!r}"


def test_search_ledger_fallback_skips_superseded(store):
    """被取代的账本记录不许被兜底补回；现行记录仍能补回（正对照）。

    取代关系用存储自己的 _supersede_row 原语落账（correct_memory 最终
    也是走它），不走 correct_memory 本身——那条路在判官不可用时按 G7
    规矩挂 pending_question，与本回归无关。"""
    store.add_memory_text("我喜欢吃米线", source="user")
    store.add_memory_text("我住在海岬", source="user")
    _plant_historical(store, "我住在帆浦", slot="residence")
    by_text = {item["text"]: item for item in store.get_all()}
    old = by_text["我住在海岬"]
    new = by_text["我住在帆浦"]
    store._supersede_row(
        old["id"], "我住在海岬", old.get("metadata") or {},
        new["id"], "我住在帆浦",
    )
    _drop_projection(store, "我住在海岬")
    _drop_projection(store, "我住在帆浦")
    assert _live_texts(store) == ["我喜欢吃米线"]

    old_hits = store.search("我住在海岬", top_k=5)
    assert not any(
        "海岬" in (r.get("text") or "") for r in old_hits
    ), f"被取代的记录被兜底补回来了：{old_hits!r}"

    new_hits = store.search("我住在帆浦", top_k=5)
    assert any(
        r.get("source") == "ledger" and "帆浦" in (r.get("text") or "")
        for r in new_hits
    ), f"现行记录没能被兜底补回：{new_hits!r}"
