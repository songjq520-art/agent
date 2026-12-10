# tests/test_ledger_compaction_regression.py（P0-6：账本二次压缩、并发锁与 verify_ledger 基线回归测试）
# 全部在 tmp_path 临时测试数据上验证，绝不触碰真实账本。

import json
import threading

import pytest

from memory import ledger


def _add_event(key, text, meta=None):
    return {
        "type": ledger.LEDGER_EVENT_ADD,
        "key": key,
        "text": text,
        "meta": dict(meta or {"source": "user"}),
    }


def test_multiple_compactions_preserve_all_history(tmp_path):
    """P0-6：多次连续 compact_ledger 不得清空早期快照中的记忆、关系与推断。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    ledger.append_event(path, _add_event("k-a", "记忆A", {"tag": "a"}))
    ledger.append_event(path, _add_event("k-b", "记忆B", {"tag": "b"}))
    ledger.append_event(
        path,
        {
            "type": ledger.LEDGER_EVENT_RELATE,
            "memory_id": "m-a",
            "related_id": "m-b",
            "relation": "supports",
            "note": "A 支持 B",
        },
    )
    ledger.append_event(
        path,
        {
            "type": ledger.LEDGER_EVENT_INFERENCE,
            "key": "inf-1",
            "text": "推断1",
            "evidence": "来自A和B",
            "status": "confirmed",
        },
    )

    out1 = ledger.compact_ledger(path, snap)
    assert out1["snapshot_seq"] == 4

    ledger.append_event(path, _add_event("k-c", "记忆C", {"tag": "c"}))
    out2 = ledger.compact_ledger(path, snap)
    assert out2["snapshot_seq"] == 6

    ledger.append_event(path, _add_event("k-d", "记忆D", {"tag": "d"}))

    state = ledger.load_ledger_state(path, snap)
    add_keys = [a["key"] for a in state["adds"]]
    assert add_keys == ["k-a", "k-b", "k-c", "k-d"]
    assert [a["text"] for a in state["adds"]] == ["记忆A", "记忆B", "记忆C", "记忆D"]
    assert state["adds"][0]["meta"]["tag"] == "a"
    assert state["key_states"]["k-a"] == ledger.LEDGER_STATE_CURRENT
    assert state["key_states"]["k-b"] == ledger.LEDGER_STATE_CURRENT
    assert state["key_states"]["k-c"] == ledger.LEDGER_STATE_CURRENT
    assert state["key_states"]["k-d"] == ledger.LEDGER_STATE_CURRENT
    assert len(state["relations"]) == 1
    assert state["relations"][0]["note"] == "A 支持 B"
    assert "inf-1" in state["inferences"]
    assert state["inferences"]["inf-1"]["status"] == "confirmed"


def test_verify_ledger_passes_after_compact_and_catches_real_gap(tmp_path):
    """P0-6：压缩后 verify_ledger 正常通过；若后续真丢行仍能精确报出缺口。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    for i in range(3):
        ledger.append_event(path, _add_event(f"k-{i}", f"条目{i}"))
    ledger.compact_ledger(path, snap)

    v1 = ledger.verify_ledger(path)
    assert v1["ok"] is True
    assert v1["gaps"] == []
    assert v1["seq_max"] == 4

    v1_with_snap = ledger.verify_ledger(path, snapshot_path=snap)
    assert v1_with_snap["ok"] is True

    # 追加 3 条（seq 5, 6, 7），手工删掉中间的 seq 6
    e5 = ledger.append_event(path, _add_event("k-5", "条目5"))
    e6 = ledger.append_event(path, _add_event("k-6", "条目6"))
    e7 = ledger.append_event(path, _add_event("k-7", "条目7"))
    assert [e5["seq"], e6["seq"], e7["seq"]] == [5, 6, 7]

    v_clean = ledger.verify_ledger(path)
    assert v_clean["ok"] is True
    assert v_clean["gaps"] == []

    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if json.loads(ln).get("seq") != 6]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    v_gap = ledger.verify_ledger(path)
    assert v_gap["ok"] is False
    assert v_gap["gaps"] == [6]


def test_verify_ledger_rejects_forged_noncontiguous_snapshot_marker(tmp_path):
    """P0-6：非法 snapshot 标记（seq != snapshot_seq + 1）不得绕过缺口校验。"""
    path = tmp_path / "forged.jsonl"
    forged = {"type": ledger.LEDGER_EVENT_SNAPSHOT, "snapshot_seq": 5, "seq": 10}
    path.write_text(json.dumps(forged) + "\n", encoding="utf-8")
    v = ledger.verify_ledger(path)
    assert v["ok"] is False
    assert 9 in v["gaps"]


def test_compact_refuses_corrupted_snapshot_without_overwriting(tmp_path):
    """P0-6：已有快照校验和损坏时，二次压缩必须抛 ValueError 且不覆盖原快照与账本。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    ledger.append_event(path, _add_event("k-1", "旧记忆"))
    ledger.compact_ledger(path, snap)
    ledger.append_event(path, _add_event("k-2", "新记忆"))

    # 篡改快照校验和
    bad_snap = json.loads(snap.read_text(encoding="utf-8"))
    bad_snap["checksum"] = "0" * 64
    corrupted_text = json.dumps(bad_snap, ensure_ascii=False, indent=2)
    snap.write_text(corrupted_text, encoding="utf-8")
    ledger_before = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        ledger.compact_ledger(path, snap)

    assert snap.read_text(encoding="utf-8") == corrupted_text
    assert path.read_text(encoding="utf-8") == ledger_before


def test_concurrent_append_and_compact_preserves_all_events(tmp_path):
    """P0-6：多线程并发 append_event 与 compact_ledger，不丢任何已返回成功的事件、无重复 seq。"""
    path = tmp_path / "concurrent.jsonl"
    snap = tmp_path / "concurrent_snap.json"
    appended_keys = []
    appended_seqs = []
    rec_lock = threading.Lock()
    errors = []
    stop_compact = threading.Event()

    def writer(tid):
        try:
            for i in range(25):
                k = f"t{tid}-i{i}"
                rec = ledger.append_event(path, _add_event(k, f"内容-{k}"))
                with rec_lock:
                    appended_keys.append(k)
                    appended_seqs.append(rec["seq"])
        except Exception as exc:
            errors.append(("writer", tid, exc))

    def compactor():
        try:
            while not stop_compact.is_set():
                if path.exists():
                    ledger.compact_ledger(path, snap)
        except Exception as exc:
            errors.append(("compactor", exc))

    writers = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
    c_thread = threading.Thread(target=compactor)
    c_thread.start()
    for t in writers:
        t.start()
    for t in writers:
        t.join(timeout=30)
        assert not t.is_alive()
    stop_compact.set()
    c_thread.join(timeout=30)
    assert not c_thread.is_alive()

    assert errors == []
    assert len(appended_seqs) == len(set(appended_seqs)), "存在重复 seq"
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is True

    state = ledger.load_ledger_state(path, snap)
    stored_keys = {a["key"] for a in state["adds"]}
    assert set(appended_keys).issubset(stored_keys)
