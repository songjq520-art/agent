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
    """P0-6：压缩后带 snapshot_path 的 verify_ledger 正常通过；不传 snapshot_path 不得盲信 ok；
    若后续真丢行仍能精确报出缺口。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    for i in range(3):
        ledger.append_event(path, _add_event(f"k-{i}", f"条目{i}"))
    ledger.compact_ledger(path, snap)

    # B2：含 snapshot 标记却未提供 snapshot_path 时不得 ok
    v_no_snap = ledger.verify_ledger(path)
    assert v_no_snap["ok"] is False

    v1_with_snap = ledger.verify_ledger(path, snapshot_path=snap)
    assert v1_with_snap["ok"] is True
    assert v1_with_snap["gaps"] == []
    assert v1_with_snap["seq_max"] == 4

    # 追加 3 条（seq 5, 6, 7），手工删掉中间的 seq 6
    e5 = ledger.append_event(path, _add_event("k-5", "条目5"))
    e6 = ledger.append_event(path, _add_event("k-6", "条目6"))
    e7 = ledger.append_event(path, _add_event("k-7", "条目7"))
    assert [e5["seq"], e6["seq"], e7["seq"]] == [5, 6, 7]

    v_clean = ledger.verify_ledger(path, snapshot_path=snap)
    assert v_clean["ok"] is True
    assert v_clean["gaps"] == []

    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if json.loads(ln).get("seq") != 6]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    v_gap = ledger.verify_ledger(path, snapshot_path=snap)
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


# ---------- P0-6 补修：B1 两写间崩溃幂等重试 / B2 标记-快照真校验 / B4 缺口拒压 ----------


def test_b1_crash_between_snapshot_and_ledger_write_retry_is_idempotent(
    tmp_path, monkeypatch
):
    """P0-6 B1：首次压缩写完快照后、重写账本前崩溃，重试（含新事件）不得重复历史。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    ledger.append_event(path, _add_event("k-1", "历史1"))
    ledger.append_event(path, _add_event("k-2", "历史2"))
    ledger.append_event(
        path,
        {
            "type": ledger.LEDGER_EVENT_RELATE,
            "memory_id": "m1",
            "related_id": "m2",
            "relation": "supports",
            "note": "关系1",
        },
    )
    ledger_before_crash = path.read_text(encoding="utf-8")

    real_atomic = ledger._atomic_write_text

    def crash_on_ledger_rewrite(target, content):
        if str(target) == str(path):
            raise OSError("simulated crash between snapshot and ledger write")
        return real_atomic(target, content)

    monkeypatch.setattr(ledger, "_atomic_write_text", crash_on_ledger_rewrite)
    with pytest.raises(OSError, match="simulated crash"):
        ledger.compact_ledger(path, snap)

    # 快照已落盘，原账本尚未重写
    assert snap.exists()
    assert path.read_text(encoding="utf-8") == ledger_before_crash

    # 恢复后追加一条新事件再重试压缩
    monkeypatch.setattr(ledger, "_atomic_write_text", real_atomic)
    ledger.append_event(path, _add_event("k-4", "崩溃后新事件"))

    out = ledger.compact_ledger(path, snap)
    assert out["snapshot_seq"] == 4
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is True

    state = ledger.load_ledger_state(path, snap)
    assert [a["key"] for a in state["adds"]] == ["k-1", "k-2", "k-4"]
    assert len(state["relations"]) == 1


def test_b1_second_compaction_crash_between_writes_retry_no_duplicates(
    tmp_path, monkeypatch
):
    """P0-6 B1：二次压缩在快照写完后、账本重写前崩溃，重试不重复且不丢新事件。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"

    ledger.append_event(path, _add_event("k-1", "一"))
    ledger.append_event(path, _add_event("k-2", "二"))
    ledger.compact_ledger(path, snap)
    ledger.append_event(path, _add_event("k-3", "三"))

    real_atomic = ledger._atomic_write_text

    def crash_on_ledger_rewrite(target, content):
        if str(target) == str(path):
            raise OSError("simulated crash on 2nd compact")
        return real_atomic(target, content)

    monkeypatch.setattr(ledger, "_atomic_write_text", crash_on_ledger_rewrite)
    with pytest.raises(OSError, match="simulated crash on 2nd compact"):
        ledger.compact_ledger(path, snap)

    # 崩溃态下账本标记与快照尚未同步，verify 不得报 ok
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False

    monkeypatch.setattr(ledger, "_atomic_write_text", real_atomic)
    ledger.append_event(path, _add_event("k-4", "四"))
    out = ledger.compact_ledger(path, snap)
    assert out["snapshot_seq"] == 5
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is True

    state = ledger.load_ledger_state(path, snap)
    assert [a["key"] for a in state["adds"]] == ["k-1", "k-2", "k-3", "k-4"]


def test_b2_verify_ledger_rejects_forged_empty_and_mismatched_snapshot(tmp_path):
    """P0-6 B2：伪造标记、缺 checksum、空快照、seq/内容不一致、非法位置标记一律不得 ok。"""
    # 1. 伪造标记（无 snapshot_path / 无 snapshot_checksum）
    forged_path = tmp_path / "forged_marker.jsonl"
    forged_snap = tmp_path / "forged_snap.json"
    forged_marker = {"type": ledger.LEDGER_EVENT_SNAPSHOT, "snapshot_seq": 5, "seq": 6}
    forged_path.write_text(json.dumps(forged_marker) + "\n", encoding="utf-8")
    assert ledger.verify_ledger(forged_path)["ok"] is False
    assert ledger.verify_ledger(forged_path, snapshot_path=forged_snap)["ok"] is False
    ledger.write_snapshot(forged_snap, {"adds": []}, 5)
    assert ledger.verify_ledger(forged_path, snapshot_path=forged_snap)["ok"] is False

    # 2. 正常压缩基线，然后逐类破坏快照
    path = tmp_path / "real.jsonl"
    snap = tmp_path / "real_snap.json"
    ledger.append_event(path, _add_event("k-1", "真相1"))
    ledger.append_event(path, _add_event("k-2", "真相2"))
    ledger.compact_ledger(path, snap)
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is True
    good_snap_text = snap.read_text(encoding="utf-8")
    good_ledger_text = path.read_text(encoding="utf-8")

    # 2a. 0 字节空快照
    snap.write_text("", encoding="utf-8")
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False

    # 2b. 空 JSON 对象 / 缺必需字段（即使 checksum 合法）
    snap.write_text("{}", encoding="utf-8")
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False
    minimal = {"snapshot_seq": 2}
    minimal["checksum"] = ledger.snapshot_checksum(minimal)
    snap.write_text(json.dumps(minimal), encoding="utf-8")
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False

    # 2c. 用同 snapshot_seq 的空内容合法快照掉包（内容与标记 checksum 不一致）
    ledger.write_snapshot(snap, {}, 2)
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False
    # 且此时二次压缩也必须拒绝，不覆盖账本与快照
    swapped_snap_text = snap.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        ledger.compact_ledger(path, snap)
    assert snap.read_text(encoding="utf-8") == swapped_snap_text
    assert path.read_text(encoding="utf-8") == good_ledger_text

    # 2d. 篡改快照中记忆内容并重算 checksum（与标记 snapshot_checksum 不一致）
    tampered = json.loads(good_snap_text)
    tampered["adds"][0]["text"] = "被掉包的假记忆"
    body = {k: v for k, v in tampered.items() if k != "checksum"}
    tampered["checksum"] = ledger.snapshot_checksum(body)
    snap.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False

    # 2e. 篡改快照 snapshot_seq 并重算 checksum
    wrong_seq = json.loads(good_snap_text)
    wrong_seq["snapshot_seq"] = 99
    body = {k: v for k, v in wrong_seq.items() if k != "checksum"}
    wrong_seq["checksum"] = ledger.snapshot_checksum(body)
    snap.write_text(json.dumps(wrong_seq, ensure_ascii=False), encoding="utf-8")
    assert ledger.verify_ledger(path, snapshot_path=snap)["ok"] is False

    # 2f. 账本中间插入伪造 snapshot 标记（非首条）
    snap.write_text(good_snap_text, encoding="utf-8")
    mid_path = tmp_path / "mid_marker.jsonl"
    ledger.append_event(mid_path, _add_event("m-1", "正常1"))
    good_snap = json.loads(good_snap_text)
    mid_marker = {
        "type": ledger.LEDGER_EVENT_SNAPSHOT,
        "snapshot_seq": 1,
        "snapshot_checksum": good_snap["checksum"],
        "seq": 2,
    }
    with open(mid_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(mid_marker) + "\n")
    assert ledger.verify_ledger(mid_path, snapshot_path=snap)["ok"] is False


def test_b2_production_verify_callers_pass_snapshot_path(tmp_path, monkeypatch):
    """P0-6 B2：生产三处 verify_ledger 调用（startup_recovery / recovery_health_recheck /
    StoreSelfCheck.verify_backup）均必须传入 snapshot_path，能识别真快照并拦截伪造标记。"""
    import numpy as np
    from memory.sqlite_store import SQLiteStore
    from memory.store_self_check import _StoreSelfCheckAdapter

    monkeypatch.setattr(
        SQLiteStore,
        "_embed_text",
        lambda self, text: np.array([1.0, 0.0], dtype="float32"),
    )
    store = SQLiteStore(memory_dir=str(tmp_path / "mem"))
    try:
        # 1. 伪造 snapshot 标记且无对应快照 -> 三处生产 verify 全判 False
        forged = {
            "type": ledger.LEDGER_EVENT_SNAPSHOT,
            "snapshot_seq": 5,
            "snapshot_checksum": "f" * 64,
            "seq": 6,
        }
        store.ledger_path.write_text(json.dumps(forged) + "\n", encoding="utf-8")

        rec = store.startup_recovery()
        assert rec["verify"]["ok"] is False

        health = store.recovery_health_recheck()
        assert (health.get("recovery") or {}).get("verify", {}).get("ok") is False

        backup_check = _StoreSelfCheckAdapter(store).verify_backup()
        assert backup_check["ok"] is False

        # 2. 在独立测试数据上做合法压缩（写入 store 临时目录）-> 三处 verify 均识别一致
        store.ledger_path.unlink()
        ledger._invalidate_last_seq_cache(store.ledger_path)
        ledger.append_event(store.ledger_path, _add_event("k-ok", "测试有效记录"))
        ledger.compact_ledger(store.ledger_path, store.snapshot_path)

        rec_ok = store.startup_recovery()
        assert rec_ok["verify"]["ok"] is True

        health_ok = store.recovery_health_recheck()
        assert (health_ok.get("recovery") or {}).get("verify", {}).get("ok") is True

        backup_ok = _StoreSelfCheckAdapter(store).verify_backup()
        assert backup_ok["ok"] is True
    finally:
        store.close()


def test_b4_compact_rejects_ledger_gaps_without_truncating_or_touching_files(tmp_path):
    """P0-6 B4：压缩前验账本缺口；有缺口时拒绝压缩、不截断、不修改原账本与原快照。"""
    # 1. 普通账本中间缺 seq=2，且带末尾半行残行：拒绝且不截断、不丢证据
    path = tmp_path / "gap.jsonl"
    snap = tmp_path / "gap_snap.json"
    for i in range(3):
        ledger.append_event(path, _add_event(f"k-{i+1}", f"内容{i+1}"))
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if json.loads(ln).get("seq") != 2]
    raw_with_gap_and_tail = "\n".join(kept) + '\n{"type": "add", "half'
    path.write_text(raw_with_gap_and_tail, encoding="utf-8")

    with pytest.raises(ValueError, match="缺口"):
        ledger.compact_ledger(path, snap)
    assert path.read_text(encoding="utf-8") == raw_with_gap_and_tail
    assert not snap.exists()

    # 2. 缺首条 seq=1
    path_missing_first = tmp_path / "gap_first.jsonl"
    snap_missing_first = tmp_path / "gap_first_snap.json"
    ev2 = {"type": ledger.LEDGER_EVENT_ADD, "key": "k2", "text": "缺首条", "seq": 2}
    raw_missing_first = json.dumps(ev2, ensure_ascii=False) + "\n"
    path_missing_first.write_text(raw_missing_first, encoding="utf-8")
    with pytest.raises(ValueError, match="缺口"):
        ledger.compact_ledger(path_missing_first, snap_missing_first)
    assert path_missing_first.read_text(encoding="utf-8") == raw_missing_first
    assert not snap_missing_first.exists()

    # 3. 合法压缩后新事件出现缺口：拒绝二次压缩，原账本与原快照逐字不变
    path2 = tmp_path / "gap_after_compact.jsonl"
    snap2 = tmp_path / "gap_after_compact_snap.json"
    ledger.append_event(path2, _add_event("a", "A"))
    ledger.append_event(path2, _add_event("b", "B"))
    ledger.compact_ledger(path2, snap2)
    ledger.append_event(path2, _add_event("c", "C"))
    ledger.append_event(path2, _add_event("d", "D"))
    ledger.append_event(path2, _add_event("e", "E"))

    lines2 = path2.read_text(encoding="utf-8").splitlines()
    # 删掉 seq=5（marker 是 seq=3，c=4, d=5, e=6）
    kept2 = [ln for ln in lines2 if json.loads(ln).get("seq") != 5]
    raw2 = "\n".join(kept2) + "\n"
    path2.write_text(raw2, encoding="utf-8")
    snap2_before = snap2.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="缺口"):
        ledger.compact_ledger(path2, snap2)
    assert path2.read_text(encoding="utf-8") == raw2
    assert snap2.read_text(encoding="utf-8") == snap2_before

