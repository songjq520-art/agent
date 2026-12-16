# tests/test_ledger_seq_cache_20261206.py（A+B 第 5 包·杂项 5）
# 账本 append 改进程内缓存 last_seq 后必须守住的老规矩：
#   - 多线程并发 append（不带外部锁）seq 仍 1..N 连续、无重无缺；
#   - 缓存与文件不一致（外部写入方直接往文件里加了一行）时，
#     下一次 append 先按文件大小变化自检校准，不撞号；
#   - 校准后缓存与文件一致（verify_ledger 全绿）。

import json
import threading

from memory import ledger


def _event(i=0):
    return {"type": ledger.LEDGER_EVENT_TOUCH, "memory_ids": [f"m{i}"]}


def test_concurrent_append_seq_continuous(tmp_path):
    path = tmp_path / "events.jsonl"
    n_threads, per_thread = 8, 25
    errors = []

    def worker(tid):
        try:
            for i in range(per_thread):
                ledger.append_event(path, _event(tid * per_thread + i))
        except Exception as exc:  # pragma: no cover - 失败时把证据留下
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    total = n_threads * per_thread
    events, info = ledger.read_events(path)
    assert info["bad_lines"] == 0
    assert sorted(e["seq"] for e in events) == list(range(1, total + 1))
    assert ledger.verify_ledger(path)["ok"] is True


def test_append_recalibrates_after_external_write(tmp_path):
    """外部写入方绕过缓存直接往文件加一行（seq 跳到 99），
    下一次 append 必须校准到 100，不能按缓存里的旧值撞号。"""
    path = tmp_path / "events.jsonl"
    for i in range(3):
        rec = ledger.append_event(path, _event(i))
    assert rec["seq"] == 3

    # 模拟外部改动：直接往文件尾巴加一行 seq=99 的合法事件。
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": ledger.LEDGER_EVENT_TOUCH, "seq": 99}) + "\n")

    rec = ledger.append_event(path, _event(100))
    assert rec["seq"] == 100
    assert ledger.verify_ledger(path)["seq_max"] == 100


def test_append_after_compact_recalibrates(tmp_path):
    """压缩把账本截成一行 snapshot 标记后，后续 append 序号接着走、不断档。"""
    path = tmp_path / "events.jsonl"
    snap = tmp_path / "snapshot.json"
    for i in range(5):
        ledger.append_event(path, _event(i))
    ledger.compact_ledger(path, snap)
    rec = ledger.append_event(path, _event(99))
    # 快照截止 seq=5，标记行 seq=6，新事件必须是 7。
    assert rec["seq"] == 7
    state = ledger.load_ledger_state(path, snap)
    assert state["seq_max"] == 7
