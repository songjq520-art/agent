# tests/test_tone_router_accounting_20261211.py（T6：8 次满血查因与范围内小修）
#
# 覆盖口径：
#   - _judge_tone_with_router 补齐 accounting_caller / accounting_purpose，
#     让账本可查来源，同时不改 OrganizingModelRouter 主力模型档位（deepseek-v4-pro 不动）；
#   - 被 T4 门卫 drop / hold 的噪声不再触发 _schedule_turn_organize / 语气补标；
#   - 同一轮 (turn_id, memory_ids) 重复调度 _schedule_turn_organize 自动去重。

import json
import pytest

from memory.model_router import OrganizingModelRouter, PRIMARY_MODEL
from memory.sqlite_store import SQLiteStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(SQLiteStore, "_embed_text", lambda self, text: None)
    monkeypatch.setattr(
        SQLiteStore, "_ask_semantic_judge",
        lambda self, text, candidates, context=None: None,
    )
    monkeypatch.setattr(
        SQLiteStore, "_ask_importance_judge",
        lambda self, text, context=None: None,
    )
    return SQLiteStore(memory_dir=str(tmp_path / "memory"))


def test_tone_judge_passes_accounting_caller_and_keeps_primary_model(store):
    """补齐 caller/purpose 标注；绝不擅自改模型档位（仍走 PRIMARY_MODEL）。"""
    recorded_calls = []

    class _MockProvider:
        def __init__(self, model_name):
            self.model = model_name

        def chat_messages(self, messages, ledger="chat", thinking=None,
                          max_tokens=None, purpose="日常", caller=""):
            recorded_calls.append({
                "model": self.model,
                "purpose": purpose,
                "caller": caller,
            })
            return {
                "text": json.dumps({"tone": "serious", "evidence": "正常陈述"}, ensure_ascii=False),
                "model": self.model,
                "cost_usd": 0.0005,
            }

    router = OrganizingModelRouter(provider_factory=lambda m, bt=None: _MockProvider(m))
    store._organizing_router = router

    judged = store._judge_tone_with_router("我以后杯子放右边")
    assert judged is not None
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["model"] == PRIMARY_MODEL  # 档位策略未擅自改动
    assert recorded_calls[0]["caller"] == "memory.turn_organize.tone_judge"
    assert recorded_calls[0]["purpose"] == "日常"


def test_dropped_and_held_noise_never_triggers_turn_organize(store, monkeypatch):
    """门卫反转后，噪声（drop）与拿不准（hold）不产生 touched_ids，零触发语气补标。"""
    scheduled = []

    def _spy_schedule(self, memory_ids, turn_id=None):
        if memory_ids:
            scheduled.append((turn_id, list(memory_ids)))
        return None

    monkeypatch.setattr(SQLiteStore, "_schedule_turn_organize", _spy_schedule)

    for idx, noise in enumerate([
        "在吗，有点无聊",
        "帮我列一个周末出游清单",
        "还是长了，说简单点",
        "别再问我",
        "楼下新开了家小店看着挺热闹",  # hold
    ]):
        store.save_turn(
            [{"role": "user", "content": noise}, {"role": "assistant", "content": "好"}],
            turn_id=f"t-no-org-{idx}",
        )
    assert scheduled == []


def test_schedule_turn_organize_dedups_same_turn_and_ids(store, monkeypatch):
    """同一 turn_id + 同一批 memory_ids 重复调度时去重，不重复开线程/补标。"""
    launched = []

    class _DummyThread:
        def __init__(self, target=None, daemon=None, name=None):
            self._target = target

        def start(self):
            launched.append(True)

        def is_alive(self):
            return False

    monkeypatch.setattr("memory.sqlite_store.threading.Thread", _DummyThread)

    t1 = store._schedule_turn_organize(["m-1"], turn_id="turn-dup-1")
    t2 = store._schedule_turn_organize(["m-1"], turn_id="turn-dup-1")
    assert t1 is not None
    assert t2 is None
    assert len(launched) == 1
