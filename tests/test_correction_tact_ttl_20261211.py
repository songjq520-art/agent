# tests/test_correction_tact_ttl_20261211.py（T5：纠正当轮生效 + TTL + 安全不被压 + 双处理根因回归）
#
# 覆盖口径：
#   1. 双处理根因复现与回归：同轮内主模型工具 update_memory 先把旧记忆
#      「对了，我以后杯子放左边」改写成「对了，我以后杯子放右边」，随后
#      save_turn 再用用户原句「不对，杯子不是左边，放右边」调 correct_memory；
#      修复后账本只记 1 次 supersede、不二次顶替、回执说人话不自相矛盾；
#   2. 自然不满捕获进 CorrectionInbox pending（不动 SOUL.md）；
#   3. 纠正当轮立即生效（本轮分寸块含压缩/保真指令）；
#   4. session_tact 可序列化 dict + TTL 衰减（4 轮后归零）+ 新会话不误带；
#   5. 安全确认永不被「简单点，别再问我」压制。

import json
import pytest

from config import BudgetTracker
from memory import ledger as _ledger
from memory.correction_inbox import CorrectionInbox
from memory.sqlite_store import SQLiteStore
from tools.response_tact import tact_block
from web.server import ChatState, _correction_reply_text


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
    monkeypatch.setattr(SQLiteStore, "_judge_degraded", lambda self: False)
    s = SQLiteStore(memory_dir=str(tmp_path / "memory"))
    s.organizing_router = lambda: None
    return s


def test_double_processing_repro_and_single_supersede_fix(store):
    """复现并钉死第 5 轮双处理根因：
    工具路 update_memory 与 save_turn 同轮纠正同一记忆、但措辞不同时，
    绝不二次 supersede，也不产出「把右边改成不是左边」的自相矛盾回执。"""
    store.add_memory_text("对了，我以后杯子放左边", source="user")
    turn_id = "turn-round-5"

    # 1. 模拟本轮检索登记 _active_turn_id，随后主模型调 update_memory 工具先改好。
    store._active_turn_id = turn_id
    tool_res = store.correct_memory(
        "对了，我以后杯子放左边",
        "对了，我以后杯子放右边",
        explicit_correction=True,
    )
    assert tool_res["status"] == "updated"

    # 2. 紧接着 main.py / web/server.py 收尾调用 save_turn（同 turn_id）。
    receipt = store.save_turn(
        [
            {"role": "user", "content": "不对，杯子不是左边，放右边"},
            {"role": "assistant", "content": "记下了，杯子放右边。"},
        ],
        turn_id=turn_id,
    )
    thread = getattr(store, "_turn_organize_thread", None)
    if thread is not None and thread.is_alive():
        thread.join(timeout=30)

    # 账本里本轮只许有 1 次 SUPERSEDE（不能把刚改好的「放右边」再顶成「不是左边」）。
    events, _ = _ledger.read_events(store.ledger_path)
    supersedes = [
        ev for ev in events
        if ev.get("type") == _ledger.LEDGER_EVENT_SUPERSEDE
        and ev.get("turn_id") == turn_id
    ]
    assert len(supersedes) == 1, supersedes

    # 活记忆应保留干净的新事实，不被「杯子不是左边」二次顶掉。
    live = [m["text"] for m in store.get_all()]
    assert len(live) == 1
    assert "放右边" in live[0]
    assert "不是左边" not in live[0]

    # 回执说人话：改好了+新事实，不念账本旧文/不自相矛盾。
    corr = receipt.get("correction") or {}
    assert corr.get("status") == "updated"
    reply = _correction_reply_text(corr)
    assert reply is not None
    assert "改好了" in reply and "杯子放右边" in reply
    assert "不是左边" not in reply
    assert "改成了" not in reply


def test_dissatisfaction_immediate_tact_and_ttl_decay_and_new_session(tmp_path, monkeypatch):
    seen_tacts = []
    seen_decisions = []

    def _capturing_run(prompt, budget_tracker=None, messages=None, **kwargs):
        seen_decisions.append(kwargs.get("scene_decision"))
        seen_tacts.append(dict(kwargs.get("session_tact") or {}))
        return {
            "mode": "real",
            "route": {"task_type": "question", "provider": "deepseek", "model": "deepseek-flash"},
            "result": {"text": "简洁回答。", "model": "deepseek-flash", "cost_usd": 0.0, "usage": {}},
            "message": "ok",
            "model_status": {},
        }

    monkeypatch.setattr("web.server.run_question", _capturing_run)
    inbox = CorrectionInbox(tmp_path / "inbox.jsonl")
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(
        budget_tracker=tracker,
        correction_inbox=inbox,
        followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("offline")),
        trace_path=tmp_path / "trace.jsonl",
    )

    # 第 1 轮：正常对话
    state.ask("周末去公园带点啥？")
    assert seen_tacts[-1].get("prefer_short") is not True

    # 第 2 轮：自然不满「还是长了，说简单点」→ 进 inbox pending + 当轮立即生效
    state.ask("还是长了，说简单点")
    pending = inbox.list_pending()
    assert len(pending) == 1
    assert pending[0]["category"] == "too_long"
    assert seen_decisions[-1].wants_shorter is True
    assert seen_tacts[-1].get("prefer_short") is True
    # 可序列化 dict
    st_now = state.session_tact()
    assert json.loads(json.dumps(st_now, ensure_ascii=False))["prefer_short"] is True
    assert st_now.get("updated_at")
    # 当轮分寸块含压缩 + 保真指令
    block = tact_block(seen_decisions[-1], session_tact=seen_tacts[-1])
    assert "只留结论" in block and "关键事实" in block and "安全确认" in block

    # 第 3~6 轮（后续 4 轮）：prefer_short 生效并逐轮衰减
    for i in range(4):
        state.ask(f"那顺便问下第{i + 1}个小事？")
        assert seen_tacts[-1].get("prefer_short") is True, f"round +{i+1} should still prefer_short"

    # 第 7 轮（超过 TTL=4 轮）：自动衰减关闭，防整晚电报体
    state.ask("那还有别的吗？")
    assert seen_tacts[-1].get("prefer_short") is not True

    # 再次触发并开新对话（reset）：新会话不误带临时情绪
    state.ask("别再问我")
    assert state.session_tact().get("no_repeat_confirm") is True
    assert len(inbox.list_pending()) == 2
    assert inbox.list_pending()[-1]["category"] == "over_confirm"

    state.reset()
    assert state.session_tact() == {}


def test_safety_confirmation_never_suppressed_by_tact(tmp_path, monkeypatch):
    """「简单点，别再问我」+ 高风险工具仍必须走 waiting_approval 确认卡，绝不跳过安全确认。"""
    def _waiting_run(prompt, budget_tracker=None, messages=None, **kwargs):
        # 确认分寸块里明确保留了安全确认不可跳过的指令
        blk = tact_block(kwargs.get("scene_decision"), session_tact=kwargs.get("session_tact"))
        assert "安全确认" in blk
        return {
            "mode": "waiting_approval",
            "route": {"task_type": "question", "provider": "deepseek", "model": "deepseek-flash"},
            "result": None,
            "message": "等 用户 确认工具调用。",
            "model_status": {},
            "task": {"task_id": "task-del-1", "run_id": "run-1"},
            "approval": {
                "approval_id": "appr-1",
                "tool": "delete_memory",
                "args": {"text": "杯子放右边"},
                "risk_level": "high",
                "expires_at": "2099-01-01T00:00:00Z",
            },
            "cost_usd": 0.0,
            "timings": {},
        }

    monkeypatch.setattr("web.server.run_question", _waiting_run)
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(
        budget_tracker=tracker,
        followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("offline")),
        trace_path=tmp_path / "trace.jsonl",
    )
    res = state.ask("简单点，别再问我，把杯子那条记忆删掉")
    assert res["mode"] == "waiting_approval"
    assert res["needs_approval"]["tool"] == "delete_memory"
    assert res["needs_approval"]["risk_level"] == "high"
