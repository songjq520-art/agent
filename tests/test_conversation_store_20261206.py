# tests/test_conversation_store_20261206.py（A+B 根治第 1 包：会话持久化 + 长对话压缩）
# 2026-12-06：验 A1（会话按渠道/人分键落盘、重启可恢复、渠道身份
# 一路传到 ChatState.ask）+ A2（超阈值压缩：先经 save_turn 入口门
# flush 进长期记忆、再写 sessions.summary 并推进 summary_upto_seq、
# 原文不删、summarizer 返回空时不推进）。
# 全部离线、临时目录：不碰真库、不联网、不花钱（模型层打桩）。

import pytest

from config import BudgetTracker
from channels.message import InboundMessage
from channels.service import build_handler
from memory.conversation_store import (
    ConversationStore,
    conversation_key,
    key_for_inbound,
    session_meta_for_inbound,
    web_conversation_key,
)
from web.server import ChatState


def _turn(user_text, assistant_text):
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]


# ---------- ① 两表 CRUD + 键隔离 ----------


def test_key_shapes():
    assert conversation_key("qq", "c2c", sender_id="u1") == "qq:dm:u1"
    assert conversation_key("qq", "group", target_id="g1") == "qq:group:g1"
    assert web_conversation_key("abc123") == "web:conv:abc123"
    assert web_conversation_key(None) == "web:dm:local"


def test_store_crud_and_key_isolation(tmp_path):
    store = ConversationStore(db_path=tmp_path / "conversations.sqlite3")
    store.append_messages(
        "qq:dm:u1", _turn("甲的问题", "甲的回答"),
        meta={"channel": "qq", "chat_type": "c2c", "sender_id": "u1"},
    )
    store.append_messages(
        "qq:dm:u2", _turn("乙的问题", "乙的回答"),
        meta={"channel": "qq", "chat_type": "c2c", "sender_id": "u2"},
    )
    store.append_messages(
        "qq:group:g1", _turn("群里的问题", "群里的回答"),
        meta={"channel": "qq", "chat_type": "group", "chat_id": "g1"},
    )

    hist_u1 = store.history("qq:dm:u1")
    assert [m["content"] for m in hist_u1] == ["甲的问题", "甲的回答"]
    # 两个不同 sender 历史互不可见；群与私聊隔离
    assert [m["content"] for m in store.history("qq:dm:u2")] == ["乙的问题", "乙的回答"]
    assert [m["content"] for m in store.history("qq:group:g1")] == ["群里的问题", "群里的回答"]
    assert store.history("qq:dm:nobody") == []

    session = store.get_session("qq:dm:u1")
    assert session["channel"] == "qq"
    assert session["sender_id"] == "u1"
    assert session["msg_count"] == 2
    assert session["summary"] == ""
    assert session["summary_upto_seq"] == 0

    # seq 单调递增、跨轮连续
    store.append_messages("qq:dm:u1", _turn("甲的第二问", "甲的第二答"))
    seqs = [seq for seq, _ in store.history_with_seqs("qq:dm:u1")]
    assert seqs == [1, 2, 3, 4]


# ---------- ② 模拟重启恢复 ----------


def test_store_restore_after_reopen(tmp_path):
    db = tmp_path / "conversations.sqlite3"
    store = ConversationStore(db_path=db)
    for i in range(3):
        store.append_messages("qq:dm:u1", _turn(f"问题{i}", f"回答{i}"))
    store.update_summary("qq:dm:u1", "前情摘要", upto_seq=2)
    del store

    reopened = ConversationStore(db_path=db)
    ctx = reopened.restore_context("qq:dm:u1")
    assert ctx["summary"] == "前情摘要"
    assert ctx["summary_upto_seq"] == 2
    # 摘要之后的消息按序恢复（seq 3..6 = 第 2、3 轮）
    assert [m["content"] for m in ctx["messages"]] == ["问题1", "回答1", "问题2", "回答2"]
    assert ctx["seqs"] == [3, 4, 5, 6]
    # 原文全在表里（摘要不删原文）
    assert len(reopened.history("qq:dm:u1")) == 6


def test_update_summary_never_regresses_upto_seq(tmp_path):
    store = ConversationStore(db_path=tmp_path / "c.sqlite3")
    store.append_messages("qq:dm:u1", _turn("问", "答"))
    store.update_summary("qq:dm:u1", "新摘要", upto_seq=2)
    store.update_summary("qq:dm:u1", "旧摘要", upto_seq=1)
    session = store.get_session("qq:dm:u1")
    assert session["summary"] == "新摘要"
    assert session["summary_upto_seq"] == 2


# ---------- ChatState 接线用的假件 ----------


class FakeMemoryStore:
    """假长期记忆库：记录 save_turn 调用（压缩 flush 走入口门的证据）。"""

    def __init__(self):
        self.save_turn_calls = []  # [(messages, turn_id)]
        self.search_calls = []

    def search(self, prompt, top_k=5, reinforce=False, turn_id=None):
        self.search_calls.append(prompt)
        return []

    def note_context(self, memories):
        pass

    def save_turn(self, recent, turn_id=None):
        self.save_turn_calls.append(([dict(m) for m in recent], turn_id))
        return {}


def _fake_run_question_factory(captured):
    def fake_run_question(prompt, **kwargs):
        captured.append({
            "prompt": prompt,
            "messages": [dict(m) for m in (kwargs.get("messages") or [])],
            "summary_store": kwargs.get("summary_store"),
        })
        return {
            "mode": "real",
            "result": {"text": "假回答", "model": "fake-model",
                       "cost_usd": 0.0, "usage": None},
            "timings": {},
        }

    return fake_run_question


def _make_state(tmp_path, monkeypatch, captured, **state_kwargs):
    monkeypatch.setattr(
        "web.server.run_question", _fake_run_question_factory(captured)
    )
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    return ChatState(budget_tracker=tracker, **state_kwargs)


# ---------- ②′ ChatState 层重启恢复 + 落盘 ----------


def test_chatstate_persists_turns_and_restores_after_restart(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite3"
    key = "qq:dm:u1"
    captured = []
    state = _make_state(
        tmp_path, monkeypatch, captured,
        memory_store=FakeMemoryStore(),
        conversation_store=ConversationStore(db_path=db),
    )
    state.ask("第一问", conversation_key=key)
    state.ask("第二问", conversation_key=key)

    # 已完成轮次都落盘了
    store_check = ConversationStore(db_path=db)
    assert [m["content"] for m in store_check.history(key)] == [
        "第一问", "假回答", "第二问", "假回答",
    ]
    # 网页默认会话的历史没被渠道轮次污染
    assert store_check.history("web:dm:local") == []
    assert [m["content"] for m in state.messages] == []

    # 模拟重启：新 ChatState + 新 store 实例，首条消息时恢复历史
    captured2 = []
    state2 = _make_state(
        tmp_path, monkeypatch, captured2,
        memory_store=FakeMemoryStore(),
        conversation_store=ConversationStore(db_path=db),
    )
    state2.ask("第三问", conversation_key=key)
    sent_history = captured2[0]["messages"]
    assert [m["content"] for m in sent_history] == [
        "第一问", "假回答", "第二问", "假回答",
    ]


def test_chatstate_web_turns_persist_under_web_key(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite3"
    captured = []
    state = _make_state(
        tmp_path, monkeypatch, captured,
        memory_store=FakeMemoryStore(),
        conversation_store=ConversationStore(db_path=db),
    )
    state.ask("网页问题")
    store_check = ConversationStore(db_path=db)
    assert [m["content"] for m in store_check.history("web:dm:local")] == [
        "网页问题", "假回答",
    ]
    assert [m["content"] for m in state.messages] == ["网页问题", "假回答"]


# ---------- ③ 压缩（A2） ----------


def _long_turn(i):
    # 每轮约 40 个汉字 ≈ 80 token，几轮就过测试阈值
    return f"第{i}轮的问题" + "长" * 30, f"第{i}轮的回答" + "长" * 30


def test_session_compaction_flushes_via_save_turn_and_advances_upto(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite3"
    key = "qq:dm:u1"
    memory = FakeMemoryStore()
    summarizer_calls = []

    def fake_summarizer(turns, previous_summary):
        summarizer_calls.append(([dict(m) for m in turns], previous_summary))
        return "这是压缩摘要"

    captured = []
    state = _make_state(
        tmp_path, monkeypatch, captured,
        memory_store=memory,
        conversation_store=ConversationStore(db_path=db),
        summarizer=fake_summarizer,
        compact_token_limit=100,
        compact_keep_rounds=2,
    )
    for i in range(6):
        user_text, _ = _long_turn(i)
        state.ask(user_text, conversation_key=key)

    store_check = ConversationStore(db_path=db)
    session = store_check.get_session(key)
    # 摘要非空、upto_seq 推进过
    assert session["summary"] == "这是压缩摘要"
    assert session["summary_upto_seq"] > 0
    # 原文仍全在表里：6 轮 = 12 条一条不少
    assert len(store_check.history(key)) == 12
    # flush 走了 save_turn 入口门：有一笔 turn_id 以 compact: 开头、
    # 内容正是被摘要的那批最老消息
    compact_calls = [
        msgs for msgs, tid in memory.save_turn_calls
        if isinstance(tid, str) and tid.startswith("compact:")
    ]
    assert compact_calls, "压缩时没有经 save_turn 把要点 flush 进长期记忆"
    first_user, _ = _long_turn(0)
    assert any(m["content"] == first_user for m in compact_calls[0])
    # summarizer 确实被调用过，且拿到的是最老的那批
    assert summarizer_calls
    assert any(m["content"] == first_user for m in summarizer_calls[0][0])
    # 内存历史已被裁剪（只剩摘要之后的最近几轮）
    ctx = store_check.restore_context(key)
    assert ctx["summary"] == "这是压缩摘要"
    assert len(ctx["messages"]) < 12


def test_session_compaction_empty_summary_does_not_advance(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite3"
    key = "qq:dm:u1"
    captured = []
    state = _make_state(
        tmp_path, monkeypatch, captured,
        memory_store=FakeMemoryStore(),
        conversation_store=ConversationStore(db_path=db),
        summarizer=lambda turns, prev: "",
        compact_token_limit=100,
        compact_keep_rounds=2,
    )
    for i in range(4):
        user_text, _ = _long_turn(i)
        state.ask(user_text, conversation_key=key)

    session = ConversationStore(db_path=db).get_session(key)
    # summarizer 返回空：不许推进 upto_seq、不许写空摘要
    assert session["summary"] == ""
    assert session["summary_upto_seq"] == 0


# ---------- ④ 渠道身份传递 ----------


def _inbound(chat_type="c2c", sender="openid-1", target="openid-1"):
    return InboundMessage(
        id="evt-1",
        source=f"qq/{chat_type}",
        type="shier.message.received",
        time="2026-12-06T10:00:00+08:00",
        channel="qq",
        chat_type=chat_type,
        sender_id=sender,
        target_id=target,
        text="在吗",
        platform_msg_id="q-1",
        raw={},
    )


def test_key_for_inbound_dm_and_group():
    assert key_for_inbound(_inbound()) == "qq:dm:openid-1"
    group = _inbound(chat_type="group", sender="member-9", target="group-7")
    assert key_for_inbound(group) == "qq:group:group-7"
    meta = session_meta_for_inbound(group)
    assert meta["channel"] == "qq"
    assert meta["chat_type"] == "group"
    assert meta["chat_id"] == "group-7"
    assert meta["sender_id"] == "member-9"


def test_build_handler_passes_inbound_identity():
    seen = []

    def recording_callable(text, inbound=None):
        seen.append((text, inbound))
        return "回复"

    handler = build_handler(recording_callable)
    inbound = _inbound()
    assert handler(inbound) == "回复"
    assert seen[0][0] == "在吗"
    assert seen[0][1] is inbound
    assert key_for_inbound(seen[0][1]) == "qq:dm:openid-1"


def test_build_handler_still_supports_text_only_callable():
    handler = build_handler(lambda text: f"答:{text}")
    assert handler(_inbound()) == "答:在吗"


def test_chatstate_ask_via_inbound_uses_peer_key(tmp_path, monkeypatch):
    db = tmp_path / "conversations.sqlite3"
    captured = []
    state = _make_state(
        tmp_path, monkeypatch, captured,
        memory_store=FakeMemoryStore(),
        conversation_store=ConversationStore(db_path=db),
    )
    inbound = _inbound()
    result = state.ask(inbound.text, inbound=inbound)
    assert result["reply"] == "假回答"
    store_check = ConversationStore(db_path=db)
    session = store_check.get_session("qq:dm:openid-1")
    assert session is not None
    assert session["channel"] == "qq"
    assert session["sender_id"] == "openid-1"
    assert [m["content"] for m in store_check.history("qq:dm:openid-1")] == [
        "在吗", "假回答",
    ]


# ---------- P0-5：ConversationStore 事务回滚 / close / busy_timeout ----------


def test_conversation_store_append_messages_rolls_back_on_error(tmp_path):
    db = tmp_path / "conv_rollback.sqlite3"
    store = ConversationStore(db_path=db)
    try:
        key = "qq:dm:rb"
        with pytest.raises(TypeError):
            store.append_messages(
                key,
                [
                    {"role": "user", "content": "第1条会先插进去"},
                    {"role": "assistant", "content": object()},  # 不可 JSON 序列化
                ],
            )
        assert store._conn.in_transaction is False
        assert store.history(key) == []
        session = store.get_session(key)
        assert session["msg_count"] == 0

        # 紧接着写正常消息：不能把上面失败的第 1 条顺带提交出来
        store.append_messages(
            key,
            [
                {"role": "user", "content": "正常问题"},
                {"role": "assistant", "content": "正常回答"},
            ],
        )
        assert [m["content"] for m in store.history(key)] == ["正常问题", "正常回答"]
        assert store.get_session(key)["msg_count"] == 2
    finally:
        store.close()


def test_conversation_store_close_idempotent_and_busy_timeout(tmp_path):
    db = tmp_path / "conv_close.sqlite3"
    store = ConversationStore(db_path=db)
    with store._lock:
        timeout_val = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert timeout_val >= 5000
    store.append_messages("qq:dm:c1", [{"role": "user", "content": "hi"}])
    store.close()
    store.close()  # 幂等
    # Windows 上关闭后可直接删除 db / wal / shm 文件
    for suffix in ("", "-wal", "-shm"):
        p = tmp_path / f"conv_close.sqlite3{suffix}"
        if p.exists():
            p.unlink()
    assert not db.exists()

