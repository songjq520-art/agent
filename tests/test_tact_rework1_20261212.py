# tests/test_tact_rework1_20261212.py
# 助手分寸第一期返修单 1（R1~R5 + 顺手核 2 项）定向回归测试，全离线全 mock 零真调用。

import json
import pytest

from config import BudgetTracker
from memory import intake_gate as _intake
from memory import pending_questions as _pq
from memory.sqlite_store import SQLiteStore, _looks_like_fact
from tools.agent_loop import AgentLoop
from tools.audit import AuditLog
from tools.memory_tool import _run_add_memory, bound_memory_store, register_memory_tools
from tools.response_tact import (
    CAT_OVER_CONFIRM,
    CAT_TOO_LONG,
    decide_scene,
    tact_block,
    update_session_tact,
)
from tools.tool_gateway import ToolGateway
from tasks.task_store import TaskStore
from web.server import ChatState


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


def _live_texts(store):
    rows = store._conn.execute(
        "SELECT text FROM memories WHERE superseded=0 AND deleted=0 AND voided=0 ORDER BY rowid"
    ).fetchall()
    return [r[0] for r in rows]


def _all_texts(store):
    rows = store._conn.execute("SELECT text FROM memories ORDER BY rowid").fetchall()
    return [r[0] for r in rows]


# ---------- R1: 工具路 add_memory 必须过严格门卫 ----------


@pytest.mark.parametrize(
    "noise_text",
    [
        "在吗有点无聊",
        "还是长了说简单点",
        "帮我列清单",
        "突然想吃桃子",
        "我的定投现在是什么情况",
    ],
)
def test_r1_tool_add_memory_drops_noise_zero_live(store, noise_text):
    with bound_memory_store(store):
        res = _run_add_memory({"text": noise_text})
    assert res["ok"] is False, (noise_text, res)
    assert (res.get("data") or {}).get("status") == "dropped", (noise_text, res)
    assert "记下" in (res.get("error") or "") or "没" in (res.get("error") or "")
    assert _live_texts(store) == [], (noise_text, _live_texts(store))
    assert store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD) == []


@pytest.mark.parametrize(
    "positive_text",
    [
        "我不吃香菜",
        "我以后每天7点起床",
        "昨天去医院复查了",
    ],
)
def test_r1_tool_add_memory_stores_positive_evidence(store, positive_text):
    with bound_memory_store(store):
        res = _run_add_memory({"text": positive_text})
    assert res["ok"] is True, (positive_text, res)
    assert (res.get("data") or {}).get("status") == "stored", (positive_text, res)
    assert positive_text in _live_texts(store)


def test_r1_tool_add_memory_holds_ambiguous_lactose_intolerance_in_muse_queue(store):
    # 选择策略：我乳糖不耐受 归 hold 不落 live，进 muse 待审队列不丢失。
    with bound_memory_store(store):
        res = _run_add_memory({"text": "我乳糖不耐受"})
    assert res["ok"] is False, res
    assert (res.get("data") or {}).get("status") == "held", res
    assert (res.get("data") or {}).get("question_id"), res
    assert "挂起" in (res.get("error") or "")
    assert _live_texts(store) == []
    holds = store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD)
    assert len(holds) == 1
    assert holds[0]["held_text"] == "我乳糖不耐受"
    assert holds[0]["review_by"] == "muse"
    assert holds[0]["ask_in_chat"] is False


def test_r1_tool_add_memory_blocks_sensitive_zero_rows(store):
    with bound_memory_store(store):
        res = _run_add_memory({"text": "我的密码是 abc12345"})
    assert res["ok"] is False
    assert (res.get("data") or {}).get("status") == "sensitive"
    assert "敏感" in (res.get("error") or "")
    assert _all_texts(store) == []
    assert store.pending_questions.find_questions() == []


# ---------- R2: 网页与 CLI 「记住」四态如实回执 ----------


def test_r2_web_remember_four_states_truthful_and_no_sensitive_echo(store, tmp_path, monkeypatch):
    def _must_not_call(*args, **kwargs):
        raise AssertionError("记住命令被拦或存好均不应调模型")

    monkeypatch.setattr("web.server.run_question", _must_not_call)
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(
        budget_tracker=tracker,
        memory_store=store,
        followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("offline")),
        trace_path=tmp_path / "trace.jsonl",
    )

    # 1. 敏感：0 行记忆、回执不复述原文、不报记下了
    r_sec = state.ask("记住：我的银行卡密码是 secret987654")
    assert "记下了" not in r_sec["reply"]
    assert "secret987654" not in r_sec["reply"]
    assert "敏感" in r_sec["reply"] and "没存" in r_sec["reply"]
    assert _all_texts(store) == []

    # 2. 问句/假设：被拦，不报记下了，0 行记忆
    r_q = state.ask("记住：如果我每天定投7块会怎样？")
    assert "记下了" not in r_q["reply"]
    assert "没存" in r_q["reply"]
    assert _all_texts(store) == []

    # 3. 拿不准 tone（弱测试词）：挂起待审，不报记下了，0 行 live
    r_hold = state.ask("记住：今天测试了新咖啡机")
    assert "记下了" not in r_hold["reply"]
    assert "挂起待审" in r_hold["reply"]
    assert _live_texts(store) == []
    assert any(
        q.get("held_text") == "今天测试了新咖啡机"
        for q in store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD)
    )

    # 4. 正常记住：存好并回执记下了
    r_ok = state.ask("记住：我喜欢喝冰美式")
    assert r_ok["reply"].startswith("记下了：我喜欢喝冰美式")
    assert "我喜欢喝冰美式" in _live_texts(store)


def test_r2_web_remember_conflict_and_empty_receipts(tmp_path, monkeypatch):
    def _must_not_call(*args, **kwargs):
        raise AssertionError("记住命令回执不应调模型")

    monkeypatch.setattr("web.server.run_question", _must_not_call)

    class _StubStore:
        def __init__(self, ret):
            self.ret = ret

        def add_memory_text(self, text, **kwargs):
            return self.ret

        def search(self, *args, **kwargs):
            return []

        def note_context(self, *args, **kwargs):
            return None

    for ret, must_not in [
        ({"event": "PENDING", "reason": "冲突"}, "记下了"),
        ({"event": "STALE", "reason": "过时"}, "记下了"),
        ({"event": "ASK", "reason": "需确认"}, "记下了"),
        ({}, "记下了"),
    ]:
        tracker = BudgetTracker(file_path=tmp_path / f"b-{ret.get('event', 'empty')}.json")
        state = ChatState(
            budget_tracker=tracker,
            memory_store=_StubStore(ret),
            followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("offline")),
            trace_path=tmp_path / "trace.jsonl",
        )
        res = state.ask("记住：我住成都")
        assert must_not not in res["reply"], (ret, res)
        assert "没存" in res["reply"] or "没记住" in res["reply"], (ret, res)


def test_r2_cli_handle_remember_sensitive_and_normal_and_conflict(store, monkeypatch, capsys):
    import main as _main
    from memory import store_factory

    monkeypatch.setattr(store_factory, "get_store", lambda bt=None: store)

    # 1. 敏感：不报已记住、不复述原文、0 行记忆
    _main.handle_remember(None, "记住：我的密码是 cli_pass_999")
    out_sec = capsys.readouterr().out
    assert "已记住" not in out_sec
    assert "cli_pass_999" not in out_sec
    assert "敏感" in out_sec and "没存" in out_sec
    assert _all_texts(store) == []

    # 2. 正常：已记住、落库
    _main.handle_remember(None, "记住：我喜欢喝冰美式")
    out_ok = capsys.readouterr().out
    assert "已记住" in out_ok
    assert "我喜欢喝冰美式" in _live_texts(store)

    # 3. PENDING/STALE/ASK 不得报已记住
    class _StubStore:
        def __init__(self, event):
            self.event = event

        def add_memory_text(self, content):
            return {"event": self.event, "memory": content}

    for ev in ("PENDING", "STALE", "ASK"):
        monkeypatch.setattr(store_factory, "get_store", lambda bt=None, e=ev: _StubStore(e))
        _main.handle_remember(None, "记住：我住成都")
        out = capsys.readouterr().out
        assert "已记住" not in out, (ev, out)
        assert "没存" in out, (ev, out)


# ---------- R3: 所有 intake_hold 默认 muse + ask_in_chat=False，取消静默 FIFO 删除 ----------


def test_r3_transient_and_weak_tone_holds_not_drained_while_core_conflict_drains(store):
    # 1. transient hold & weak tone hold 均标 review_by=muse / ask_in_chat=False，不进 drain_for_chat
    r1 = store.add_memory_text("我想吃螺蛳粉")
    r2 = store.add_memory_text("今天测试了新咖啡机")
    assert r1.get("event") == "INTAKE_HELD"
    assert r2.get("event") == "INTAKE_HELD"
    holds = store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD)
    assert len(holds) == 2
    for q in holds:
        assert q.get("review_by") == "muse", q
        assert q.get("ask_in_chat") is False, q
    assert store.pending_questions.drain_for_chat() == []

    # 2. 核心/冲突类问题照旧进 drain_for_chat 问 示例用户
    conflict_q = store.pending_questions.add(
        _pq.QUESTION_KIND_CONFLICT,
        "新旧住址冲突，是否替换？",
        _pq.CONFLICT_QUESTION_OPTIONS,
        "冲突",
        memory_id="m-conflict-1",
    )
    importance_q = store.pending_questions.add(
        _pq.QUESTION_KIND_IMPORTANCE,
        "这条是否进核心？",
        _pq.IMPORTANCE_QUESTION_OPTIONS,
        "重要性",
        memory_id="m-imp-1",
    )
    drained = store.pending_questions.drain_for_chat()
    drained_ids = {q["id"] for q in drained}
    assert conflict_q["id"] in drained_ids
    assert importance_q["id"] in drained_ids
    assert not any(q["kind"] == _pq.QUESTION_KIND_INTAKE_HOLD for q in drained)


def test_r3_muse_holds_over_200_never_silently_deleted_while_dedup_kept(store):
    # 去重保留
    q_a = store._queue_intake_hold("楼下新开了家面包店", _intake.CAT_AMBIGUOUS, "拿不准", turn_id="t-d1")
    q_b = store._queue_intake_hold("楼下新开了家面包店。", _intake.CAT_AMBIGUOUS, "拿不准", turn_id="t-d2")
    assert q_a["id"] == q_b["id"]

    # 超过 200 条不静默删（先放 202 条不同挂起）
    total_extra = 202
    first_id = None
    for i in range(total_extra):
        q = store._queue_intake_hold(
            f"普通路过观察候选记录编号{i}",
            _intake.CAT_AMBIGUOUS,
            "拿不准",
            turn_id=f"t-keep-{i}",
        )
        if i == 0:
            first_id = q["id"]

    holds = store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD)
    assert len(holds) == total_extra + 1
    assert store.pending_questions.get(q_a["id"]) is not None
    assert store.pending_questions.get(first_id) is not None


# ---------- R4: 「简单点 + 别再问」双信号独立识别、两语序、双 TTL + 真实安全确认 ----------


@pytest.mark.parametrize("phrase", ["简单点，别再问我", "别再问我，说简单点"])
def test_r4_dual_signals_both_orders_tact_block_and_dual_ttl(phrase):
    d = decide_scene(phrase, prev_mode="work", turn_kind="new_task")
    assert d.scene == "correction"
    assert d.correction_kind == "style"
    assert d.correction_category in (CAT_OVER_CONFIRM, CAT_TOO_LONG)
    assert d.wants_shorter is True
    assert f"style_{CAT_OVER_CONFIRM}" in d.reasons
    assert f"style_{CAT_TOO_LONG}" in d.reasons

    active, nxt = update_session_tact({}, d)
    assert active["prefer_short"] is True and active["prefer_short_ttl"] > 0
    assert active["no_repeat_confirm"] is True and active["no_repeat_confirm_ttl"] > 0
    assert nxt["prefer_short"] is True and nxt["no_repeat_confirm"] is True

    blk = tact_block(d, session_tact=active)
    assert "压缩" in blk or "只留结论" in blk
    assert "关键事实" in blk
    assert "不反复反问" in blk
    assert "安全确认" in blk and "不可跳过" in blk


def test_r4_real_agent_loop_reverse_order_still_requires_safety_approval(store, tmp_path):
    register_memory_tools()
    saved = store.add_memory_text("我以后杯子放右边", source="user")
    mem_id = saved["id"]

    class _DeleteProvider:
        def __init__(self):
            self.model = "deepseek-flash"
            self.calls = 0

        def chat_with_tools(self, messages, tools, thinking="disabled", ledger="tool",
                            task_id=None, trace_id=None):
            self.calls += 1
            return {
                "text": "",
                "tool_calls": [
                    {
                        "id": "call-del-r4",
                        "type": "function",
                        "function": {
                            "name": "delete_memory",
                            "arguments": json.dumps(
                                {"memory_id": mem_id, "text": "我以后杯子放右边", "anchor_text": "杯子"},
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                "cost_usd": 0.0001,
                "model": self.model,
            }

    prompt = "别再问我，说简单点，把杯子那条记忆删掉"
    d = decide_scene(prompt, prev_mode="work", turn_kind="new_task")
    active, _ = update_session_tact({}, d)
    assert d.wants_shorter is True
    assert active["prefer_short"] is True and active["no_repeat_confirm"] is True
    note = tact_block(d, session_tact=active)

    gateway = ToolGateway(audit_log=AuditLog(path=tmp_path / "audit.jsonl"))
    task_store = TaskStore(file_path=tmp_path / "tasks.json")
    loop = AgentLoop(provider=_DeleteProvider(), gateway=gateway, task_store=task_store)
    with bound_memory_store(store):
        outcome = loop.run(prompt, persona_mode="work", tact_note=note)
    assert outcome["mode"] == "waiting_approval"
    assert outcome["approval"]["tool"] == "delete_memory"
    assert any(m["id"] == mem_id for m in store.get_all())


# ---------- R5: 空泛频率/计划词窄拦，正例零误伤 ----------


@pytest.mark.parametrize(
    "vague_text",
    [
        "他总是这样",
        "我一直觉得还行",
        "平时就那样",
        "我经常这样",
        "周末再说",
    ],
)
def test_r5_vague_frequency_and_deferral_not_stored(vague_text):
    verdict, cat, reason = _intake.classify_program(vague_text, _looks_like_fact)
    assert verdict in (_intake.VERDICT_HOLD, _intake.VERDICT_DROP), (vague_text, verdict, cat, reason)


@pytest.mark.parametrize(
    "positive_text",
    [
        "我平时只喝冰美式",
        "我经常周末去爬山",
        "我一直住在成都",
        "周末要去体检",
        "我每天早上都要打开窗户通风",
    ],
)
def test_r5_concrete_positives_still_stored(positive_text):
    verdict, cat, reason = _intake.classify_program(positive_text, _looks_like_fact)
    assert verdict == _intake.VERDICT_STORE, (positive_text, verdict, cat, reason)


# ---------- 顺手核 1: _intake_screen 缓存键包含上下文 ----------


def test_bonus1_intake_screen_cache_key_respects_context(store):
    text = "我乳糖不耐受"
    v_strict, _ = store._intake_screen(
        text,
        turn_id="turn-cache-1",
        source="user",
        turn_context={"direct_store": False, "explicit_remember": False},
    )
    assert v_strict == _intake.VERDICT_HOLD

    v_explicit, _ = store._intake_screen(
        text,
        turn_id="turn-cache-1",
        source="user",
        turn_context={"explicit_remember": True},
    )
    assert v_explicit == _intake.VERDICT_STORE


# ---------- 顺手核 2: 工具路 add_memory 动作进入透视 memory_actions ----------


def test_bonus2_tool_add_memory_actions_recorded_in_turn_trace(store, tmp_path, monkeypatch):
    register_memory_tools()
    trace_path = tmp_path / "traces.jsonl"

    class _AddMemProvider:
        def __init__(self):
            self.model = "deepseek-flash"
            self.calls = 0

        def chat_with_tools(self, messages, tools, thinking="disabled", ledger="tool",
                            task_id=None, trace_id=None):
            self.calls += 1
            if self.calls == 1:
                return {
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call-add-1",
                            "type": "function",
                            "function": {
                                "name": "add_memory",
                                "arguments": json.dumps({"text": "我不吃香菜"}, ensure_ascii=False),
                            },
                        },
                        {
                            "id": "call-add-2",
                            "type": "function",
                            "function": {
                                "name": "add_memory",
                                "arguments": json.dumps({"text": "我乳糖不耐受"}, ensure_ascii=False),
                            },
                        },
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    "cost_usd": 0.0001,
                    "model": self.model,
                }
            return {
                "text": "好，记下你不吃香菜了。",
                "tool_calls": [],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                "cost_usd": 0.0001,
                "model": self.model,
            }

        def chat_messages(self, messages, thinking="disabled", ledger="chat", **kwargs):
            return {
                "text": "好，记下你不吃香菜了。",
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                "cost_usd": 0.0001,
                "model": self.model,
            }

    gateway = ToolGateway(audit_log=AuditLog(path=tmp_path / "audit.jsonl"))
    task_store = TaskStore(file_path=tmp_path / "tasks.json")
    loop = AgentLoop(provider=_AddMemProvider(), gateway=gateway, task_store=task_store)
    with bound_memory_store(store):
        outcome = loop.run("我不吃香菜，我乳糖不耐受", persona_mode="chat")

    raw_calls = (outcome.get("task") or {}).get("tool_calls") or []
    tool_actions = [tc["memory_action"] for tc in raw_calls if tc.get("memory_action")]
    assert len(tool_actions) == 2
    assert any(a["action"] == "store" and a.get("id") for a in tool_actions)
    assert any(a["action"] == "hold" and a.get("question_id") for a in tool_actions)
    # 绝不泄露原文
    dumped = json.dumps(tool_actions, ensure_ascii=False)
    assert "香菜" not in dumped and "乳糖" not in dumped

    # 端到端验证：ChatState 透视单落盘时把 tool_memory_actions 并入 memory_actions
    def _fake_run_with_tool_actions(*args, **kwargs):
        return {
            "mode": "real",
            "route": {"task_type": "question", "provider": "deepseek", "model": "deepseek-flash"},
            "result": {"text": "好，记下了。", "model": "deepseek-flash", "cost_usd": 0.0, "usage": {}},
            "message": "ok",
            "model_status": {},
            "tools_used": ["add_memory", "add_memory"],
            "tool_memory_actions": tool_actions,
        }

    monkeypatch.setattr("web.server.run_question", _fake_run_with_tool_actions)
    tracker = BudgetTracker(file_path=tmp_path / "budget-b2.json")
    state = ChatState(
        budget_tracker=tracker,
        memory_store=None,
        followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("offline")),
        trace_path=trace_path,
    )
    state.ask("我不吃香菜，我乳糖不耐受")
    lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    traced_actions = lines[0].get("memory_actions") or []
    assert len(traced_actions) == 2
    assert any(a["action"] == "store" and a.get("id") for a in traced_actions)
    assert any(a["action"] == "hold" and a.get("question_id") for a in traced_actions)
    raw_trace_text = trace_path.read_text(encoding="utf-8")
    assert "香菜" not in raw_trace_text and "乳糖" not in raw_trace_text
