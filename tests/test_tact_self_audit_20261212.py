# tests/test_tact_self_audit_20261212.py（助手分寸第一期·写的人正式自审复现与回归测试）
#
# 按 TDD（先红后绿）覆盖自审定位的全部真实缺陷与关键组合路径：
#   1. T6 记账端到端：_judge_tone_with_router 经真实 DeepSeekProvider（仅 mock HTTP）
#      落盘 accounting.record_call，purpose 必须落在 accounting.PURPOSES（"日常"）内、
#      caller 落盘为 "memory.turn_organize.tone_judge"（原传 "整理记忆:语气补标" 会直接抛 ValueError）；
#   2. 同轮纠正去重不误吞第二条真纠正：同轮先改“喜欢喝咖啡→喜欢喝茶”再改“喜欢吃米饭→喜欢吃米线”，
#      以及同槽“pref:喜欢”下两件不同事（小猫→小狗 / 蓝色→绿色），均不得误判 already_corrected_in_turn；
#      同时第 5 轮双处理原例（杯子放左边→放右边）仍可靠去重；
#   3. 切换旧对话（open_conversation）不得把旧会话的 session_tact / persona_mode / task_state
#      误迁到目标会话；首轮 web:dm:local → web:conv:<id> 仍正常迁移；
#   4. 透视单 30 天过期清理真接生产：ChatState.prune_turn_traces 实际删除超 30 天行并留有效行；
#   5. 门卫口语正例防误杀：带任务动词子串的个人习惯/计划/经历（「我每天早上都要打开窗户通风」等）
#      与含「长了」的正常事实（「我头发长了，明天去剪头」）绝不落 drop；纯任务与真嫌长仍 drop；
#   6. hold 标点归一化去重 + review_by=muse 队列上限护栏（不伤核心/冲突问题）+
#      _schedule_turn_organize 锁保护与无序 IDs 去重；
#   7. 真实 AgentLoop + ToolGateway 组合验证：高风险 delete_memory +「简单点，别再问我」+
#      no_repeat_confirm 仍必须停在 waiting_approval，且多轮工具循环不叠加分寸块；
#   8. 真实 SQLiteStore 检索验证：「杯子呢」「我的杯子呢」在 chat 挡位下经 decide_scene 走常规阈值取得到。

import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from config import BudgetTracker
from memory import intake_gate as _intake
from memory import ledger as _ledger
from memory import pending_questions as _pq
from memory.conversation_summary import ConversationSummaryStore
from memory.model_router import OrganizingModelRouter, PRIMARY_MODEL
from memory.sqlite_store import SQLiteStore, _looks_like_fact
from providers.deepseek import DeepSeekProvider
from tasks.task_store import TaskStore
from tools.agent_loop import AgentLoop
from tools.audit import AuditLog
from tools.memory_tool import bound_memory_store, register_memory_tools
from tools.response_tact import (
    decide_scene,
    detect_style_correction,
    tact_block,
    update_session_tact,
)
from tools.tool_gateway import ToolGateway
from tools.turn_trace import append_turn_trace, sanitize_turn_trace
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


# ---------- 1. T6 记账端到端（真实 DeepSeekProvider + accounting.record_call） ----------


def test_tone_judge_real_deepseek_accounting_lands_in_ledger(store, tmp_path, monkeypatch):
    """端到端走真实 DeepSeekProvider（仅 mock HTTP）+ accounting.record_call：
    purpose 必须是 accounting.PURPOSES 合法值（'日常'），否则生产必抛 ValueError。"""
    ledger_path = tmp_path / "llm_calls.jsonl"
    monkeypatch.setenv("SHIER_LLM_CALLS_PATH", str(ledger_path))

    class _FakeResp:
        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"tone": "serious", "evidence": "正常事实陈述"},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 15,
                    "total_tokens": 65,
                },
            }

    def _build_real_provider(model_name, budget_tracker=None):
        p = DeepSeekProvider(api_key="sk-test-not-real", budget_tracker=None, model=model_name)
        monkeypatch.setattr(p, "_post_with_retry", lambda url, headers, payload: _FakeResp())
        return p

    router = OrganizingModelRouter(provider_factory=_build_real_provider)
    store.organizing_router = lambda: router

    judged = store._judge_tone_with_router("我以后杯子放右边")
    assert judged is not None, "tone_judge 不得因非法 accounting purpose 静默失败"
    assert judged[0] == "serious"

    assert ledger_path.exists(), "真实 accounting 账本必须落盘"
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["purpose"] == "日常"
    assert rows[0]["caller"] == "memory.turn_organize.tone_judge"
    assert rows[0]["model"] == PRIMARY_MODEL


# ---------- 2. 同轮纠正去重不误吞第二条真纠正 ----------


def test_same_turn_dedup_does_not_swallow_second_distinct_correction(store):
    """同轮先改“我喜欢喝咖啡→我喜欢喝茶”，随后同轮再改“我喜欢吃米饭→我喜欢吃米线”：
    两条共享“我喜/喜欢”二字组，但属于两件不同事，第二条真纠正绝不能被误吞。"""
    store.add_memory_text("我喜欢喝咖啡", source="user")
    store.add_memory_text("我喜欢吃米饭", source="user")
    turn_id = "turn-two-corr-1"
    store._active_turn_id = turn_id

    first = store.correct_memory("我喜欢喝咖啡", "我喜欢喝茶", explicit_correction=True)
    assert first["status"] == "updated"

    # 模拟同轮第二条 save_turn 纠正（old_fact == new_fact）
    second = store.correct_memory(
        "我喜欢吃米线", "我喜欢吃米线",
        exclude_identical_to_new=True,
        explicit_correction=True,
        turn_id=turn_id,
    )
    assert second.get("resolution") != "already_corrected_in_turn", second
    assert second["status"] == "updated", second
    live = {m["text"] for m in store.get_all()}
    assert "我喜欢喝茶" in live
    assert "我喜欢吃米线" in live
    assert "我喜欢吃米饭" not in live


def test_same_turn_dedup_does_not_swallow_same_pref_bucket_different_objects(store):
    """同属 pref:喜欢 粗槽位的两件不同事（小猫→小狗 / 蓝色→绿色），第二条不得被误吞。"""
    store.add_memory_text("我喜欢小猫", source="user")
    store.add_memory_text("我喜欢绿色", source="user")
    turn_id = "turn-two-corr-2"
    store._active_turn_id = turn_id

    first = store.correct_memory("我喜欢小猫", "我喜欢小狗", explicit_correction=True)
    assert first["status"] == "updated"

    second = store.correct_memory(
        "我喜欢蓝色", "我喜欢蓝色",
        exclude_identical_to_new=True,
        explicit_correction=True,
        turn_id=turn_id,
    )
    assert second.get("resolution") != "already_corrected_in_turn", second
    live = {m["text"] for m in store.get_all()}
    assert "我喜欢小狗" in live


def test_same_turn_dedup_still_catches_round5_cup_double_correction(store):
    """修复不误吞后，第 5 轮同一件事（杯子放左边→放右边）双处理去重依然有效。"""
    store.add_memory_text("对了，我以后杯子放左边", source="user")
    turn_id = "turn-cup-dup"
    store._active_turn_id = turn_id
    r1 = store.correct_memory("对了，我以后杯子放左边", "对了，我以后杯子放右边", explicit_correction=True)
    assert r1["status"] == "updated"
    r2 = store.correct_memory(
        "杯子不是左边，放右边", "杯子不是左边，放右边",
        exclude_identical_to_new=True, explicit_correction=True, turn_id=turn_id,
    )
    assert r2["status"] == "updated"
    assert r2["resolution"] == "already_corrected_in_turn"


# ---------- 3. open_conversation 不误迁 session_tact / persona_mode / task_state ----------


def test_open_conversation_does_not_leak_session_tact_to_other_conversation(tmp_path):
    """从对话 A 切换到旧对话 B 时，A 的 session_tact/persona_mode/task_state 不得迁入 B。"""
    summary_store = ConversationSummaryStore(file_path=tmp_path / "summaries.json")
    # 建对话 B 并存盘
    summary_store.sync([{"role": "user", "content": "旧对话B"}, {"role": "assistant", "content": "好的B"}])
    conv_b_id = summary_store.current_id
    # 开对话 A
    summary_store.begin_conversation()
    summary_store.sync([{"role": "user", "content": "对话A"}, {"role": "assistant", "content": "好的A"}])
    conv_a_id = summary_store.current_id

    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(budget_tracker=tracker, summary_store=summary_store, trace_path=tmp_path / "trace.jsonl")
    state._sync_web_key_from_summary()
    key_a = f"web:conv:{conv_a_id}"
    key_b = f"web:conv:{conv_b_id}"
    assert state._web_key == key_a

    # 在对话 A 下设置临时分寸、挡位、任务状态
    state._session_tacts[key_a] = {"prefer_short": True, "prefer_short_ttl": 4}
    state._persona_modes[key_a] = "work"
    state._task_states[key_a] = {"last_task": "A的任务", "params": {}, "last_tool": None}
    state._last_turn_kinds[key_a] = "new_task"

    # 切到旧对话 B
    opened = state.open_conversation(conv_b_id)
    assert opened is not None
    assert state._web_key == key_b
    # B 不得继承 A 的临时分寸/挡位/任务状态
    assert state.session_tact(key_b) == {}
    assert state.persona_mode(key_b) is None
    assert state.task_state(key_b) is None
    # A 自己的状态仍在 A 键下
    assert state.session_tact(key_a).get("prefer_short") is True
    assert state.persona_mode(key_a) == "work"


# ---------- 4. 透视单 30 天清理真接生产 ----------


def test_chat_state_prune_turn_traces_deletes_expired_lines(tmp_path):
    trace_file = tmp_path / "turn_traces.jsonl"
    now = datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=31)).isoformat().replace("+00:00", "Z")
    fresh_ts = (now - timedelta(days=2)).isoformat().replace("+00:00", "Z")
    assert append_turn_trace({"turn_id": "old-1", "ts": old_ts, "scene": "chat"}, path=trace_file)
    assert append_turn_trace({"turn_id": "new-1", "ts": fresh_ts, "scene": "task"}, path=trace_file)

    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(budget_tracker=tracker, trace_path=trace_file)
    removed = state.prune_turn_traces(keep_days=30, now=now)
    assert removed == 1
    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["turn_id"] for r in rows] == ["new-1"]


def test_sanitize_turn_trace_blocks_deep_nested_dicts_and_lists():
    raw = {
        "turn_id": {"nested": "sk-secret-1"},
        "scene_reasons": ["ok_code", {"raw": "secret-reason"}, ["nested-list-secret"]],
        "recalled_memories": [
            {"id": "m1", "score": 0.9, "injected": True, "nested": {"api_key": "sk-leak"}},
            {"id": ["bad"], "score": "bad", "text": "leak-text"},
        ],
        "tools_used": [{"name": "search", "args": {"token": "sk-tool-secret"}}, {"name": {"bad": "sk-bad"}}],
        "memory_actions": [{"action": "store", "id": "m1", "extra": {"secret": "sk-mem"}}],
    }
    clean = sanitize_turn_trace(raw)
    dumped = json.dumps(clean, ensure_ascii=False)
    for forbidden in ("sk-secret-1", "secret-reason", "nested-list-secret", "sk-leak", "leak-text", "sk-tool-secret", "sk-bad", "sk-mem"):
        assert forbidden not in dumped


# ---------- 5. 门卫口语正例不因任务动词子串或裸「长了」被误 drop ----------


@pytest.mark.parametrize(
    "colloquial_positive",
    [
        "我每天早上都要打开窗户通风",
        "我下周要去公司部署新系统",
        "我习惯每天看看美股行情",
        "我平时喜欢自己下载电子书看",
        "我睡觉前一定要把灯关掉",
        "我头发长了，明天去剪头",
        "我儿子刚学会打开电视了",
        "我一般周末发给客户周报",
    ],
)
def test_colloquial_positives_with_task_verbs_or_hair_growth_never_dropped(colloquial_positive):
    verdict, cat, reason = _intake.classify_program(colloquial_positive, _looks_like_fact)
    assert verdict != _intake.VERDICT_DROP, (colloquial_positive, verdict, cat, reason)


def test_hair_growth_not_detected_as_too_long_dissatisfaction():
    assert detect_style_correction("我头发长了，明天去剪头") is None
    assert detect_style_correction("还是长了，说简单点") == "too_long"
    assert detect_style_correction("太长了") == "too_long"
    assert detect_style_correction("有点长了") == "too_long"


@pytest.mark.parametrize(
    "true_task_request",
    [
        "帮我列一个周末出游清单",
        "查一下今天限购",
        "把灯关掉",
        "打开窗户",
        "重启一下服务",
        "列一个出游清单",
    ],
)
def test_true_task_requests_still_dropped(true_task_request):
    verdict, cat, _reason = _intake.classify_program(true_task_request, _looks_like_fact)
    assert verdict == _intake.VERDICT_DROP, (true_task_request, verdict, cat)


# ---------- 6. hold 标点归一化去重 + 不静默删除 muse 挂起 + _schedule_turn_organize 并发去重 ----------


def test_intake_hold_dedups_punctuation_variants_and_preserves_muse_backlog(store):
    q1 = store._queue_intake_hold("楼下新开了家小店看着挺热闹", _intake.CAT_AMBIGUOUS, "拿不准", turn_id="t1")
    q2 = store._queue_intake_hold("楼下新开了家小店看着挺热闹。", _intake.CAT_AMBIGUOUS, "拿不准", turn_id="t2")
    assert q1["id"] == q2["id"]

    # 放一条重要核心问题（非 muse），验证核心问题照旧留存；
    # 返修 R3 取消静默 FIFO 删除：>200 条未答 muse 挂起全部保留、不得自动删候选。
    core_q = store.pending_questions.add(
        _pq.QUESTION_KIND_CONFLICT, "核心冲突问题", _pq.CONFLICT_QUESTION_OPTIONS, "冲突", memory_id="m-core"
    )
    total = 205
    for i in range(total):
        store._queue_intake_hold(f"第{i}条拿不准的普通路过观察记录", _intake.CAT_AMBIGUOUS, "拿不准", turn_id=f"t-keep-{i}")
    muse_holds = [
        q for q in store.pending_questions.find_questions(kind=_pq.QUESTION_KIND_INTAKE_HOLD)
        if q.get("review_by") == "muse" and q.get("status") in (_pq.QUESTION_STATUS_PENDING, _pq.QUESTION_STATUS_ASKED)
    ]
    assert len(muse_holds) == total + 1
    assert store.pending_questions.get(q1["id"]) is not None
    assert store.pending_questions.get(core_q["id"]) is not None


def test_schedule_turn_organize_threadsafe_and_order_independent(store, monkeypatch):
    launched = []

    class _DummyThread:
        def __init__(self, target=None, daemon=None, name=None):
            self._target = target

        def start(self):
            launched.append(True)

        def is_alive(self):
            return False

    real_thread = threading.Thread
    monkeypatch.setattr("memory.sqlite_store.threading.Thread", _DummyThread)

    barrier = threading.Barrier(4)
    results = []
    lock = threading.Lock()

    def _worker(ids):
        barrier.wait()
        t = store._schedule_turn_organize(ids, turn_id="turn-race-1")
        with lock:
            results.append(t)

    threads = [
        real_thread(target=_worker, args=(["m-2", "m-1"],)),
        real_thread(target=_worker, args=(["m-1", "m-2"],)),
        real_thread(target=_worker, args=(["m-1", "m-2"],)),
        real_thread(target=_worker, args=(["m-2", "m-1"],)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(launched) == 1
    assert sum(1 for r in results if r is not None) == 1


# ---------- 7. 真实 AgentLoop + ToolGateway：no_repeat_confirm 绝不压安全确认 + 多轮不叠加分寸块 ----------


def test_real_agent_loop_safety_confirm_not_suppressed_and_tact_not_duplicated(store, tmp_path):
    register_memory_tools()
    saved = store.add_memory_text("我以后杯子放右边", source="user")
    mem_id = saved["id"]

    seen_sys_msgs = []

    class _MultiRoundProvider:
        def __init__(self):
            self.model = "deepseek-flash"
            self.calls = 0

        def chat_with_tools(self, messages, tools, thinking="disabled", ledger="tool",
                            task_id=None, trace_id=None):
            self.calls += 1
            seen_sys_msgs.append(messages[0]["content"])
            if self.calls == 1:
                # 第 1 轮：先调只读 list_memories
                return {
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "call-list-1",
                            "type": "function",
                            "function": {"name": "list_memories", "arguments": "{}"},
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    "cost_usd": 0.0001,
                    "model": self.model,
                }
            # 第 2 轮：调高风险 delete_memory
            return {
                "text": "",
                "tool_calls": [
                    {
                        "id": "call-del-1",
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
                "usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
                "cost_usd": 0.0001,
                "model": self.model,
            }

    decision = decide_scene("简单点，别再问我，把杯子那条记忆删掉", prev_mode="work", turn_kind="new_task")
    active_tact, _ = update_session_tact({"prefer_short": True, "prefer_short_ttl": 4}, decision)
    note = tact_block(decision, session_tact=active_tact)
    assert active_tact["no_repeat_confirm"] is True
    assert "安全确认" in note

    gateway = ToolGateway(audit_log=AuditLog(path=tmp_path / "audit.jsonl"))
    task_store = TaskStore(file_path=tmp_path / "tasks.json")
    loop = AgentLoop(provider=_MultiRoundProvider(), gateway=gateway, task_store=task_store)

    with bound_memory_store(store):
        outcome = loop.run(
            "简单点，别再问我，把杯子那条记忆删掉",
            persona_mode="work",
            tact_note=note,
        )

    assert outcome["mode"] == "waiting_approval"
    assert outcome["approval"]["tool"] == "delete_memory"
    # 多轮工具循环中系统消息只含 1 份分寸块，绝不每轮叠加
    assert len(seen_sys_msgs) == 2
    assert all(msg.count("【本轮分寸】") == 1 for msg in seen_sys_msgs)
    # 记忆尚未被删（等确认）
    assert any(m["id"] == mem_id for m in store.get_all())


# ---------- 8. 真实 SQLiteStore 检索验证：「杯子呢」短指代可取回 ----------


def test_real_sqlite_store_cup_short_reference_retrieved_in_chat_session(store):
    from main import (
        CHAT_MEMORY_RELEVANCE_MIN_SCORE,
        MEMORY_RELEVANCE_MIN_SCORE,
        retrieve_memory_context,
    )

    store.add_memory_text("我以后杯子都放右边", source="user")
    for q in ("杯子呢", "杯子呢？", "我的杯子呢"):
        d = decide_scene(q, prev_mode="chat")
        min_score = (
            CHAT_MEMORY_RELEVANCE_MIN_SCORE
            if (d.scene == "chat" and d.persona_mode == "chat")
            else MEMORY_RELEVANCE_MIN_SCORE
        )
        mems = retrieve_memory_context(store, q, min_score=min_score)
        assert any("杯子" in m["text"] for m in mems), (q, d, mems)
