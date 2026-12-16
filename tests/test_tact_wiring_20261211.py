# tests/test_tact_wiring_20261211.py（T3：主链接线 + 首轮补迁 + 闲聊检索阈值 + 透视旁路）
#
# 覆盖口径：
#   - DeepSeek 路：分寸块只拼在循环系统消息里，model_prompt 不重复拼；
#   - 非 DeepSeek 路：分寸块只拼一份进 model_prompt；
#   - CLI/旧调用不传新参数兼容，并自动走同一 decide_scene 保守路径；
#   - 闲聊检索阈值双向验证：纯陪聊收紧无关低中分记忆（不进 prompt），
#     「杯子呢？」类追问/问事仍能取到；
#   - 单次检索复用到透视（search 只调 1 次），透视无原文、生产返回体无 trace；
#   - 首轮换键补迁 persona_mode / last_turn_kind / task_state / session_tact；
#   - 透视写失败 / 场合判断失败绝不拦聊天。

import json
from unittest.mock import Mock, patch

import main as main_module
from config import BudgetTracker
from tools.agent_loop import build_loop_system_message
from tools.response_tact import decide_scene, tact_block
from web.server import ChatState


class _CountingStore:
    def __init__(self, memories=None):
        self.memories = list(memories or [])
        self.search_calls = []
        self.note_context_calls = 0

    def search(self, query, top_k=5, reinforce=False, turn_id=None):
        self.search_calls.append({"query": query, "reinforce": reinforce, "turn_id": turn_id})
        return [dict(m) for m in self.memories[:top_k]]

    def note_context(self, memories):
        self.note_context_calls += 1

    def persona_injection_block(self):
        return ""

    def essence_injection_block(self):
        return ""

    def persona_layer_injection_block(self):
        return ""

    def confirmed_facts(self):
        return []

    def save_turn(self, messages, turn_id=None, **kwargs):
        return {
            "turn_id": turn_id,
            "stored": [],
            "dropped": [{"text": "噪声原文不能进透视", "reason": "闲聊", "intake_category": "smalltalk"}],
            "held": [],
            "results": [],
        }


def test_build_loop_system_message_tact_note():
    base = build_loop_system_message()
    assert "【本轮分寸】" not in base

    decision = decide_scene("在吗，有点无聊", prev_mode="chat", turn_kind="chitchat")
    note = tact_block(decision)
    msg = build_loop_system_message(persona_mode="chat", tact_note=note)
    assert msg.count("【本轮分寸】") == 1
    assert "陪聊" in msg


def test_deepseek_and_non_deepseek_each_get_exactly_one_tact_block(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    captured_ds = {}

    def _fake_ds_tools(prompt, original_prompt, model_prompt, provider, **kwargs):
        captured_ds["model_prompt"] = model_prompt
        captured_ds["kwargs"] = kwargs
        return {
            "mode": "done",
            "result": {"text": "好的。", "usage": None, "cost_usd": 0.0, "model": provider.model},
            "searches": [],
            "tools_used": ["search"],
        }

    monkeypatch.setattr(main_module, "_run_deepseek_with_tools", _fake_ds_tools)
    decision = decide_scene("还是长了，说简单点", prev_mode="work", turn_kind="new_task")
    out_ds = main_module.run_question(
        "还是长了，说简单点",
        memory_store=_CountingStore(),
        memory_retrieved=True,
        messages=[],
        persona_mode="work",
        scene_decision=decision,
    )
    assert out_ds["mode"] == "real"
    # DeepSeek 路：分寸块走循环系统消息（tact_note 参数），model_prompt 里不重复拼。
    assert "【本轮分寸】" not in captured_ds["model_prompt"]
    assert "【本轮分寸】" in (captured_ds["kwargs"].get("tact_note") or "")

    # 非 DeepSeek 路：分寸块只拼一份进 model_prompt。
    captured_other = {}

    class _FakeOtherProvider:
        def __init__(self, api_key=None, budget_tracker=None, model=None):
            self.model = model

        def chat(self, prompt):
            captured_other["prompt"] = prompt
            return {"text": "嗯。", "usage": {}, "cost_usd": 0.0, "model": self.model}

        def chat_messages(self, messages):
            captured_other["prompt"] = messages[-1]["content"]
            return {"text": "嗯。", "usage": {}, "cost_usd": 0.0, "model": self.model}

    monkeypatch.setattr(
        main_module, "route",
        lambda text, task_type="question": {"provider": "muse", "model": "fake-muse", "task_type": task_type},
    )
    monkeypatch.setattr(main_module, "get_api_key", lambda provider: "sk-fake")
    monkeypatch.setitem(main_module.PROVIDER_CLASSES, "muse", _FakeOtherProvider)
    out_other = main_module.run_question(
        "还是长了，说简单点",
        memory_store=_CountingStore(),
        memory_retrieved=True,
        messages=None,
        persona_mode="work",
        scene_decision=decision,
    )
    assert out_other["mode"] == "real"
    assert captured_other["prompt"].count("【本轮分寸】") == 1


def test_cli_without_scene_decision_uses_conservative_decide_scene(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    captured = {}

    def _fake_ds_tools(prompt, original_prompt, model_prompt, provider, **kwargs):
        captured["kwargs"] = kwargs
        return {
            "mode": "done",
            "result": {"text": "在呢。", "usage": None, "cost_usd": 0.0, "model": provider.model},
            "searches": [],
            "tools_used": [],
        }

    monkeypatch.setattr(main_module, "_run_deepseek_with_tools", _fake_ds_tools)
    out = main_module.run_question(
        "在吗，有点无聊",
        memory_store=_CountingStore(),
        memory_retrieved=True,
        messages=[],
    )
    assert out["mode"] == "real"
    assert "陪聊" in (captured["kwargs"].get("tact_note") or "")


def test_chat_recall_threshold_bidirectional_and_single_search_trace(tmp_path, monkeypatch):
    trace_file = tmp_path / "trace.jsonl"
    seen_prompts = []

    def _fake_run(prompt, budget_tracker=None, messages=None, **kwargs):
        seen_prompts.append(prompt)
        return {
            "mode": "real",
            "route": {"task_type": "question", "provider": "deepseek", "model": "deepseek-flash"},
            "result": {"text": "假回复", "model": "deepseek-flash", "cost_usd": 0.0001, "usage": {"total_tokens": 10}},
            "message": "真实调用完成。",
            "model_status": {},
            "tools_used": [],
        }

    monkeypatch.setattr("web.server.run_question", _fake_run)
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    store = _CountingStore(
        memories=[
            {
                "id": "mem-cup",
                "text": "杯子放右边",
                "score": 0.48,  # 0.40 <= 0.48 < CHAT_MEMORY_RELEVANCE_MIN_SCORE (0.65)
                "source": "semantic",
                "metadata": {"confirmed": True},
            }
        ]
    )
    state = ChatState(
        budget_tracker=tracker,
        memory_store=store,
        followup_caller=lambda p: (_ for _ in ()).throw(RuntimeError("no caller")),
        trace_path=trace_file,
    )

    # 1. 纯陪聊：0.48 被收紧阈值挡下，不注入 prompt；只检索 1 次。
    r1 = state.ask("在吗，有点无聊")
    assert "杯子放右边" not in seen_prompts[0]
    assert len(store.search_calls) == 1
    assert "trace" not in r1 and "turn_trace" not in r1

    # 2. 短追问/问事：「杯子呢？」仍走常规阈值 0.40，能取到 0.48 的杯子记忆。
    r2 = state.ask("杯子呢？")
    assert "杯子放右边" in seen_prompts[1]
    assert len(store.search_calls) == 2
    assert "trace" not in r2 and "turn_trace" not in r2

    # 核对透视单：两条记录，含 ID+score+injected，绝无原文。
    raw_trace = trace_file.read_text(encoding="utf-8")
    assert "杯子放右边" not in raw_trace
    assert "在吗，有点无聊" not in raw_trace
    assert "噪声原文不能进透视" not in raw_trace
    rows = [json.loads(line) for line in raw_trace.splitlines()]
    assert len(rows) == 2
    assert rows[0]["scene"] == "chat"
    assert rows[0]["recalled_memories"] == [{"id": "mem-cup", "score": 0.48, "injected": False}]
    assert rows[1]["recalled_memories"] == [{"id": "mem-cup", "score": 0.48, "injected": True}]


def test_switch_web_key_migrates_tact_states(tmp_path):
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(budget_tracker=tracker)
    old_key = state._web_key
    state._histories[old_key] = [{"role": "user", "content": "hi"}]
    state._history_seqs[old_key] = [1]
    state._persona_modes[old_key] = "work"
    state._last_turn_kinds[old_key] = "new_task"
    state._task_states[old_key] = {"last_task": "查限购", "params": {}, "last_tool": None}
    state._session_tacts[old_key] = {"prefer_short": True, "prefer_short_ttl": 4}

    new_key = "web:conv:abc123"
    state._switch_web_key(new_key)

    assert state.persona_mode(new_key) == "work"
    assert state.last_turn_kind(new_key) == "new_task"
    assert state.task_state(new_key)["last_task"] == "查限购"
    assert state.session_tact(new_key)["prefer_short"] is True
    assert old_key not in state._persona_modes
    assert old_key not in state._session_tacts


def test_trace_write_and_scene_failures_do_not_block_chat(tmp_path, monkeypatch):
    bad_trace_path = tmp_path / "trace_is_dir"
    bad_trace_path.mkdir()

    def _boom_decide(*args, **kwargs):
        raise RuntimeError("scene crash")

    monkeypatch.setattr("tools.response_tact.decide_scene", _boom_decide)
    monkeypatch.setattr(
        "web.server.run_question",
        lambda prompt, **kwargs: {
            "mode": "real",
            "route": {"task_type": "question", "provider": "deepseek", "model": "deepseek-flash"},
            "result": {"text": "照常回答", "model": "deepseek-flash", "cost_usd": 0.0, "usage": {}},
            "message": "ok",
            "model_status": {},
        },
    )
    tracker = BudgetTracker(file_path=tmp_path / "budget.json")
    state = ChatState(budget_tracker=tracker, trace_path=bad_trace_path)
    res = state.ask("你好")
    assert res["mode"] == "real"
    assert res["reply"] == "照常回答"
