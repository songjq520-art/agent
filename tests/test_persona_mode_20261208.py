# tests/test_persona_mode_20261208.py（人格层第 2 件：双挡切换）
#
# 覆盖口径（方案第三节②，切换条件写死、不让模型自己猜）：
#   - 聊天挡（默认）：没有明确任务时，人格领头，程序规矩退后；
#   - 干活挡：明确的任务指令、或正在办任务的增量/追问 → 规矩领头，
#     但汇报语气还是人格的；
#   - 拿不准 → 按聊天挡；任务后续问（「查完了吗」）留在干活挡，
#     直到出现明确的闲聊信号才回聊天挡。
# 判定点：tools/persona_mode.classify_persona_mode（规则函数）；
# 状态按会话键存 ChatState（和 A4 任务状态同一层），每轮把
# persona_mode 传给 run_question；DeepSeek 路把挡位说明拼进循环
# 系统消息，非 DeepSeek 路拼进 model_prompt，不重复拼。
#
# 全程离线：run_question / Provider 全部打桩。

import pytest

import main as main_module
from config import BudgetTracker
from tools import persona_mode as pm
from tools.agent_loop import build_loop_system_message
from web.server import ChatState


# ---------- 分类器（纯函数） ----------


@pytest.mark.parametrize(
    "text,prev,turn_kind,expected",
    [
        # 闲聊/状态短句 → 聊天挡
        ("今天好累", None, "new_task", "chat"),
        ("睡醒了", None, "chitchat", "chat"),
        ("烦。", "work", None, "chat"),          # 明确闲聊信号：从干活挡切回
        ("今天好累", "work", "chitchat", "chat"),
        # 明确任务指令 → 干活挡
        ("帮我查一下今天的示例公告", None, "new_task", "work"),
        ("帮我扩大范围", "chat", "followup_delta", "work"),
        ("把那个关了吧", "chat", "followup_question", "work"),
        ("删掉那三条重复的", None, "new_task", "work"),
        # 任务的后续问句：留在干活挡
        ("查完了吗", "work", "followup_question", "work"),
        ("嗯", "work", "followup_delta", "work"),
        # 拿不准：有上挡听上挡，没上挡默认聊天挡
        ("查完了吗", None, "followup_question", "chat"),
        ("问题B", None, None, "chat"),
        ("问题B", "work", None, "work"),
        # 纯问事（自带话题的完整问句）不是交代任务 → 聊天挡口径答
        ("青屿明天天气怎么样", None, "new_task", "chat"),
    ],
)
def test_classify_persona_mode(text, prev, turn_kind, expected):
    assert pm.classify_persona_mode(text, prev_mode=prev, turn_kind=turn_kind) == expected


def test_mode_block_texts():
    chat_block = pm.persona_mode_block("chat")
    work_block = pm.persona_mode_block("work")
    # 只验接口形状，不在公开测试里钉具体人格措辞。
    assert chat_block.startswith("【本轮挡位：聊天】")
    assert work_block.startswith("【本轮挡位：干活】")
    assert chat_block != work_block
    assert pm.persona_mode_block(None) == ""
    assert pm.persona_mode_block("别的") == ""


# ---------- 循环系统消息（DeepSeek 路的判定点） ----------


def test_loop_system_message_mode_notes():
    base = build_loop_system_message()
    assert "挡位" not in base  # 不传挡位时和以前逐字一样
    chat_msg = build_loop_system_message(persona_mode="chat")
    assert "【本轮挡位：聊天】" in chat_msg
    assert "【本轮挡位：干活】" not in chat_msg
    work_msg = build_loop_system_message(channel="qq", persona_mode="work")
    assert "【本轮挡位：干活】" in work_msg


# ---------- run_question 透传 ----------


def test_run_question_passes_mode_to_tool_loop(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    captured = {}

    class _FakeStore:
        def persona_injection_block(self):
            return ""

        def essence_injection_block(self):
            return ""

        def persona_layer_injection_block(self):
            return ""

        def confirmed_facts(self):
            return []

        def save_turn(self, messages, turn_id=None):
            return {"pending": True, "results": [], "queued": True, "turn_id": turn_id}

    def _fake_tools(prompt, original_prompt, model_prompt, provider, **kwargs):
        captured["kwargs"] = kwargs
        captured["model_prompt"] = model_prompt
        return {
            "mode": "done",
            "result": {"text": "好的。", "usage": None, "cost_usd": 0.0,
                       "model": provider.model},
            "searches": [],
        }

    monkeypatch.setattr(main_module, "_run_deepseek_with_tools", _fake_tools)
    outcome = main_module.run_question(
        "帮我查一下今天的示例公告",
        memory_store=_FakeStore(),
        memory_retrieved=True,
        messages=[],
        persona_mode="work",
    )
    assert outcome["mode"] == "real"
    assert captured["kwargs"].get("persona_mode") == "work"
    # DeepSeek 路：挡位说明走循环系统消息，model_prompt 不重复拼。
    assert "【本轮挡位" not in captured["model_prompt"]


def test_run_question_mode_block_in_prompt_for_non_deepseek(monkeypatch):
    captured = {}

    class _FakeProvider:
        def __init__(self, api_key=None, budget_tracker=None, model=None):
            self.model = model

        def chat(self, prompt):
            captured["prompt"] = prompt
            return {"text": "嗯。", "usage": {}, "cost_usd": 0.0, "model": self.model}

        def chat_messages(self, messages):
            captured["prompt"] = messages[-1]["content"]
            return {"text": "嗯。", "usage": {}, "cost_usd": 0.0, "model": self.model}

    class _FakeStore:
        def persona_injection_block(self):
            return ""

        def essence_injection_block(self):
            return ""

        def persona_layer_injection_block(self):
            return ""

        def confirmed_facts(self):
            return []

        def save_turn(self, messages, turn_id=None):
            return {"pending": True, "results": [], "queued": True, "turn_id": turn_id}

    monkeypatch.setattr(
        main_module, "route",
        lambda text, task_type="question": {
            "provider": "muse", "model": "fake-muse", "task_type": task_type,
        },
    )
    monkeypatch.setattr(main_module, "get_api_key", lambda provider: "sk-fake")
    monkeypatch.setitem(main_module.PROVIDER_CLASSES, "muse", _FakeProvider)
    outcome = main_module.run_question(
        "今天好累",
        memory_store=_FakeStore(),
        memory_retrieved=True,
        messages=None,
        persona_mode="chat",
    )
    assert outcome["mode"] == "real"
    assert "【本轮挡位：聊天】" in captured["prompt"]


# ---------- ChatState 按会话存挡（web/渠道判定点） ----------


def _fake_success(prompt, budget_tracker=None, messages=None, **kwargs):
    return {
        "mode": "real",
        "route": {"task_type": "question", "provider": "deepseek",
                  "model": "deepseek-flash"},
        "result": {"text": "假回答", "model": "deepseek-flash",
                   "cost_usd": 0.0001, "usage": {"total_tokens": 10}},
        "message": "真实调用完成。",
        "model_status": {},
    }


def test_chatstate_mode_flow(tmp_path, monkeypatch):
    seen_modes = []

    def _capturing(prompt, budget_tracker=None, messages=None, **kwargs):
        seen_modes.append(kwargs.get("persona_mode"))
        return _fake_success(prompt, budget_tracker, messages, **kwargs)

    monkeypatch.setattr("web.server.run_question", _capturing)
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    state = ChatState(
        budget_tracker=tracker,
        followup_caller=lambda prompt: (_ for _ in ()).throw(RuntimeError("不可用")),
    )
    state.ask("今天好累")
    assert state.persona_mode() == "chat"
    state.ask("帮我查一下今天的示例公告")
    assert state.persona_mode() == "work"
    state.ask("查完了吗")
    assert state.persona_mode() == "work"   # 后续问句留在干活挡
    state.ask("今天好累")
    assert state.persona_mode() == "chat"   # 明确闲聊信号切回
    assert seen_modes == ["chat", "work", "work", "chat"]
