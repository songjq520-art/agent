# tests/test_response_tact_20261211.py（T2：场合判断 + 分寸块 + followup_delta 解耦）
#
# 覆盖口径：
#   - SceneDecision 结构化字段齐全、不可变；
#   - followup_delta 解耦：无活跃任务且上一挡 chat → 留 chat；有活跃任务或上一挡 work → work；
#   - 自然不满确定性模式：「还是长了，说简单点」→ style+wants_shorter；
#     「别再问我」→ over_confirm；「有点无聊」不是对助手不满；
#   - 事实+方式同句 → correction_kind="both"，互不吞；
#   - 语义兜底：高置信零调用；低置信+假 caller 生效；假 caller 抛错安全降级；
#   - tact_block 唯一生成源：含具体行为指令，风格缩短同时包含压缩与保真指令，
#     且不含「像真人一样」；
#   - 闲聊夹事实/任务夹偏好保留 reasons 标记。

import pytest

from memory.correction_inbox import detect_dissatisfaction
from tools.persona_mode import classify_persona_mode
from tools.response_tact import (
    SceneDecision,
    decide_scene,
    detect_style_correction,
    tact_block,
)


def test_followup_delta_decoupled_in_persona_mode():
    # 闲聊补句：上一挡 chat、无活跃任务 → 留 chat，不再硬切 work。
    assert classify_persona_mode(
        "罐头也行，就是别太甜的",
        prev_mode="chat",
        turn_kind="followup_delta",
        has_active_task=False,
    ) == "chat"
    # 有活跃任务 → 切 work。
    assert classify_persona_mode(
        "范围再放大一点",
        prev_mode="chat",
        turn_kind="followup_delta",
        has_active_task=True,
    ) == "work"
    # 上一挡已是 work → 留 work。
    assert classify_persona_mode(
        "换成第二个",
        prev_mode="work",
        turn_kind="followup_delta",
        has_active_task=False,
    ) == "work"
    # 明确任务信号照常进 work。
    assert classify_persona_mode(
        "帮我扩大范围",
        prev_mode="chat",
        turn_kind="followup_delta",
        has_active_task=False,
    ) == "work"


@pytest.mark.parametrize(
    "text,expected_cat",
    [
        ("还是长了，说简单点", "too_long"),
        ("太长了，说重点", "too_long"),
        ("不用解释这么多，简短点", "too_long"),
        ("别再问我", "over_confirm"),
        ("别再问我了", "over_confirm"),
        ("不要再问我行不行", "over_confirm"),
        ("说话太生硬了", "tone"),
    ],
)
def test_detect_style_correction_and_inbox_shared(text, expected_cat):
    assert detect_style_correction(text) == expected_cat
    assert detect_dissatisfaction(text) == expected_cat


@pytest.mark.parametrize(
    "text",
    [
        "在吗，有点无聊",
        "今天有点无聊",
        "累了",
        "好想吃桃子",
        "罐头也行，就是别太甜的",
    ],
)
def test_non_dissatisfaction_not_misclassified(text):
    assert detect_style_correction(text) is None
    assert detect_dissatisfaction(text) is None


def test_decide_scene_core_cases():
    # 1. 闲聊补句
    d_chat = decide_scene(
        "罐头也行，就是别太甜的",
        history=[{"role": "user", "content": "有点馋桃子"}],
        task_state=None,
        turn_kind="followup_delta",
        prev_mode="chat",
    )
    assert isinstance(d_chat, SceneDecision)
    assert d_chat.scene == "chat"
    assert d_chat.persona_mode == "chat"
    assert d_chat.correction_kind is None

    # 2. 风格不满（还是长了，说简单点）
    d_short = decide_scene("还是长了，说简单点", prev_mode="work", turn_kind="new_task")
    assert d_short.scene == "correction"
    assert d_short.correction_kind == "style"
    assert d_short.correction_category == "too_long"
    assert d_short.wants_shorter is True
    assert d_short.confidence == "high"

    # 3. 事实 + 风格同句（both，互不吞）
    d_both = decide_scene(
        "不对，杯子放右边，而且说简单点",
        prev_mode="chat",
        turn_kind="new_task",
    )
    assert d_both.scene == "correction"
    assert d_both.correction_kind == "both"
    assert d_both.wants_shorter is True
    assert d_both.correction_category == "too_long"

    # 4. 明确任务
    d_task = decide_scene("帮我列一个周末出游清单", prev_mode="chat", turn_kind="new_task")
    assert d_task.scene == "task"
    assert d_task.persona_mode == "work"

    # 5. 短追问
    d_fu = decide_scene(
        "杯子呢？",
        history=[{"role": "user", "content": "我把杯子放右边"}],
        turn_kind="followup_question",
        prev_mode="chat",
    )
    assert d_fu.scene == "followup"

    # 6. 问事
    d_q = decide_scene("雾港市明天天气怎么样？", prev_mode="chat", turn_kind="new_task")
    assert d_q.scene == "question"


def test_mixed_sentences_preserve_reasons():
    d_chat_fact = decide_scene("哈哈今天好累，对了以后我杯子放右边", prev_mode="chat", turn_kind="new_task")
    assert any("fact" in r or "preference" in r for r in d_chat_fact.reasons)

    d_task_pref = decide_scene("帮我挑个餐厅，我以后都不吃香菜", prev_mode="chat", turn_kind="new_task")
    assert d_task_pref.scene == "task"
    assert any("preference" in r or "fact" in r for r in d_task_pref.reasons)


def test_semantic_fallback_three_states():
    # State 1: high confidence → 0 calls
    calls = []

    def _counting_caller(prompt):
        calls.append(prompt)
        return "style:too_long"

    d_hi = decide_scene(
        "还是长了，说简单点",
        prev_mode="chat",
        turn_kind="new_task",
        model_caller=_counting_caller,
    )
    assert d_hi.confidence == "high"
    assert len(calls) == 0

    # State 2: low confidence + ambiguous adjustment → calls at most once and refines
    d_low_ok = decide_scene(
        "别这样弄",
        history=[{"role": "assistant", "content": "长篇大论..."}],
        prev_mode="work",
        turn_kind="followup_delta",
        model_caller=_counting_caller,
    )
    assert len(calls) == 1
    assert d_low_ok.scene == "correction"
    assert d_low_ok.correction_kind == "style"
    assert d_low_ok.wants_shorter is True

    # State 3: low confidence + failing caller → graceful fallback, no exception
    def _boom_caller(prompt):
        raise RuntimeError("flash unavailable")

    d_low_fail = decide_scene(
        "别这样弄",
        history=[{"role": "assistant", "content": "长篇大论..."}],
        prev_mode="chat",
        turn_kind="new_task",
        model_caller=_boom_caller,
    )
    assert d_low_fail.scene == "chat"
    assert "fallback_caller_failed" in d_low_fail.reasons


def test_tact_block_concrete_and_fidelity_instructions():
    d_chat = decide_scene("在吗，有点无聊", prev_mode="chat", turn_kind="chitchat")
    b_chat = tact_block(d_chat)
    assert "陪聊" in b_chat
    assert "不证明自己记得" in b_chat
    assert "像真人一样" not in b_chat

    d_short = decide_scene("还是长了，说简单点", prev_mode="work", turn_kind="new_task")
    b_short = tact_block(d_short)
    assert "压缩" in b_short or "只留结论" in b_short
    assert "关键事实" in b_short and "安全确认" in b_short
    assert "像真人一样" not in b_short

    # 会话临时分寸：上轮嫌长，本轮普通问事仍受 prefer_short 约束
    d_q = decide_scene("那出发前带什么？", prev_mode="work", turn_kind="new_task")
    b_q_short = tact_block(d_q, session_tact={"prefer_short": True, "prefer_short_ttl": 3})
    assert "简短" in b_q_short and "安全确认" in b_q_short
