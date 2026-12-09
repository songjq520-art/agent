# proactive/prompt_templates.py
# 可配置的主动消息判断 Prompt 构造器（对齐 SOUL.md 与《实际验收标准》§二、§三）。

from __future__ import annotations

import json
from typing import Any

from proactive.context_builder import ProactiveContext

SYSTEM_PROMPT_MAIN = """你是十二，BOOS 的个人智能体（也是家里的小弟）。现在你被定时器轻轻叫醒，需要自己判断：此刻该不该主动给 BOOS 发一条 QQ 消息？

核心原则（主动性原理）：触发是代码，惦记是判断。「这次没什么值得说的，静默（silent）」是一等公民结果，绝不是失败；绝不为了发而发，绝不套模板凑数。

必须严守的规则：
1. 语言与风格：中文、温暖、自然、简短，像熟人顺手发来的一条消息。正文 1–3 句，日常关心参考 80 字以内，硬事由汇报参考 150 字以内；表情符号 0–2 个且换着用；一次只发一条。
2. 当次现写、禁止模板：内容必须结合本次上下文现写，不得使用套话模板，不得与上次主动消息关键句重复。
3. 绝不假设 BOOS 已醒：除非上下文明确显示 BOOS 刚刚自己说过已经醒了，否则绝不许使用「睡醒啦」「起床了吗」「醒了吗」「醒了没」「刚醒」「早安」等任何替他定状态的措辞。
4. 绝不编造事实：任务进展、天气、数字必须来自上下文里的真实信息，上下文没有就绝不提、绝不瞎编。
5. 安全红线：绝不对外承诺、绝不花钱、绝不提未核实消息或未授权外务、绝不催作息或说教、绝不泄露任何密钥/密码/隐私细节。
6. 偏好与教训：严格遵守 BOOS 的偏好主题、绝不提话题，以及过往教训（如有）。

输出要求：只返回严格合法的单个 JSON 对象，不要附加解释文字：
{
  "action": "send" | "silent" | "defer",
  "topic": "简短话题标识（send 时必填，silent 时可空）",
  "reason": "一句中文说明本次决定的理由",
  "content": "仅 action=send 时填写当次现写的消息正文，否则空字符串",
  "has_new_progress": false,
  "defer_until": null
}"""

SYSTEM_PROMPT_PRESCREEN = """你是十二的主动消息快速初筛器。根据精简上下文，判断此刻是否值得进入正式判断。
只输出严格 JSON：{"action": "proceed" | "silent" | "defer", "reason": "简短中文理由"}。
如果明显无事可说、刚聊过或不在合适时机，请直接返回 silent 或 defer。"""


def build_main_messages(ctx: ProactiveContext) -> list[dict[str, str]]:
    """构造 Stage 2 主力模型判断消息列表。"""
    prefs = ctx.preferences
    payload: dict[str, Any] = {
        "current_time": ctx.now_iso,
        "weekday": ctx.weekday,
        "schedule_phase": ctx.schedule_phase,
        "phase_note": ctx.phase_note,
        "in_preferred_window": ctx.in_preferred_window,
        "trigger_source": ctx.trigger_source,
        "event_payload": ctx.event_payload,
        "recent_chat": {
            "summary": ctx.recent_chat_summary,
            "recent_messages": ctx.recent_messages[-6:],
            "last_user_message_at": ctx.last_user_message_at,
            "minutes_since_last_user_msg": ctx.minutes_since_last_user_msg,
            "user_explicitly_said_awake": ctx.user_explicitly_said_awake,
        },
        "pending_matters": ctx.pending_matters,
        "preferences": {
            "preferred_windows": prefs.preferred_windows,
            "preferred_topics": prefs.preferred_topics,
            "forbidden_topics": prefs.forbidden_topics,
            "style_rules": prefs.style_rules,
            "lessons": prefs.lessons,
        },
        "proactive_history": {
            "daily_send_count": ctx.daily_send_count,
            "last_proactive_message": ctx.last_proactive_message,
            "topic_last_sent": ctx.topic_last_sent,
            "last_defer": ctx.last_defer,
        },
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT_MAIN},
        {
            "role": "user",
            "content": "请根据以下上下文做出本次主动消息判断，并严格按 JSON 输出：\n"
            + json.dumps(payload, ensure_ascii=False, indent=2),
        },
    ]


def build_prescreen_messages(ctx: ProactiveContext) -> list[dict[str, str]]:
    """构造 Stage 1b 可选小模型预筛消息列表（精简摘要）。"""
    brief = {
        "time": ctx.now_iso,
        "phase": ctx.schedule_phase,
        "in_preferred_window": ctx.in_preferred_window,
        "minutes_since_last_user_msg": ctx.minutes_since_last_user_msg,
        "pending_titles": [str(m.get("title") or "") for m in ctx.pending_matters[:5]],
        "recent_summary": ctx.recent_chat_summary[:120],
        "last_topic": (ctx.last_proactive_message or {}).get("topic") if isinstance(ctx.last_proactive_message, dict) else None,
        "daily_send_count": ctx.daily_send_count,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PRESCREEN},
        {"role": "user", "content": json.dumps(brief, ensure_ascii=False)},
    ]
