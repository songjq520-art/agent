# tools/response_tact.py（分寸第一期 T2：场合判断 + 共享不满识别 + 唯一分寸块）
#
# 设计口径：
#   - 复用既有 turn_kind / persona_mode，不另起平行分类器；
#   - SceneDecision 结构化输出场合、纠正类型、是否要求更短、置信度与理由代码；
#   - 自然不满识别靠结构模式（与 memory/correction_inbox.detect_dissatisfaction 共享）；
#   - 语义兜底仅在低置信且像纠正/任务调整时调用传入的 model_caller 至多一次，
#     高置信零调用，失败静默降级；
#   - tact_block 为全项目唯一的短分寸块生成源（第一期固定保守版，不按模型分档）。

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import re

# 分寸第一期 T5：会话级临时分寸 TTL（具名常量，默认 4 轮衰减，防整晚电报体）。
SESSION_TACT_PREFER_SHORT_TTL = 4
SESSION_TACT_NO_REPEAT_CONFIRM_TTL = 4

from memory.correction_text import _detect_correction
from memory.speech_act import analyze_speech_act
from tools.persona_mode import (
    CHAT,
    WORK,
    _has_chat_signal,
    _has_task_signal,
    classify_persona_mode,
)

logger = logging.getLogger(__name__)

SCENE_CHAT = "chat"
SCENE_QUESTION = "question"
SCENE_TASK = "task"
SCENE_CORRECTION = "correction"
SCENE_FOLLOWUP = "followup"
ALL_SCENES = (
    SCENE_CHAT,
    SCENE_QUESTION,
    SCENE_TASK,
    SCENE_CORRECTION,
    SCENE_FOLLOWUP,
)

# 共享不满分类常量（与 memory/correction_inbox.py 一致）。
CAT_TOO_LONG = "too_long"
CAT_MISSED_CONTEXT = "missed_context"
CAT_TONE = "tone"
CAT_FACT_CORRECTION = "fact_correction"
CAT_OVER_CONFIRM = "over_confirm"
CAT_DISSATISFIED = "dissatisfied"

# ---------- 自然不满结构模式（按优先级从高到低） ----------

_OVER_CONFIRM_RE = re.compile(
    r"(?:别|不要|不用)(?:再|老|总|一直)?(?:问我|问了|确认)"
    r"|问这么多|直接做(?:就行|吧|就好)?"
)

_TOO_LONG_RE = re.compile(
    r"(?:还是|太|有点|实在太)长了"
    r"|(?:还是|太|有点|实在太)?(?:太长|啰嗦|废话太多|话太多|说太多)"
    r"|长篇大论|别说这么多|不要说这么多"
    r"|(?:说|写|讲|回)?(?:简单点|简单一点|简短点|简短一点|短点|短一点|精简点|精简一点|说重点|挑重点|讲重点)"
    r"|(?:不用|别|不要)(?:再)?(?:解释|展开|铺陈|列这么多|说那么多)"
)

_MISSED_CONTEXT_RE = re.compile(
    r"答非所问|没接住|没听懂|不是这个意思|驴唇不对马嘴|没接上|接不上话|跑题了|偏题了"
)

_TONE_RE = re.compile(
    r"语气|态度|太冷了|冷冰冰|生硬|说教|别教育我|公文腔|像个机器人|跟个机器人"
)

_FACT_DISSATISFACTION_PHRASES = (
    "你说错了", "说错了", "记错了", "你记错了", "搞错了",
    "不对，应该是", "应该是", "其实是", "我说的是",
    "纠正一下", "更正一下",
)

_DISSATISFIED_RE = re.compile(
    r"你怎么又|又来了|烦死了|真没用|太差了|很失望"
)

# 问句标记（供 question / followup 判定）
_QUESTION_ENDINGS = ("？", "?", "吗", "呢", "嘛")
_QUESTION_WORDS = (
    "怎么样", "怎么", "为什么", "多少", "什么", "哪里", "哪个", "几",
    "是不是", "能不能", "可不可以", "有没有", "记得不", "知道不",
)

# 闲聊打招呼短句
_GREETING_EXACT = frozenset({
    "在吗", "在不在", "你好", "您好", "hi", "hello", "嗨", "早", "早安",
    "晚安", "谢谢", "谢谢你", "多谢", "哈哈", "哈哈哈", "嗯嗯", "哦哦",
})

# 低置信模糊调整/潜在不满信号（仅当规则层未能高置信命中时触发可选兜底）
_AMBIGUOUS_ADJUST_RE = re.compile(
    r"^(?:别这样|不要这样|换个方式|换一种|不是这样|太麻烦|这样不行|算了换|别这么)"
)

# 句子里带长期事实/偏好信号的轻标记（用于保留 reasons，不替代门卫）
_EMBEDDED_FACT_OR_PREF_RE = re.compile(
    r"(?:以后|每天|每周|每月|习惯|从今天起|打算|决定|计划"
    r"|喜欢|爱吃|爱喝|不吃|不能吃|过敏|讨厌|忌口|我住|我叫|放在|放右边|放左边|记住)"
)


@dataclass(frozen=True)
class SceneDecision:
    scene: str  # chat|question|task|correction|followup
    persona_mode: str
    turn_kind: str | None
    correction_kind: str | None  # fact|style|both
    correction_category: str | None
    wants_shorter: bool
    confidence: str  # high|medium|low
    reasons: tuple[str, ...]


def detect_style_signals(text):
    """独立识别所有命中的表达方式/互动分寸不满信号（按优先级排序，互不吞并）。"""
    s = (text or "").strip()
    if len(s) < 2:
        return ()
    hits = []
    if _OVER_CONFIRM_RE.search(s):
        hits.append(CAT_OVER_CONFIRM)
    if _TOO_LONG_RE.search(s):
        hits.append(CAT_TOO_LONG)
    if _MISSED_CONTEXT_RE.search(s):
        hits.append(CAT_MISSED_CONTEXT)
    if _TONE_RE.search(s):
        hits.append(CAT_TONE)
    if _DISSATISFIED_RE.search(s):
        hits.append(CAT_DISSATISFIED)
    return tuple(hits)


def detect_style_correction(text):
    """识别对表达方式/互动分寸的不满（不含纯事实纠正）。命中返回主类别，否则 None。

    注意把用户表达自身状态（「有点无聊」「今天好累」「烦。」）与对十二不满分开。
    """
    signals = detect_style_signals(text)
    return signals[0] if signals else None


def _has_over_confirm_signal(decision):
    return bool(
        isinstance(decision, SceneDecision)
        and (
            decision.correction_category == CAT_OVER_CONFIRM
            or f"style_{CAT_OVER_CONFIRM}" in (decision.reasons or ())
        )
    )


def detect_dissatisfaction_category(text):
    """共享不满识别（给 correction_inbox.detect_dissatisfaction 复用）。

    按既有优先级返回分类：over_confirm > too_long > missed_context >
    tone > fact_correction > dissatisfied；未命中返回 None。
    """
    s = (text or "").strip()
    if len(s) < 2:
        return None
    if _OVER_CONFIRM_RE.search(s):
        return CAT_OVER_CONFIRM
    if _TOO_LONG_RE.search(s):
        return CAT_TOO_LONG
    if _MISSED_CONTEXT_RE.search(s):
        return CAT_MISSED_CONTEXT
    if _TONE_RE.search(s):
        return CAT_TONE
    if any(p in s for p in _FACT_DISSATISFACTION_PHRASES):
        return CAT_FACT_CORRECTION
    if _DISSATISFIED_RE.search(s):
        return CAT_DISSATISFIED
    return None


def _has_fact_correction(text):
    s = (text or "").strip()
    if not s:
        return False
    if _detect_correction(s) is not None:
        return True
    return any(p in s for p in _FACT_DISSATISFACTION_PHRASES)


def _is_question_like(text):
    return analyze_speech_act(text or "").has_question


def _fallback_with_caller(text, history, model_caller):
    """低置信模糊句可选语义兜底：最多 1 次调用，异常/无效输出静默降级返回 None。"""
    if model_caller is None:
        return None
    hist_lines = []
    for m in (history or [])[-4:]:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            role = "用户" if m.get("role") == "user" else "助手"
            hist_lines.append(f"{role}：{m['content'][:80]}")
    prompt = (
        "判断用户这句话是不是对助手表达方式的纠正或任务调整，只返回一个标签：\n"
        "style:too_long / style:over_confirm / style:tone / style:missed_context / "
        "fact / task / chat\n"
        f"最近对话：\n{chr(10).join(hist_lines) or '（无）'}\n"
        f"用户最新一句：{text}"
    )
    try:
        raw = model_caller(prompt)
    except Exception:
        logger.warning("分寸场合兜底调用失败，按保守规则降级。", exc_info=True)
        return "ERROR"
    tag = (raw or "").strip().lower()
    if not tag:
        return None
    for prefix in ("style:too_long", "style:over_confirm", "style:tone", "style:missed_context"):
        if prefix in tag:
            return prefix
    if "fact" in tag:
        return "fact"
    if "task" in tag:
        return "task"
    if "chat" in tag:
        return "chat"
    return None


def decide_scene(
    text,
    *,
    history=None,
    task_state=None,
    turn_kind=None,
    persona_mode=None,
    prev_mode=None,
    model_caller=None,
):
    """在现有 classify_turn + 双挡之后生成结构化 SceneDecision。"""
    s = (text or "").strip()
    has_active_task = bool(
        isinstance(task_state, dict) and (task_state.get("last_task") or "").strip()
    )
    resolved_mode = (
        persona_mode
        if persona_mode in (CHAT, WORK)
        else classify_persona_mode(
            s,
            prev_mode=prev_mode,
            turn_kind=turn_kind,
            has_active_task=has_active_task,
        )
    )

    reasons = []
    style_signals = detect_style_signals(s)
    style_cat = style_signals[0] if style_signals else None
    fact_corr = _has_fact_correction(s)
    wants_shorter = CAT_TOO_LONG in style_signals

    # 混合句保留事实/偏好线索，避免记忆门卫只看 scene 一刀切。
    has_embedded_fact = bool(s and _EMBEDDED_FACT_OR_PREF_RE.search(s))

    # 1. 纠正（事实 / 方式 / 两者兼有；wants_shorter 与 over_confirm 独立识别，reasons 留全量代码）
    if style_cat or fact_corr:
        if style_cat and fact_corr:
            corr_kind = "both"
            corr_cat = style_cat
            reasons.append("fact_correction")
            reasons.extend(f"style_{sig}" for sig in style_signals)
            reasons.append("fact_and_style_correction")
        elif style_cat:
            corr_kind = "style"
            corr_cat = style_cat
            reasons.extend(f"style_{sig}" for sig in style_signals)
        else:
            corr_kind = "fact"
            corr_cat = CAT_FACT_CORRECTION
            reasons.append("fact_correction")
        if has_embedded_fact:
            reasons.append("contains_fact_or_preference")
        return SceneDecision(
            scene=SCENE_CORRECTION,
            persona_mode=resolved_mode,
            turn_kind=turn_kind,
            correction_kind=corr_kind,
            correction_category=corr_cat,
            wants_shorter=wants_shorter,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 2. 明确任务（含活跃任务上的 followup_delta）
    if s and _has_task_signal(s):
        reasons.append("explicit_task_signal")
        if has_embedded_fact:
            reasons.append("task_with_preference")
        return SceneDecision(
            scene=SCENE_TASK,
            persona_mode=WORK,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 2b. 明确非打招呼问句压过上游 chitchat（共享言语行为门）。
    _speech = analyze_speech_act(s)
    _real_questions = [
        c for c in _speech.clauses
        if c.act == "question" and c.confidence == "high"
        and c.text.rstrip("。！？!?~～ ").lower() not in _GREETING_EXACT
    ]
    if _real_questions:
        reasons.append("speech_act_question")
        if has_embedded_fact:
            reasons.append("contains_fact_or_preference")
        return SceneDecision(
            scene=(SCENE_FOLLOWUP if turn_kind == "followup_question"
                   else SCENE_QUESTION),
            persona_mode=resolved_mode, turn_kind=turn_kind,
            correction_kind=None, correction_category=None,
            wants_shorter=False, confidence="high", reasons=tuple(reasons),
        )

    # 3. 明确闲聊 / 状态 / 打招呼（优先拦住无任务时的 followup_delta 闲聊补句）
    stripped_core = s.rstrip("。！？!?~～ ").lower()
    if turn_kind == "chitchat" or stripped_core in _GREETING_EXACT or (s and _has_chat_signal(s)):
        reasons.append("chitchat_signal")
        if has_embedded_fact:
            reasons.append("chat_with_fact")
        return SceneDecision(
            scene=SCENE_CHAT,
            persona_mode=resolved_mode,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 4. 活跃任务上的增量调整（先检查是否为低置信模糊抱怨/调整，如「别这样弄」）
    is_ambiguous_adjust = bool(s and _AMBIGUOUS_ADJUST_RE.match(s))
    if turn_kind == "followup_delta" and (has_active_task or prev_mode == WORK) and not is_ambiguous_adjust:
        reasons.append("active_task_followup_delta")
        if has_embedded_fact:
            reasons.append("task_with_preference")
        return SceneDecision(
            scene=SCENE_TASK,
            persona_mode=WORK,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 5. 短追问（接上文）
    if turn_kind == "followup_question":
        reasons.append("followup_question")
        if has_embedded_fact:
            reasons.append("contains_fact_or_preference")
        return SceneDecision(
            scene=SCENE_FOLLOWUP,
            persona_mode=resolved_mode,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 6. 问事
    if s and _is_question_like(s):
        reasons.append("question_signal")
        if has_embedded_fact:
            reasons.append("contains_fact_or_preference")
        return SceneDecision(
            scene=SCENE_QUESTION,
            persona_mode=resolved_mode,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="high",
            reasons=tuple(reasons),
        )

    # 7. 低置信模糊调整：仅此分支可触发可选语义兜底（最多 1 次）
    if is_ambiguous_adjust:
        reasons.append("ambiguous_adjustment")
        fb = _fallback_with_caller(s, history, model_caller)
        if fb == "ERROR":
            reasons.append("fallback_caller_failed")
        elif fb and fb.startswith("style:"):
            fb_cat = fb.split(":", 1)[1]
            reasons.append(f"fallback_{fb}")
            return SceneDecision(
                scene=SCENE_CORRECTION,
                persona_mode=resolved_mode,
                turn_kind=turn_kind,
                correction_kind="style",
                correction_category=fb_cat,
                wants_shorter=(fb_cat == CAT_TOO_LONG),
                confidence="medium",
                reasons=tuple(reasons),
            )
        elif fb == "fact":
            reasons.append("fallback_fact")
            return SceneDecision(
                scene=SCENE_CORRECTION,
                persona_mode=resolved_mode,
                turn_kind=turn_kind,
                correction_kind="fact",
                correction_category=CAT_FACT_CORRECTION,
                wants_shorter=False,
                confidence="medium",
                reasons=tuple(reasons),
            )
        elif fb == "task":
            reasons.append("fallback_task")
            return SceneDecision(
                scene=SCENE_TASK,
                persona_mode=WORK,
                turn_kind=turn_kind,
                correction_kind=None,
                correction_category=None,
                wants_shorter=False,
                confidence="medium",
                reasons=tuple(reasons),
            )
        # 兜底失败/无结果/判 chat → 保守按 chat（或保持 resolved_mode）
        return SceneDecision(
            scene=SCENE_CHAT,
            persona_mode=resolved_mode,
            turn_kind=turn_kind,
            correction_kind=None,
            correction_category=None,
            wants_shorter=False,
            confidence="low",
            reasons=tuple(reasons),
        )

    # 8. 其余拿不准：保守归 chat（安全与门卫不放宽）
    reasons.append("default_chat")
    if turn_kind == "followup_delta" and not has_active_task:
        reasons.append("chat_followup_delta")
    if has_embedded_fact:
        reasons.append("chat_with_fact")
    return SceneDecision(
        scene=SCENE_CHAT,
        persona_mode=resolved_mode,
        turn_kind=turn_kind,
        correction_kind=None,
        correction_category=None,
        wants_shorter=False,
        confidence="medium",
        reasons=tuple(reasons),
    )


def tact_block(decision, *, session_tact=None):
    """全项目唯一的短分寸块生成源（第一期固定保守版）。

    返回拼入系统提示/model_prompt 的短指令；decision 为 None 时返回空串。
    """
    if not isinstance(decision, SceneDecision):
        return ""
    parts = []
    has_over_confirm = _has_over_confirm_signal(decision)
    if decision.scene == SCENE_CORRECTION:
        handled_specific = False
        if decision.wants_shorter:
            parts.append(
                "用户嫌刚才太长。直接给压缩后的结果，只留结论和必要项，"
                "不解释你会改，不重复原清单的展开说明；关键事实、数字和安全确认不许丢。"
            )
            handled_specific = True
        if has_over_confirm:
            parts.append(
                "用户嫌确认太多。能直接办的直接给结果，不反复反问；"
                "涉及删改、外部操作或高风险的安全确认照旧不可跳过，只把确认问得更短。"
            )
            handled_specific = True
        if not handled_specific:
            if decision.correction_kind == "fact":
                parts.append(
                    "用户在纠正事实。直接按新事实接话并简短确认已改好，"
                    "不复述旧账本、不反复追问。"
                )
            else:
                parts.append(
                    "用户在纠正表达方式。直接按要求调整并给结果，"
                    "不道歉解释过程、不重复前文。"
                )
        if decision.correction_kind == "both" and handled_specific:
            parts.append("同时按用户纠正后的新事实作答。")
    elif decision.scene == SCENE_CHAT:
        parts.append(
            "本轮是陪聊。先接话，一两句即可；不讲课、不列选项、不证明自己记得什么。"
        )
    elif decision.scene == SCENE_FOLLOWUP:
        parts.append(
            "接上文的短追问。先答被问到的那一点，不重讲整件事。"
        )
    elif decision.scene == SCENE_TASK:
        parts.append(
            "直接办，结果先行，只报必要影响，不补无关建议。"
        )
    elif decision.scene == SCENE_QUESTION:
        parts.append(
            "直接回答问题，结论先行，只补必要说明，不发散铺陈。"
        )

    # 会话级临时分寸叠加（当轮指令未覆盖时补上）
    st = session_tact if isinstance(session_tact, dict) else {}
    if st.get("prefer_short") and not decision.wants_shorter:
        parts.append(
            "本会话近期偏好简短：只留结论和必要项，不展开铺陈；"
            "关键事实、数字和安全确认不许丢。"
        )
    if st.get("no_repeat_confirm") and not (
        decision.scene == SCENE_CORRECTION and has_over_confirm
    ):
        parts.append(
            "本会话少反问：能直接办的直接给结果，高风险安全确认照旧不可跳过、问得更短即可。"
        )

    if not parts:
        return ""
    return "【本轮分寸】" + "".join(parts)


def update_session_tact(current, decision, *, now_iso=None):
    """按本轮 SceneDecision 更新会话级临时分寸（可序列化 dict，带 TTL 衰减）。

    返回 (active_for_turn, next_state)：
      - active_for_turn：本轮立即生效的临时分寸快照（喂给 tact_block / 透视）；
      - next_state：本轮结束后存回会话的状态（后续轮次逐轮衰减，切大任务加速衰减）。
    """
    cur = dict(current) if isinstance(current, dict) else {}
    ts = now_iso or datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    triggered_short = bool(isinstance(decision, SceneDecision) and decision.wants_shorter)
    triggered_no_confirm = _has_over_confirm_signal(decision)
    decay_step = (
        2
        if (
            isinstance(decision, SceneDecision)
            and decision.scene == SCENE_TASK
            and decision.turn_kind == "new_task"
        )
        else 1
    )

    active = {}
    nxt = {}

    if triggered_short:
        active["prefer_short"] = True
        active["prefer_short_ttl"] = SESSION_TACT_PREFER_SHORT_TTL
        nxt["prefer_short"] = True
        nxt["prefer_short_ttl"] = SESSION_TACT_PREFER_SHORT_TTL
    elif cur.get("prefer_short") and int(cur.get("prefer_short_ttl") or 0) > 0:
        cur_ttl = int(cur.get("prefer_short_ttl") or 0)
        active["prefer_short"] = True
        active["prefer_short_ttl"] = cur_ttl
        rem = max(0, cur_ttl - decay_step)
        nxt["prefer_short"] = rem > 0
        nxt["prefer_short_ttl"] = rem
    else:
        active["prefer_short"] = False
        active["prefer_short_ttl"] = 0
        nxt["prefer_short"] = False
        nxt["prefer_short_ttl"] = 0

    if triggered_no_confirm:
        active["no_repeat_confirm"] = True
        active["no_repeat_confirm_ttl"] = SESSION_TACT_NO_REPEAT_CONFIRM_TTL
        nxt["no_repeat_confirm"] = True
        nxt["no_repeat_confirm_ttl"] = SESSION_TACT_NO_REPEAT_CONFIRM_TTL
    elif cur.get("no_repeat_confirm") and int(cur.get("no_repeat_confirm_ttl") or 0) > 0:
        cur_ttl = int(cur.get("no_repeat_confirm_ttl") or 0)
        active["no_repeat_confirm"] = True
        active["no_repeat_confirm_ttl"] = cur_ttl
        rem = max(0, cur_ttl - decay_step)
        nxt["no_repeat_confirm"] = rem > 0
        nxt["no_repeat_confirm_ttl"] = rem
    else:
        active["no_repeat_confirm"] = False
        active["no_repeat_confirm_ttl"] = 0
        nxt["no_repeat_confirm"] = False
        nxt["no_repeat_confirm_ttl"] = 0

    if active["prefer_short"] or active["no_repeat_confirm"]:
        active["updated_at"] = ts
    elif cur.get("updated_at"):
        active["updated_at"] = cur["updated_at"]

    if nxt["prefer_short"] or nxt["no_repeat_confirm"]:
        nxt["updated_at"] = ts
    else:
        nxt = {}

    return active, nxt
