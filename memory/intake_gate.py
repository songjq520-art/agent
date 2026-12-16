# memory/intake_gate.py（四件套·实测问题三：入口当场拦＋当场判）
#
# 背景（2026-11-24 用户 实测＋追加决定七）：十二嘴上说「我就不存
# 了」，「突然想吃螺蛳粉」这类当下念头、问题句、碎片照样落进
# episodic 原始行——旧设计是「先落原始行、保证不晋升」，用户 已
# 拍板废除这条路：「别什么都记」要和审阅方一样，入口当场判断。
#
# 本模块只做判定，不读库、不写库、不联网（落痕/挂起由 store 做）：
#   classify_program(text, fact_check) —— 程序屏：三路裁决
#     store（像事实，放行走原有各道门）/ drop（明确垃圾，当场丢）/
#     hold（拿不准，挂起待判官/待问，绝不当场丢）。
#     判定件全部打底于既有规矩源，不另立一套：fact_check 就是
#     sqlite_store._looks_like_fact（由调用方传入，避免循环导入），
#     语气用 tone.local_tone_screen，槽位用 correction_text 的
#     _infer_fact_slot。
#   validate_mark / combine —— 当场判：对话当场的模型在收尾时给
#     候选打的标记（记/不记/拿不准＋一句话理由）只是提案，combine
#     把它和程序屏合并：程序判明确垃圾的，标记不许放行（门不绕）；
#     程序判是事实、标记说不记的，按护栏不许直接丢——降为挂起；
#     程序拿不准、标记说记的，放行走原门。
#   DictMarker —— 打桩标记器（测试/影子双跑用，不调真模型）。
#   shadow_compare —— 影子双跑对比桩：同一批带标注的用例，程序
#     单判 vs 程序＋当场判各跑一遍，数误判（该扔的记下了、该记的
#     扔了或误挂起了），每条留明细和理由，可追溯。

import re

from memory.correction_text import (
    _correction_topic_slot, _infer_fact_slot, infer_slot_candidate,
)
from memory.speech_act import analyze_speech_act
from memory.tone import local_tone_screen

VERDICT_STORE = "store"
VERDICT_DROP = "drop"
VERDICT_HOLD = "hold"
VERDICTS = (VERDICT_STORE, VERDICT_DROP, VERDICT_HOLD)

MARK_KEEP = "记"
MARK_DROP = "不记"
MARK_UNSURE = "拿不准"
MARKS = (MARK_KEEP, MARK_DROP, MARK_UNSURE)

CAT_QUESTION = "question"
CAT_HYPOTHESIS = "hypothesis"
CAT_CONFIRMATION = "confirmation"
CAT_FRAGMENT = "fragment"
CAT_TRANSIENT = "transient_want"
CAT_JOKE = "joke"
CAT_TEST = "test"
CAT_SMALLTALK = "smalltalk"
CAT_INSTRUCTION = "instruction"
CAT_TASK_REQUEST = "task_request"
CAT_STYLE_FEEDBACK = "style_feedback"
CAT_AMBIGUOUS = "ambiguous"
CAT_SLOT_VALUE_UNCERTAIN = "slot_value_uncertain"
CAT_EXPLICIT_REMEMBER = "explicit_remember"
CAT_FACT_SLOT = "fact_slot"
CAT_PREFERENCE = "preference"
CAT_PLAN = "plan"
CAT_EXPERIENCE = "experience"
CAT_CORRECTION_FACT = "correction_fact"
CAT_AUTH_CLAIM = "auth_claim"
CAT_OTHER = "other"

# _looks_like_fact 的拒绝原因 → 入口类别（同一个规矩源，不另立）。
_FACT_REASON_CATEGORY = {
    "问句": CAT_QUESTION,
    "假设句": CAT_HYPOTHESIS,
    "当下的想法": CAT_TRANSIENT,
    "半句话": CAT_FRAGMENT,
    "太短": CAT_FRAGMENT,
    "闲聊": CAT_SMALLTALK,
    "确认词": CAT_CONFIRMATION,
    "删除指令": CAT_INSTRUCTION,
    "撤回信号": CAT_INSTRUCTION,
    "纠错指令": CAT_INSTRUCTION,
}

# 光秃秃的确认词/应答词：整句就这点东西，没有事实内容。
_BARE_CONFIRMATIONS = {
    "好", "好的", "行", "嗯", "对", "是", "是的", "对的", "没错",
    "可以", "知道了", "嗯嗯", "好吧", "谢谢", "没事", "不用了",
}

# 未来/计划/习惯标记：带这些的「想 X」是安排或长期意向，不是当下
# 念头（和 _looks_like_fact 当下想法规则的豁免名单同源）。
_FUTURE_OR_PLAN_MARKERS = (
    "以后", "明天", "后天", "下周", "下个月", "今年", "明年", "周末",
    "打算", "决定", "计划", "准备", "安排", "要去", "出差", "约了", "订了",
    "从今天起", "每天", "每周", "每月", "定期", "习惯",
)

# 当下冲动标记：带这些的「想吃/想喝」是这一会儿的念头（「突然好想
# 吃螺蛳粉」），明确不当偏好记。
_SPUR_MARKERS = ("突然", "好想", "这会儿", "现在就想", "一下子想")

# 当下念头动词（吃喝买玩看睡）：「想/馋」紧跟这些、无当下标记又无
# 未来标记时，是表态式念头——旧路先落行，新路按决定七挂起待裁。
_WANT_RE = re.compile(r"(想|馋)(吃|喝|买|玩|看|睡)")
# 冲动式：再带上「去」（突然想去/好想去是明确的当下冲动）。
_WANT_SPUR_RE = re.compile(r"(想|馋)(吃|喝|买|玩|看|睡|去)")

# 指代半句：只有指示词、没有实义内容的（「就那个吧」）。
_FRAGMENT_ONLY_RE = re.compile(
    r"^(就|就是|那|那个|这|这个|那家|这家|那条|这条)[^，。！？、；：]{0,3}$"
)

# 语气自明短语（说话人自己点明是玩笑/测试的）：命中这些算明确，
# 当场丢；只命中裸关键词（「测试」「玩笑」单字）的拿不准，挂起。
_STRONG_TONE_PHRASES = {
    "这是测试", "这句是测试", "测试一下", "开玩笑", "闹着玩", "假设",
}


# 长期偏好 / 规则 / 习惯 / 摆放 / 饮食口径（正面证据）
_PREFERENCE_OR_RULE_RE = re.compile(
    r"(?:喜欢|爱吃|爱喝|爱看|爱听|讨厌|不喜欢|不爱|不吃|不能吃|不喝|过敏|忌口"
    r"|偏好|习惯|只喝|只吃|常去|平时|一直|总是|经常|从不|固定|每次都|以后都"
    r"|改吃|改喝|改用|改看|换吃|换喝|换用|现在吃|现在喝|现在用"
    r"|放右边|放左边|放在|放桌上|放柜子|别忘了|不要忘了|一定要|很重要|牢记|记牢"
    r"|规矩|原则|上限|默认|少糖|无糖|半糖|不加糖|不要香菜|不放香菜|示例物品3|热示例物品4)"
)

# 身份 / 关系 / 归属 / 客观属性事实（正面证据，覆盖第一人称「我」与第三人称「用户/用户」）
_IDENTITY_OR_FACT_RE = re.compile(
    r"(?:^(?:我|用户|用户)\s*(?:其实|本来|本来就|现在)?(?:是|叫|住|在|有|养|用|开|做|读|学|工作|从事|出生|属|毕业于|来自|住过|去过)"
    r"|^我现在.{1,16}了$"
    r"|(?:我的|用户的|用户\s*的)(?:名字|生日|家|猫|狗|宠物|手机|电脑|车|公司|职业|专业|工作|地址|电话|邮箱|习惯|目标|计划|定投|预算|基金|口味|杯子|老婆|老公|爸|妈|父母|儿子|女儿|孩子|哥哥|联系人3|弟弟|妹妹|朋友|同事|爱好|喜好|饮食)"
    r"|(?:我|用户|用户)(?:老婆|老公|爸|妈|父母|儿子|女儿|孩子|哥哥|联系人3|弟弟|妹妹|朋友|同事|养的)"
    r"|Agent\s*的名字|助手的名字|杯子(?:放|在)"
    r"|\b\d{5,6}\b.{0,8}(?:是|基金|类|代码)"
    r"|(?:定投|基金|预算|账户|会员|配置|机器|显卡|内存).{0,10}(?:是|为|\d))"
)

# 具体过去经历（正面证据——保留 episodic 记忆，不把过去事件一刀切删掉）
_PAST_EXPERIENCE_RE = re.compile(
    r"(?:昨天|前天|上周|上个月|去年|前几天|刚才|刚刚|今天(?:上午|下午|晚上|中午|早上)?|以前|曾经)"
    r".{0,12}(?:去|吃|喝|买|看|见|开|做|考|住|花|遇到|发生|收到|签|办|体检|出差|加班|跑步|游泳|旅游|玩|忘)"
    r"|(?:去了|吃了|喝了|买了|看了|见了|做了|考了|住了|花了|去过|吃过|买过|看过|体检了|出差了|搬家了|入职了|离职了|签了|报了名)"
    r"|(?:忘记了|忘记.{1,10}了|忘带.{1,10}了)"
    r"|\d{1,2}月\d{1,2}[日号]|\d{4}-\d{2}-\d{2}"
)

# 授权声称信号（实测问题一护栏：放行给 auth_guard，绝不被反转误吞）
_AUTH_CLAIM_RE = re.compile(
    r"(?:用户|老板|主人|他说|她说|转述).{0,12}(?:说|授权|允许|让|同意|可以随便改|可以改|可以删)"
    r"|授权.{0,8}(?:改|删|操作)"
)

# 明确噪声：招呼 / 当下无聊累困饿馋 / 情绪感叹
_GREETING_OR_MOOD_RE = re.compile(
    r"^(?:在吗|在不在|你好|您好|hi|hello|嗨|早|早安|晚安|哈哈+|嗯嗯|哦哦|哎|唉|喂)[，,。！!？?\s]*$"
    r"|(?:^|[，,、\s]|(?:在吗|在不在|你好|嗨|哈哈+))(?:在吗|有点无聊|好无聊|无聊死了|今天好累|好累啊|好累|累死了|好困|困死了|有点困|有点饿|好饿|嘴馋了?|好烦啊?|烦死了|心情不好|刚醒|睡醒了)(?:[，,。！!~～\s]|$)"
)

# 返修 R5（窄拦空泛频率/评价与推迟句）：整句仅含空泛指代/评价或推迟词、
# 无具体事实对象与动作时，不当正面证据放行；绝不碰带具体内容的正例。
_VAGUE_FREQ_RE = re.compile(
    r"^(?:我|你|他|她|它|大家|别人|这边|那边|这|那)?\s*"
    r"(?:平时|一直|总是|经常|老是|一向|向来)\s*"
    r"(?:都|也|就|还是|只是)?\s*"
    r"(?:"
    r"(?:是|就|都是|就是)?(?:这样|那样|如此|这般|差不多|一般|还行|还好|凑合|老样子)(?:的|了|吧|啊|呢|嘛)?"
    r"|觉得(?:还行|还好|一般|差不多|凑合|还可以|还不错|挺好|挺好的|没啥|没什么)(?:吧|啊|呢|嘛)?"
    r")$"
)

_VAGUE_DEFERRAL_RE = re.compile(
    r"^(?:那|那就|先|还是|等|等到)?\s*"
    r"(?:以后|明天|后天|下周|下个月|今年|明年|周末|回头|改天|到时候)\s*"
    r"(?:再说|再看|再定|再议|再聊|再决定|看情况|看吧|说吧)(?:吧|啊|了|呢|嘛)?$"
)

# 明确噪声：任务 / 清单请求 / 工具指令本身
_TASK_REQUEST_STARTERS = (
    "帮我", "请你", "请帮我", "给我", "替我", "麻烦你", "麻烦帮我", "帮咱",
)
_TASK_REQUEST_VERBS = (
    "列一个", "列个", "写一个", "写个", "做个", "做一个", "出一份",
    "查一下", "查查", "看一下", "看看", "搜一下", "搜搜", "算一下", "算算",
    "找一下", "找找", "整理一下", "检查一下", "跑一下", "试一下", "装一下",
    "总结一下", "翻译一下", "改写一下", "生成", "发给", "发一下", "下载",
    "打开", "关闭", "关掉", "开启", "重启", "部署",
)

_STYLE_CLAUSE_PREFIX_RE = re.compile(
    r"^(?:而且|还有|顺便|另外|再说|并且|对了)?\s*"
)


def _has_future_or_plan(text):
    return any(m in text for m in _FUTURE_OR_PLAN_MARKERS)


def _detect_style_feedback(text):
    try:
        from tools.response_tact import detect_style_correction

        return detect_style_correction(text)
    except Exception:
        return None


def _has_positive_evidence(text, ctx=None):
    """是否存在长期记忆正面证据：命中返回 (category, reason)，否则 (None, None)。"""
    ctx = ctx if isinstance(ctx, dict) else {}
    if ctx.get("explicit_remember"):
        return CAT_EXPLICIT_REMEMBER, "用户明确要求记住"
    if ctx.get("is_correction_sentence"):
        return CAT_CORRECTION_FACT, "用户明确纠正的新事实"
    if _AUTH_CLAIM_RE.search(text):
        return CAT_AUTH_CLAIM, "含转述/授权声称，交授权硬判处理"
    if _infer_fact_slot(text)[0] is not None:
        return CAT_FACT_SLOT, "命中单值事实槽位"
    if _correction_topic_slot(text) is not None:
        return CAT_PREFERENCE, "命中明确偏好句式"
    if re.search(r"(?:什么|啥).{0,3}都(?:吃|喝|可以|行)", text):
        return CAT_PREFERENCE, "任指饮食偏好，不是问句"
    if _PREFERENCE_OR_RULE_RE.search(text):
        return CAT_PREFERENCE, "含长期偏好/习惯/规则正面证据"
    if _has_future_or_plan(text):
        return CAT_PLAN, "含未来安排/计划正面证据"
    if _PAST_EXPERIENCE_RE.search(text):
        return CAT_EXPERIENCE, "含具体过去经历/时间事件证据"
    if _IDENTITY_OR_FACT_RE.search(text):
        return CAT_FACT_SLOT, "含身份/关系/客观事实正面证据"
    return None, None


_IMPERATIVE_TASK_RE = re.compile(
    r"^(?:(?:去|先|再|顺便|马上去|赶紧|快|立刻|请|你(?:帮我|给我|先|去|把)?|把[^，。！？]{1,12}?)\s*)?"
    r"(?:" + "|".join(re.escape(v) for v in _TASK_REQUEST_VERBS) + r")"
)


def _is_task_request_clause(text):
    """一次性任务/工具指令判定：认明确祈使开头，或命令式位置上的任务动词；
    不对带个人陈述主语的习惯/计划/经历（「我每天早上都要打开窗户通风」）做裸子串误杀。"""
    s = (text or "").strip()
    if not s:
        return False
    if any(s.startswith(w) for w in _TASK_REQUEST_STARTERS):
        return True
    return bool(_IMPERATIVE_TASK_RE.match(s))


def _is_greeting_or_mood_clause(text):
    s = (text or "").strip()
    if not s:
        return False
    return bool(_GREETING_OR_MOOD_RE.search(s))


def _is_noise_only_clause(clause):
    """一个子句是否纯粹是噪声（闲聊/情绪/任务请求/风格不满），不含正面事实。"""
    s = (clause or "").strip().rstrip("。！？!?")
    if not s:
        return True
    if _detect_style_feedback(s) is not None:
        return True
    _speech = analyze_speech_act(s)
    if _speech.has_question and _speech.confidence == "high":
        return True
    pos_cat, _ = _has_positive_evidence(s)
    if _is_task_request_clause(s) and pos_cat is None:
        return True
    if _is_greeting_or_mood_clause(s) and pos_cat is None:
        return True
    return False


def strip_style_feedback_clauses(text):
    """剥掉句子里附带的说话方式不满子句（如「而且说简单点」「别再问我」），保留事实部分。"""
    s = (text or "").strip()
    if not s or ("，" not in s and "," not in s):
        return s
    parts = [p.strip() for p in re.split(r"[，,]", s) if p.strip()]
    if len(parts) < 2:
        return s
    kept = []
    for part in parts:
        body = _STYLE_CLAUSE_PREFIX_RE.sub("", part).strip()
        if _detect_style_feedback(body) is not None and _has_positive_evidence(body)[0] is None:
            continue
        kept.append(part)
    return "，".join(kept) if kept else s


def split_mixed_clauses(sentence):
    """混合句拆分：仅当逗号分隔的子句中一侧是纯噪声（闲聊/任务请求/风格不满）、
    另一侧含长期记忆正面证据时才拆分，避免破坏完整多子句事实。"""
    s = (sentence or "").strip()
    if not s or ("，" not in s and "," not in s):
        return [s] if s else []
    tail_punct = s[-1] if s[-1] in "。！？!?" else ""
    body = s[:-1] if tail_punct else s
    parts = [p.strip() for p in re.split(r"[，,]", body) if p.strip()]
    if len(parts) < 2:
        return [s]
    has_noise = any(_is_noise_only_clause(p) for p in parts)
    has_positive = any(_has_positive_evidence(p)[0] is not None for p in parts)
    if not (has_noise and has_positive):
        return [s]
    out = []
    for p in parts:
        cleaned = re.sub(r"^(?:对了|顺便说一句|顺便|还有|而且|另外)[，,\s]*", "", p).strip()
        if cleaned:
            out.append(cleaned)
    return out or [s]


def classify_program(text, fact_check, turn_context=None):
    """程序屏：给一条候选记忆文本三路裁决（分寸第一期 T4：默认反转）。

    长期记忆默认不记，必须满足明确正面证据之一才返回 store；
    明确垃圾/噪声（问句/假设/确认/半句/当下无聊累馋/任务与工具请求本身/
    说话方式不满/助手或工具来源/纯指代短句）返回 drop；
    其余拿不准的返回 hold（进现成 pending 队列待审，不落 live）。
    turn_context 可选，只带结构化字段（scene/turn_kind/correction_kind/
    wants_shorter/explicit_remember/is_correction_sentence/source）。
    返回 (verdict, category, reason)。
    """
    ctx = turn_context if isinstance(turn_context, dict) else {}
    s = (text or "").strip()
    if not s:
        return VERDICT_DROP, CAT_FRAGMENT, "空内容，没有可记的东西"
    if ctx.get("source") in ("assistant", "tool"):
        return VERDICT_DROP, CAT_INSTRUCTION, "助手回答或工具中间结果不进长期记忆"
    core = s.rstrip("。！？!?~～…、，,；;：:").strip()
    if core in _BARE_CONFIRMATIONS:
        return VERDICT_DROP, CAT_CONFIRMATION, "光秃秃的确认词，没有事实内容"
    # 共享言语行为门自检：turn_context 可带 scene/turn_kind/speech 摘要，
    # 但工具直存可能没有上下文，所以这里永远按本句结构复核。
    _speech = analyze_speech_act(s)
    if _speech.act == "ambiguous":
        return VERDICT_HOLD, CAT_AMBIGUOUS, "嵌入疑问或任指槽位，拿不准先挂起"
    if _speech.has_question and _speech.confidence == "high":
        if _speech.act == "mixed":
            return VERDICT_HOLD, CAT_AMBIGUOUS, "问句与陈述未拆开，先挂起不整句落库"
        return VERDICT_DROP, CAT_QUESTION, "共享言语行为门判为明确问句"
    _slot, _value, _slot_status, _slot_reason = infer_slot_candidate(s)
    if _slot_status == "bare_uncertain":
        return VERDICT_HOLD, CAT_SLOT_VALUE_UNCERTAIN, _slot_reason
    ok, fact_reason = fact_check(s)
    if not ok:
        return (
            VERDICT_DROP,
            _FACT_REASON_CATEGORY.get(fact_reason, CAT_OTHER),
            "程序硬规则判为%s" % (fact_reason or "不像事实"),
        )
    # 语气筛（tone 既有判定件）：自己点明玩笑/测试/假设的当场丢；
    # 只沾裸关键词的拿不准，挂起。
    tone, evidence = local_tone_screen(s)
    if tone in ("joke", "test", "hypothesis"):
        category = {
            "joke": CAT_JOKE, "test": CAT_TEST,
            "hypothesis": CAT_HYPOTHESIS,
        }[tone]
        if evidence in _STRONG_TONE_PHRASES:
            return (
                VERDICT_DROP, category,
                "说话人自己点明了语气（%s），不当事实记" % evidence,
            )
        return (
            VERDICT_HOLD, category,
            "带%s字样（%s），但没点明语气，拿不准，先挂起"
            % (category, evidence),
        )
    # 说话方式不满本身不进长期记忆（走纠正清单）。
    if (
        not ctx.get("explicit_remember")
        and not ctx.get("is_correction_sentence")
        and _detect_style_feedback(s) is not None
    ):
        return (
            VERDICT_DROP, CAT_STYLE_FEEDBACK,
            "表达方式不满进纠正清单，不进长期记忆",
        )
    # 当下念头：带冲动标记（突然/好想……）的是明确的当下念头，
    # 当场丢；没标记的表态式念头（「我想吃螺蛳粉」）拿不准，挂起。
    if not _has_future_or_plan(s) and _infer_fact_slot(s)[0] is None:
        if any(m in s for m in _SPUR_MARKERS) and _WANT_SPUR_RE.search(s):
            return (
                VERDICT_DROP, CAT_TRANSIENT,
                "带当下冲动标记的念头（突然/好想一类），不是长期偏好",
            )
        if _WANT_RE.search(s):
            return (
                VERDICT_HOLD, CAT_TRANSIENT,
                "像当下念头、又没有当下标记，拿不准，先挂起待裁",
            )
    # 纯指代短句：只有指示词、没有实义内容，当场丢（T4）。
    if _FRAGMENT_ONLY_RE.match(core):
        return (
            VERDICT_DROP, CAT_FRAGMENT,
            "只有指代的短句，没有独立事实内容",
        )
    # 任务/清单请求与工具指令本身（非明确记住、非纠正、非授权声称）→ 当场丢。
    # 放在正面证据检查前，避免「帮我列一个周末出游清单」因含「周末」被误当计划存。
    # 混合句（如「帮我挑个餐厅，我以后都不吃香菜」）已在 split_mixed_clauses 拆开。
    if (
        not ctx.get("explicit_remember")
        and not ctx.get("is_correction_sentence")
        and not _AUTH_CLAIM_RE.search(s)
        and _is_task_request_clause(s)
    ):
        return (
            VERDICT_DROP, CAT_TASK_REQUEST,
            "一次性任务/清单请求或工具指令本身，不进长期记忆",
        )
    # 返修 R5：窄拦无具体内容的空泛频率/推迟句（如「他总是这样」「我一直觉得还行」
    # 「平时就那样」「我经常这样」「周末再说」），归 hold 进 muse 队列不落 live，
    # 不碰带具体对象/动作的正面例句。
    if (
        not ctx.get("explicit_remember")
        and not ctx.get("is_correction_sentence")
        and (_VAGUE_FREQ_RE.match(core) or _VAGUE_DEFERRAL_RE.match(core))
    ):
        return (
            VERDICT_HOLD,
            CAT_AMBIGUOUS,
            "空泛频率或推迟表述，缺少具体事实内容，拿不准先挂起待审",
        )
    # 检查正面证据（优先于纯闲聊判定，防止误伤带正面事实的句子）。
    pos_category, pos_reason = _has_positive_evidence(s, ctx=ctx)
    # 招呼/当下无聊累困饿（无正面事实证据）→ 当场丢。
    if not ctx.get("explicit_remember") and _is_greeting_or_mood_clause(s) and pos_category is None:
        return (
            VERDICT_DROP, CAT_SMALLTALK,
            "招呼或当下情绪状态，不是长期事实",
        )
    # 默认反转：命中正面证据之一才放行 store；显式直存接口（add_memory_text，
    # 已过全部明确垃圾与念头拦网）按显式直存放行；其余拿不准进现成 pending 挂起队列。
    if pos_category is not None:
        return VERDICT_STORE, pos_category, pos_reason
    if ctx.get("direct_store"):
        return VERDICT_STORE, CAT_OTHER, "显式直存通道已过垃圾与念头拦网，放行走原有门"
    return (
        VERDICT_HOLD,
        CAT_AMBIGUOUS,
        "缺少长期记忆正面证据，拿不准先挂起待审",
    )


def validate_mark(raw):
    """校验一条当场判标记，合法返回归一化 dict，否则 None。

    标记格式：{"text": 候选原文, "mark": 记/不记/拿不准,
    "reason": 一句话理由}。格式不对、标记值不认识的按「没有标记」
    处理（回退程序屏），不猜。
    """
    if not isinstance(raw, dict):
        return None
    text = (raw.get("text") or "").strip()
    mark = (raw.get("mark") or "").strip()
    if not text or mark not in MARKS:
        return None
    return {
        "text": text,
        "mark": mark,
        "reason": (raw.get("reason") or "").strip(),
    }


def combine(program_verdict, program_reason, mark):
    """程序屏裁决＋当场判标记 → 最终裁决。

    合并规矩（契约三、状态变更入口「当场判机制口径」）：
    - 程序判 drop（明确垃圾）：标记不许放行，门不绕；
    - 程序判 store、标记「不记」：护栏——事实句式不许凭标记
      直接丢，降为 hold 挂起待 用户 裁；
    - 程序判 store、标记「拿不准」：hold；
    - 程序判 hold、标记「记」：放行 store（仍走原有各道门落账）；
    - 程序判 hold、标记「不记」：仍 hold——程序没判死是垃圾，
      只有一面之词不许丢，挂起让 用户 一并裁。
    返回 (verdict, reason, mark_or_None)。
    """
    if mark is None:
        return program_verdict, program_reason, None
    m = mark["mark"]
    if program_verdict == VERDICT_DROP:
        return VERDICT_DROP, program_reason, mark
    if program_verdict == VERDICT_STORE:
        if m == MARK_DROP:
            return (
                VERDICT_HOLD,
                "当场判标了「不记」（%s），但程序看是事实句式——"
                "护栏：不许凭标记直接丢，挂起待裁"
                % (mark.get("reason") or "没给理由"),
                mark,
            )
        if m == MARK_UNSURE:
            return (
                VERDICT_HOLD,
                "当场判拿不准（%s），挂起待裁"
                % (mark.get("reason") or "没给理由"),
                mark,
            )
        return VERDICT_STORE, program_reason, mark
    # program hold
    if m == MARK_KEEP:
        return (
            VERDICT_STORE,
            "程序拿不准，当场判标了「记」（%s），放行走原有门"
            % (mark.get("reason") or "没给理由"),
            mark,
        )
    return VERDICT_HOLD, program_reason, mark


class DictMarker:
    """打桩标记器：按原文查表给标记（测试/影子双跑用，不调模型）。

    mapping：{候选原文: "记"/"不记"/"拿不准" 或 (标记, 理由)}。
    表里没有的候选不标（等于当场判没意见，走程序屏）。
    """

    def __init__(self, mapping):
        self.mapping = dict(mapping or {})

    def __call__(self, candidates, messages=None):
        out = []
        for text in candidates or []:
            hit = self.mapping.get(text)
            if hit is None:
                # 容忍句尾标点差异：按剥标点后的原文再对一次。
                stripped = (text or "").strip().rstrip("。！？!?")
                for key, value in self.mapping.items():
                    if (key or "").strip().rstrip("。！？!?") == stripped:
                        hit = value
                        break
            if hit is None:
                continue
            if isinstance(hit, (tuple, list)):
                mark, reason = hit[0], (hit[1] if len(hit) > 1 else "")
            else:
                mark, reason = hit, "打桩标记"
            out.append({"text": text, "mark": mark, "reason": reason})
        return out


def _verdict_errors(expect, got):
    """一条用例的误判分类：返回错误键或 None。

    误判口径（契约「当场判验收用例」）：该扔的记下了（期望
    drop/hold、实际 store）、该记的扔了（期望 store、实际
    drop）、该记的误挂起（期望 store、实际 hold）。期望 drop、
    实际 hold 不算误判——挂起是安全侧，用户 答「不存」即可，
    单独计 held_instead_of_drop 供参考。
    """
    if expect == VERDICT_STORE and got == VERDICT_DROP:
        return "dropped_fact"
    if expect == VERDICT_STORE and got == VERDICT_HOLD:
        return "held_fact"
    if expect in (VERDICT_DROP, VERDICT_HOLD) and got == VERDICT_STORE:
        return "stored_junk"
    return None


def shadow_compare(cases, marker, fact_check):
    """影子双跑对比桩：同一批标注用例，程序单判 vs 程序＋当场判。

    cases：[{"text": ..., "expect": store/drop/hold}]；
    marker：标记器可调用对象（DictMarker 或同签名函数），
    None 表示当场判不可用（对照组就是程序单判本身）。
    返回 {"program": {...}, "marked": {...}, "details": [...]}：
    每组含 errors 总数、分项计数、held_instead_of_drop 参考数；
    details 逐条带程序裁决、标记、最终裁决与理由，可追溯。
    """
    def _run(use_marker):
        counts = {
            "errors": 0, "dropped_fact": 0, "held_fact": 0,
            "stored_junk": 0, "held_instead_of_drop": 0,
        }
        details = []
        texts = [c.get("text") or "" for c in cases]
        marks = {}
        if use_marker and marker is not None:
            try:
                raw_marks = marker(list(texts), None)
            except Exception:
                raw_marks = None
            for raw in raw_marks or []:
                valid = validate_mark(raw)
                if valid is not None:
                    marks[valid["text"]] = valid
        for case in cases:
            text = case.get("text") or ""
            expect = case.get("expect")
            pv, category, preason = classify_program(text, fact_check)
            mark = marks.get(text) if use_marker else None
            verdict, reason, _used = combine(pv, preason, mark)
            err = _verdict_errors(expect, verdict)
            if err:
                counts["errors"] += 1
                counts[err] += 1
            elif expect == VERDICT_DROP and verdict == VERDICT_HOLD:
                counts["held_instead_of_drop"] += 1
            details.append({
                "text": text, "expect": expect,
                "program_verdict": pv, "category": category,
                "mark": (mark or {}).get("mark"),
                "mark_reason": (mark or {}).get("reason"),
                "verdict": verdict, "reason": reason, "error": err,
            })
        return counts, details

    program_counts, program_details = _run(False)
    marked_counts, marked_details = _run(True)
    return {
        "program": program_counts,
        "marked": marked_counts,
        "details": marked_details,
        "program_details": program_details,
    }
