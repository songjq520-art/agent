# memory/speech_act.py（共享言语行为门，2026-12-13）
#
# 汉语疑问代词、疑问粒子和正反问格式是封闭功能类；这里按子句结构
# 判定问句/陈述/纠正/混合/含糊，供追问、场合、记忆入口和重要性共用。
# 纯标准库、无循环依赖。实词（地名、喜好、口误说法）不在这里穷举。

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ClauseAct:
    text: str
    act: str
    confidence: str
    evidence: tuple = ()
    question_slot: str | None = None


@dataclass(frozen=True)
class SpeechActResult:
    act: str
    confidence: str
    evidence: tuple
    clauses: tuple
    has_question: bool
    has_correction_signal: bool
    has_declarative: bool
    question_slot: str | None = None


_PLACE = (
    r"(?:哪儿|哪里|哪边|哪块|何处|"
    r"(?:哪|什么)(?:个)?(?:地方|城市|省|市|区|镇|村|小区|位置|地址))"
)
_WH = (
    r"(?:" + _PLACE +
    r"|什么(?:名字|东西|人|时候|情况)?|啥(?:子)?|哪个|哪一个|哪款|哪种|哪样"
    r"|谁|为什么|为啥|怎么样|怎么|咋样|咋|多少|干嘛"
    r"|几(?:岁|点|号)|几(?:个|年|月|天|次|块|元)(?:了|啊|呢|钱|$|[？?])|哪(?!怕))"
)
_WH_RE = re.compile(_WH)
_PLACE_RE = re.compile(_PLACE)
_ASK_FRAME_RE = re.compile(
    r"(?:你(?:还)?(?:知道|记得|清楚|明白)|还记得|告诉我|问一下|问你"
    r"|帮我(?:查|看|回忆)一下)"
)
_EMBEDDED_RE = re.compile(
    r"(?:我|他|她|他们|她们)(?:也|都)?"
    r"(?:知道|记得|明白|清楚|不清楚|不知道|不确定|不晓得|说不准"
    r"|忘了|忘记|不记得).*"
    r"(?:" + _WH + r"|是不是|能不能|有没有|会不会|要不要)"
)
_UNIVERSAL_RE = re.compile(
    r"(?:无论|不管|随便|凡是).*" + _WH +
    r"|(?:什么|啥|谁|哪儿|哪里|哪个|哪种|怎么样|怎么).{0,4}(?:都|也)"
)
_NEG_INDEFINITE_RE = re.compile(
    r"(?:没(?:有)?(?:什么|多少|谁)|不怎么|没(?:去|到|在)(?:哪儿|哪里|哪))"
)
_A_NOT_A_WORDS = (
    "是不是", "能不能", "可不可以", "有没有", "会不会", "要不要",
    "行不行", "对不对", "好不好", "记不记得", "知不知道", "喜不喜欢",
    "住不住", "爱不爱", "想不想", "懂不懂",
)
_NOT_QUESTION_IDIOMS = (
    "不得不", "说不定", "免不了", "差不多", "了不起", "怪不得",
    "恨不得", "忍不住", "对不起", "来不及", "顾不上", "舍不得",
    "大不了", "划不来", "了不得", "来不了", "受不了", "动不动",
)
_CORRECTION_RE = re.compile(
    r"^(?:不对|错了|不是|更正|纠正一下|改一下)(?:$|[，,：:\s])"
    r"|(?:说错了|记错了|搞错了|记岔了|打错了|口误|手误|手滑|嘴瓢)"
)
_COMMAND_RE = re.compile(r"^(?:记住|帮我|请你|请|给我|替我|麻烦你|麻烦帮我)")


def infer_question_slot(text):
    s = text or ""
    if re.search(r"(?:我叫|我的名字|我名字).*(?:什么|啥|谁)", s):
        return "user_name"
    if re.search(r"(?:你叫|助手叫|你的名字).*(?:什么|啥|谁)", s):
        return "agent_name"
    if (
        re.search(r"(?:住|家在|地址|住处|定居).*" + _PLACE, s)
        or re.search(r"(?:住|在|家在)哪(?!怕)", s)
        or re.search(r"我在" + _PLACE, s)
    ):
        return "residence"
    return None


_JI_LE_RE = re.compile(r"几(?:个|年|月|天|次|块|元)了$")


def _strip_indefinite_ji_le(s):
    """第一人称陈述里的「几X了」是不定量（住了几年了/工作几年了），
    不是提问；只剥这一截再查其余疑问信号，别整句放行。

    边界（2026-12-13 验收返修亲核）：无「了」的「住了几年」、
    带问号/句尾呢的、第二人称「你住了几年了」、无主语的
    「住在深圳几年了」仍按问句；询问框架（你知道我住了几年了）
    在调用方更早命中，不走这里。已/已经/都标记的完成式同理，
    但带「你」的不剥。
    """
    if not _JI_LE_RE.search(s):
        return s
    if re.match(r"^(?:其实|对了|说起来)?(?:我们|咱们|我|咱)", s):
        return _JI_LE_RE.sub("", s)
    if "你" not in s and re.search(r"(?:已经|已|都).{0,12}几(?:个|年|月|天|次|块|元)了$", s):
        return _JI_LE_RE.sub("", s)
    return s


_WHAT_RE = re.compile(r"什么|啥子|啥")


def _mask_indefinite_what(s):
    """遮掉非提问的什么/啥，剩下的作定语还是宾语都是提问。

    什么/啥是封闭功能类，不能靠动词白名单认（2026-12-13 真 API：
    「用什么键盘」的「用」不在旧表里，问句落了正式库）。非提问用法
    也是封闭的：任指（什么键盘都行）、否定不定（没买什么东西）、
    列举省略（键盘什么的）、条件/呼应不定（有什么事就说、
    什么便宜就买什么）。为什么/凭什么永远是提问，不遮。
    询问框架、正反问、句尾吗在调用方更早命中，不走这里。
    """
    correlative = len(_WHAT_RE.findall(s)) >= 2 and "就" in s

    def repl(m):
        prefix, suffix = s[:m.start()], s[m.end():]
        if prefix.endswith(("为", "凭")):
            return m.group()
        if m.group() == "什么" and re.match(r"的(?:$|[都也])", suffix):
            return "某"
        if re.match(r"[\u4e00-\u9fff]{0,6}?(?:都|也)", suffix):
            return "某"
        if correlative or (prefix.endswith("有") and "就" in suffix):
            return "某"
        if re.search(r"(?:没有|没|不|别|未|无)[\u4e00-\u9fff]{0,3}$", prefix):
            return "某"
        return m.group()

    return _WHAT_RE.sub(repl, s)


def _wh_argument(s):
    s = _mask_indefinite_what(_strip_indefinite_ji_le(s))
    if _PLACE_RE.search(s):
        return True
    if _WHAT_RE.search(s):
        return True
    if re.search(
        r"哪个|哪一个|哪款|哪种|哪样"
        r"|谁|多少|干嘛|几(?:岁|点|号)|几(?:个|年|月|天|次|块|元)(?:了|啊|呢|钱|$|[？?])",
        s,
    ):
        return True
    if re.search(r"(?<!不)(?:怎么样|怎么|咋样|咋)", s):
        return True
    return bool(re.search(r"(?:住|在|去|到|是)哪(?!怕)|^哪(?!怕)", s))


def _a_not_a(s):
    if any(w in s for w in _A_NOT_A_WORDS):
        return True
    cleaned = s
    for word in _NOT_QUESTION_IDIOMS:
        cleaned = cleaned.replace(word, "")
    return bool(re.search(r"([\u4e00-\u9fff])(?:不|没)\1", cleaned))


def is_question_clause(clause):
    """返回 (act, confidence, evidence)，act 为 question/ambiguous/declarative。"""
    s = (clause or "").strip()
    core = s.rstrip("。！；;，,、 ").strip()
    if not core:
        return "declarative", "low", ()
    if core.endswith(("？", "?")):
        return "question", "high", ("punct_question",)
    core = core.rstrip("。！；;，,、 ").strip()
    if _EMBEDDED_RE.search(core):
        return "ambiguous", "medium", ("embedded_wh",)
    # 句尾吗/么（什么的么不算）和正反问是硬提问，压过任指/否定不定：
    # 「没什么事吗」「我是不是用什么都行」仍是问句。
    if core.endswith("吗") or (core.endswith("么")
                                and not core.endswith("什么")):
        return "question", "high", ("final_q_particle",)
    if _a_not_a(core):
        return "question", "high", ("a_not_a",)
    if re.search(r"为什么|为啥|凭什么", core):
        # 「为什么都这么贵」里的都是范围副词，不是任指。
        return "question", "high", ("wh_argument",)
    if _UNIVERSAL_RE.search(core):
        # 任指本身不是提问；但单值槽壳里的任指值不能直接落槽。
        if re.search(r"(?:我住|我叫|你叫).*" + _WH, core):
            return "ambiguous", "medium", ("universal_slot",)
        return "declarative", "high", ("universal_wh",)
    if _NEG_INDEFINITE_RE.search(core):
        return "declarative", "high", ("negative_indefinite",)
    if _ASK_FRAME_RE.search(core) and (
        _WH_RE.search(core) or _a_not_a(core)
        or core.endswith(("吗", "呢", "不", "没"))
    ):
        return "question", "high", ("ask_frame",)
    if _wh_argument(core):
        return "question", "high", ("wh_argument",)
    if core.endswith("呢"):
        return "question", "high", ("final_q_particle",)
    if re.search(r"(?:记得|知道|清楚|明白|有|是|行|好)(?:不|没)$", core):
        return "question", "high", ("final_not",)
    if core.endswith("吧") and core not in ("好吧", "行吧", "算了吧"):
        return "question", "medium", ("speculative_ba",)
    return "declarative", "high", ()


def _split_clauses(text):
    sentences = re.findall(r"[^。！？；\n]+[。！？；]?", text or "")
    out = []
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        # 询问/嵌入框架跨逗号仍是一个言语行为，不能从从句抠陈述。
        if _ASK_FRAME_RE.search(s) or _EMBEDDED_RE.search(s):
            out.append(s)
            continue
        tail = s[-1] if s[-1] in "？?" else ""
        body = s[:-1] if tail else s.rstrip("。！；;")
        parts = [p.strip() for p in re.split(r"[，,、]", body) if p.strip()]
        if tail and parts:
            parts[-1] += tail
        out.extend(parts or [s])
    return out


def analyze_speech_act(text, *, history=None):
    s = (text or "").strip()
    clauses = []
    for part in _split_clauses(s):
        act, confidence, evidence = is_question_clause(part)
        if act == "declarative" and _CORRECTION_RE.search(part):
            act, evidence = "correction_signal", ("correction_signal",)
        elif act == "declarative" and _COMMAND_RE.search(part):
            act, evidence = "command", ("command",)
        clauses.append(ClauseAct(
            part, act, confidence, tuple(evidence),
            infer_question_slot(part) if act == "question" else None,
        ))
    has_question = any(c.act == "question" for c in clauses)
    has_correction = any(c.act == "correction_signal" for c in clauses)
    has_declarative = any(
        c.act == "declarative" and len(c.text.rstrip("。！？!?")) >= 3
        for c in clauses
    )
    has_ambiguous = any(c.act == "ambiguous" for c in clauses)
    has_command = any(c.act == "command" for c in clauses)
    if has_question and re.match(r"^(?:如果|假设|假如|要是|万一)", s):
        act = "question"
    elif has_question and has_declarative:
        act = "mixed"
    elif has_correction:
        act = "correction"
    elif has_question:
        act = "question"
    elif has_ambiguous:
        act = "ambiguous"
    elif has_command and not has_declarative:
        act = "command"
    else:
        act = "declarative"
    if any(c.confidence == "high" and c.act in ("question", "correction_signal")
           for c in clauses):
        confidence = "high"
    elif has_ambiguous or any(c.confidence == "medium" for c in clauses):
        confidence = "medium"
    else:
        confidence = "high" if clauses else "low"
    slot = next((c.question_slot for c in clauses if c.question_slot), None)
    if has_question and slot is None:
        slot = infer_question_slot(s)
    evidence = tuple(dict.fromkeys(
        e for c in clauses for e in c.evidence))
    return SpeechActResult(
        act, confidence, evidence, tuple(clauses), has_question,
        has_correction, has_declarative, slot,
    )


def split_declarative_clauses(text):
    return [c.text for c in analyze_speech_act(text).clauses
            if c.act in ("declarative", "command")]
