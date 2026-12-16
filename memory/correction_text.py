# memory/correction_text.py（纠错文本判断：撤回、纠正、玩笑、身份陈述）
# 从 memory/mem0_store.py 拆出来，行为不变。

import json
import re
from dataclasses import dataclass, field
from memory.money_slots import SLOT_AGENT_NAME, SLOT_USER_NAME
from memory.redaction import _normalize_memory_text
from memory.speech_act import analyze_speech_act

# ---------- 聊天纠错的意图识别（供 Mem0Store.add_turn 用） ----------
# 只认明确的纠错说法，宁可漏认、不要误认——普通聊天绝不能触发纠错。
# “我不是”要特别小心：“我不是很确定”只是犹豫，不是纠错；所以
# “我不是”后面必须跟一个替换说法（“而是/其实是/，新说法”），
# 否则不触发（见 _detect_correction）。

# _CORRECTION_PHRASES（纠错说法，2026-11-22 通用纠正）：认“用户在说之前
# 那个说法不对、现在改成这样”这个意思，不只认“不对”两个字。
# 分三档——
# - 否定句式（“不是/我不是”）：新说法在“而是/其实是”后面，或第一个
#   逗号后面；句中（“我住深圳，不是北京”）时新说法在“不是”前面；
# - 指令式（“改一下/更正/纠正一下”）：后面必须跟一个像事实的新说法，
#   光秃秃一个短名词（“改一下名字”）是指令，不是纠正；
# - 其余：说法后面那句就是新说法（“我现在住深圳了”里“住深圳了”前面
#   补一个“我”，拼回整句；“不对，应该是深圳”里先剥掉“应该是”）。
_CORRECTION_PHRASES = (
    "你记错了", "我之前说错了", "之前说错了", "我之前记错了", "之前记错了",
    "刚才说错了", "刚才记错了", "记错了", "说错了", "搞错了", "记岔了",
    "纠正一下", "更正一下", "更正", "改一下",
    "不对", "错了", "我不是", "不是", "其实是", "其实", "应该是",
    "我现在", "搬到", "搬去", "换成",
)

# _CORRECTION_NEGATION（否定句式）：见上。
_CORRECTION_NEGATION = ("不是", "我不是")

# _CORRECTION_INSTRUCTION（指令式说法）：后面跟的新说法必须像事实
# （够长，或带一个事实动词），不然只是个指令对象（“改一下名字”）。
_CORRECTION_INSTRUCTION = ("改一下", "更正一下", "更正", "纠正一下")

# _CORRECTION_FACT_VERBS（事实动词）：指令式说法后面认新说法时用。
_CORRECTION_FACT_VERBS = (
    "住", "在", "是", "喜欢", "爱", "叫", "吃", "喝", "去", "有",
    "会", "能", "要", "想", "做", "买", "定", "看", "听", "玩",
    "用", "开", "回", "来",
)

# _CORRECTION_WEAK（弱信号说法）：“其实/其实是/应该是/我现在/搬到/
# 搬去/换成”本身也常出现在普通陈述里（“其实我喜欢用 Go 写代码”只是
# 在说一个新喜好，不是在改旧说法），所以多两道收紧：
# - “我现在”只认“……了”（状态变了），不认“现在喜欢……”这种现状陈述；
# - 弱信号后面跟的新说法不能以否定/让步开头（“也不是很喜欢吃”只是在
#   否定，不是在给替换说法），强信号（“不对/不是/错了……”）不受这条限。
_CORRECTION_WEAK = ("其实", "其实是", "应该是", "我现在", "搬到", "搬去", "换成")

# _CORRECTION_FACT_PREFIXES（新说法句首的引导词）：“不对，应该是深圳”
# 里新说法是“应该是深圳”——引导词剥掉剩“深圳”，再由调用方按槽位
# 补成整句（见 sqlite_store._complete_correction_fragment）。
_CORRECTION_FACT_PREFIXES = ("应该是", "其实是", "其实")

# _CORRECTION_SEPARATORS（纠错说法前面能跟的分隔符）：纠错说法必须在
# 句首，或在句号/逗号/换行之后——比如“我喜欢科幻电影。不对，我喜欢
# 纪录片。”这种一句里先肯定后纠正的也认；但“我觉得不对劲”里的
# “不对”前面是“得”，不是分隔符，不认。
_CORRECTION_SEPARATORS = set("。！？；\n，、： ")

# _CORRECTION_ALLOWED_BEFORE（纠错说法前面能跟的字）：分隔符，或人称
# 代词——“我记错了，我住深圳”里“记错了”前面是“我”，以前的分隔符
# 规则把它拦掉了（只认句首或分隔符之后）；“我昨天记错了开会时间”
# 里“记错了”前面是“天”，还是不认。
_CORRECTION_ALLOWED_BEFORE = _CORRECTION_SEPARATORS | set("我你他她它这那")

# _BUDUI_BOUNDARY（“不对”后面能跟的字）：“不对”后面必须是个边界，
# 不然可能是“不对劲/不对头”这种词的一部分——“不对劲，我先走了”
# 不是纠错。标点、语气词（啊/呀/哦/呢/吧）、人称（我/你/他/这/那）
# 都算边界；其他汉字（劲/头/味/路……）不算。
_BUDUI_BOUNDARY = set("，。：、；！？\n \t啊呀哦呢吧我你他她它这那是")

# _CHINESE_NUMERALS（挑候选时认的中文数字）：“第 1 条”里的 1 是阿拉伯
# 数字，“第一个”里的“一”是中文数字，都认。
_CHINESE_NUMERALS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# 单值属性槽（2026-11-22 通用纠正 · 隐式更新）：一句话里只能有一个值的
# 属性——住处、名字。同一槽位出现不同值时，新值取代旧值；没说纠正词
# 只是直接说了新事实时也一样（“我住北京”在库、“我住深圳”新说 →
# 深圳取代北京，不并存）。故意收得窄：只认这三个槽，喜欢/爱吃这类
# 能同时是真的偏好不算槽位冲突（“喜欢喝示例物品9”和“喜欢喝示例物品5”可以并存）。
# 放在这里（而不是 sqlite_store.py）是因为 _detect_correction 也要用它
# 给“我现在”划界：纯正则，不引别的模块，不循环依赖。
_SLOT_PATTERNS = (
    ("residence", re.compile(r"我住(?:在)?([^，。！？、\s]+)")),
    ("residence", re.compile(r"我家在([^，。！？、\s]+)")),
    ("residence", re.compile(r"住在([^，。！？、\s]+)")),
    ("residence", re.compile(r"搬到([^，。！？、\s]+)")),
    ("residence", re.compile(r"搬去([^，。！？、\s]+)")),
    ("user_name", re.compile(r"我叫([^，。！？、\s]+)")),
    ("user_name", re.compile(r"我的名字是([^，。！？、\s]+)")),
    ("user_name", re.compile(r"我的名字叫([^，。！？、\s]+)")),
    ("agent_name", re.compile(r"你叫(?!我)([^，。！？、\s]+)")),
    ("agent_name", re.compile(r"助手叫([^，。！？、\s]+)")),
)
# 槽位值末尾的语气词/助词（“深圳了”→“深圳”）。
_SLOT_VALUE_TRAILING = "了呢啊吧哦嘛"
# 名字值最多 12 字（和身份陈述同一条规矩）；名字值里不能有的字：带了
# 这些就是一句动宾短语（“我叫他去买菜”），不是在起名。
_SLOT_NAME_MAX_LEN = 12
_SLOT_NAME_BANNED = set("去来买做吃喝看听说玩想要会能是在有和或但若如果因为所以")


# 纠正元话语碎片（2026-12-11 住所纠正问题）：只认“关于上一句说错了”
# 的光秃秃子句本身（刚说错了/口误了/打错字了/记岔了……），事实内容
# 里带宾语的（“他记错了时间”）不算。它永远不是新事实、也不是槽位值。
_CORRECTION_META_FRAGMENT_RE = re.compile(
    r"^(?:我|你)?(?:刚才|刚刚|刚|之前|前面|上一句|上句)?"
    r"(?:那句话|这句话|那句|这句|话)?"
    r"(?:手误|手滑|口误|嘴瓢)?"
    r"(?:说错|记错|写错|讲错|搞错|弄错|看错|听错|记岔|说岔|记混|搞混"
    r"|打错了字|打错字|打错|输错|口误|手滑|嘴瓢|手误|说反|写反|记反"
    r"|说串)(?:了|啦|啊|呀|哦|呢)?$"
)
_CORRECTION_SIGNAL_CLAUSES = frozenset({
    "不对", "错了", "不是", "没有", "算了", "哎", "哎呀",
    "更正", "更正一下", "纠正一下", "改一下",
})


def is_correction_meta_fragment(text):
    """一截文本是不是光秃秃的纠正元话语（不是事实、不是槽位值）。"""
    if not isinstance(text, str):
        return False
    s = text.strip().strip("，。！？；、,.:;!? \t\n")
    return bool(s) and _CORRECTION_META_FRAGMENT_RE.match(s) is not None


def _correction_clauses(text):
    return [c.strip() for c in re.split(r"[，。！？；、,;!?\n]+", text or "")
            if c.strip()]


def _is_negated_old_clause(clause):
    """否定旧值子句：「不是细尖」/「细尖不对」/「细尖是错的」——
    只否认旧说法、没给新事实。只在元话语上下文里用，不单独拦
    普通陈述（「我觉得他不对」不在这里裁决）。"""
    return bool(
        re.match(r"^(?:我)?不是.+", clause)
        or re.match(r".+(?:不对|是错的)$", clause)
    )


def is_correction_meta_only(text):
    """整句是不是只有元话语+纠正信号+否定旧值（如“不对，刚说错了，
    不是细尖”）——没有新事实，不许落行。"""
    clauses = _correction_clauses(text)
    if not clauses or not any(is_correction_meta_fragment(c) for c in clauses):
        return False
    return all(
        is_correction_meta_fragment(c)
        or c in _CORRECTION_SIGNAL_CLAUSES
        or _is_negated_old_clause(c)
        for c in clauses
    )


def has_correction_meta_slot_value(text):
    """槽位句式的值是不是元话语（“用户住在刚说错”）——程序拼壳
    就算漏到这里，也不许当事实。"""
    if not isinstance(text, str):
        return False
    for _slot, pattern in _SLOT_PATTERNS:
        match = pattern.search(text)
        if match and is_correction_meta_fragment(match.group(1)):
            return True
    return False


def _fact_after_correction_meta(text):
    """元话语子句之后的第一句真事实：跳过元话语/纠正信号/否定旧值
    子句；后面的句子也没有实质内容时返回 None。只看元话语之后的
    文本，元话语前被纠正的旧说法不许被当新事实捡回来。"""
    parts = re.split(r"([，。！？；、,;!?\n])", text or "")
    pos = 0
    rest = None
    for part in parts:
        pos += len(part)
        if is_correction_meta_fragment(part):
            rest = (text or "")[pos:]
            break
    if rest is None:
        return None
    for sentence in re.split(r"[。！？\n]+", rest):
        kept = [
            c for c in (x.strip() for x in re.split(r"[，,；;、]", sentence))
            if c and not is_correction_meta_fragment(c)
            and c not in _CORRECTION_SIGNAL_CLAUSES
            and not _is_negated_old_clause(c)
        ]
        if kept:
            return "，".join(kept).strip("，。！？；、,;!? \t")
    return None


def validate_slot_value(slot, value):
    """槽位值有所指三档：valid / invalid / bare_uncertain。

    不做行政区划死门：虚构小地名、老家、公司宿舍都合法；疑问、
    元话语、纯指代和状态补语硬拒，单字/泛指方位住所后台挂起。
    """
    v = (value or "").strip().rstrip(_SLOT_VALUE_TRAILING).strip()
    if not v or is_correction_meta_fragment(v):
        return "invalid", "空值或纠正元话语"
    if re.search(r"哪儿|哪里|哪边|哪块|何处|什么|啥|谁|多少|怎么|咋|哪个|几(?:个|点|号|岁|年|月|天|次|块|元)|^哪|哪$", v):
        return "invalid", "疑问或不定代词不是槽位值"
    if v in {"这儿", "这里", "那儿", "那里", "这边", "那边", "这个", "那个",
             "某地", "地方", "城市", "名字", "不知道", "忘了", "不记得"}:
        return "invalid", "纯指代或占位值"
    if slot in ("user_name", "agent_name"):
        if len(v) > _SLOT_NAME_MAX_LEN or any(ch in _SLOT_NAME_BANNED for ch in v):
            return "invalid", "名字过长或像动宾短语"
        return "valid", "具体名字"
    if slot == "residence":
        if len(v) > 20:
            return "invalid", "住所值过长"
        if v.startswith(("得", "很", "一起", "一个人", "习惯", "不下", "不惯")) \
                or v in {"舒服", "安静", "很久", "习惯了"}:
            return "invalid", "状态或动作补语不是地点"
        if len(v) == 1 or v in {"外面", "里面", "上面", "下面", "附近", "旁边",
                                 "老地方", "原来那儿", "远", "近"}:
            return "bare_uncertain", "裸值看不出具体地点"
    return "valid", "具体所指"


def validate_preference_object(obj):
    v = (obj or "").strip().strip("，。！？；、,;!? ").rstrip("了呢啊吧哦嘛")
    if not v or re.match(r"^(?:什么|啥|哪个|谁|哪儿|哪里|这个|那个|这|那|它)(?:$|来着|啊|呢|不)", v):
        return "invalid", "偏好宾语无具体所指"
    return "valid", "具体偏好宾语"


def _clean_slot_value(slot, raw):
    value = (raw or "").strip().rstrip(_SLOT_VALUE_TRAILING).strip()
    if not value or value[0] in "的这那很":
        # 「这边」一类纯指代仍由 validate 统一裁；具体值不以这些字开头。
        if validate_slot_value(slot, value)[0] != "valid":
            return None
        return None
    return value if validate_slot_value(slot, value)[0] == "valid" else None


def infer_slot_candidate(text):
    """返回 (slot, value, status, reason)，含 bare_uncertain；问句宿主不认槽。"""
    if not isinstance(text, str) or not text.strip():
        return None, None, None, None
    invalid = None
    for slot, pattern in _SLOT_PATTERNS:
        for match in pattern.finditer(text):
            left = max(text.rfind(c, 0, match.start()) for c in "。！？；，,、\n") + 1
            rights = [text.find(c, match.end()) for c in "。！？；，,、\n"]
            rights = [x for x in rights if x >= 0]
            clause = text[left:min(rights) if rights else len(text)]
            speech = analyze_speech_act(clause)
            if speech.has_question or speech.act == "ambiguous":
                continue
            value = (match.group(1) or "").strip().rstrip(_SLOT_VALUE_TRAILING).strip()
            if slot == "residence":
                # 「住在深圳几年了」时长尾巴不是地名；「住得挺舒服」
                # 是补语结构、压根不是住所壳，不能整句按非法槽值丢。
                value = re.sub(
                    r"(?:已经|都|一共|总共)?好?几(?:年|个月|月|星期|周|天)$",
                    "", value)
                if value.startswith("得"):
                    continue
            if not value or value[0] in "的很":
                continue
            status, reason = validate_slot_value(slot, value)
            if status != "invalid":
                return slot, value, status, reason
            if invalid is None:
                invalid = (slot, value, status, reason)
    return invalid or (None, None, None, None)


def _infer_fact_slot(text):
    """从一句话里认出已验有所指的单值属性槽；认不出返回 (None, None)。"""
    slot, value, status, _reason = infer_slot_candidate(text)
    return (slot, value) if status == "valid" else (None, None)


def extract_negated_old_values(text):
    """从整轮全部子句提取被否定旧值，不让初步 fact 截取把证据丢掉。"""
    out = []
    for clause in _correction_clauses(text):
        m = re.match(r"^(?:我)?(?:不是|不在|不住|没住)\s*(.+)$", clause)
        if not m:
            continue
        value = m.group(1).strip().rstrip("了啊呀哦呢吧").strip()
        if len(value) >= 2 and value not in {"很确定", "这样", "这个意思"} \
                and value not in out:
            out.append(value)
    return out


@dataclass
class CorrectionContext:
    raw_text: str
    signal_phrase: str | None = None
    signal_strength: str = "strong"
    negated_values: list = field(default_factory=list)
    all_clauses: list = field(default_factory=list)
    candidate_facts: list = field(default_factory=list)
    initial_fact: str | None = None
    initial_status: str | None = None
    initial_reason: str | None = None
    context_candidates: list = field(default_factory=list)
    reconciled_fact_norms: set = field(default_factory=set)
    pending_conflict_norms: set = field(default_factory=set)
    superseded_old_ids: set = field(default_factory=set)


def build_correction_context(text, detected=None):
    return CorrectionContext(
        raw_text=text or "",
        signal_phrase=(detected or {}).get("phrase"),
        negated_values=extract_negated_old_values(text),
        all_clauses=_correction_clauses(text),
        initial_fact=(detected or {}).get("fact"),
    )


# 纠正目标槽位（2026-11-23 model fix #2，A 组阈值）：带明确纠正词的
# 纠错不走相似度 0.70 阈值，直接按槽位找要改的那条。单值槽（住处/
# 名字）复用 _infer_fact_slot；偏好句按“喜欢/爱/讨厌 + 吃/喝/看/
# 听/玩/用”认话题槽——“我喜欢吃米饭”和“我喜欢吃面条”都是
# “喜欢吃”槽；“爱吃”归一成“喜欢吃”，“不爱”归一成“不喜欢”。
# 只认句式，不猜意思；认不出返回 None（调用方走老路，不硬编）。
_PREF_TOPIC_RE = re.compile(r"(喜欢|爱|讨厌|不喜欢|不爱)(吃|喝|看|听|玩|用)?")


def _correction_topic_slot(text):
    """给纠错按槽位找目标用的粗槽位键，如 "slot:residence" / "pref:喜欢吃"。

    返回 None 表示这句认不出槽位（调用方别按槽位找，走相似度/判官老路）。"""
    if not isinstance(text, str) or not text.strip():
        return None
    slot, _value = _infer_fact_slot(text)
    if slot is not None:
        return "slot:" + slot
    match = _PREF_TOPIC_RE.search(text)
    if match is None:
        return None
    verb, obj = match.group(1), match.group(2) or ""
    _object = re.split(r"[，。！？；、,;!?]", text[match.end():])[0]
    if validate_preference_object(_object)[0] != "valid":
        return None
    if verb == "爱":
        verb = "喜欢"
    elif verb == "不爱":
        verb = "不喜欢"
    return "pref:" + verb + obj


# _PLAN_CHANGE（计划斜改，2026-11-25 实测问题二）：「成都不去了，
# 改到重庆」这种说法没有任何经典纠正词（不对/记错了……），以前
# _detect_correction 认不出来，整句被当新事实存下、旧行留活，
# 成都重庆两行并存（用户 实测第 ① 组原案）。它的结构其实很明确：
# 先否定一个旧值（X 不去了 / 不去 X 了），紧接着用改到/改成/
# 改去/换成给出新值——缺一不认。认出后 old_value/new_value 都
# 带出来：调用方按旧值定位旧行、把新值换进旧行原文（同碎片补句
# 的换值法），不靠相似度猜。护栏：旧值不许是人称代词（“我不去
# 了，改到明天”里被否定的不是一个值，是说话人自己）；新旧同值
# 不认（没改）。
_PLAN_CHANGE_VERBS = ("改到", "改成", "改去", "换成")
_PLAN_CHANGE_BAD_OLD = {
    "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "这", "那", "这个", "那个",
}
_PLAN_CHANGE_RE = re.compile(
    r"(?P<old>[^，,。！？；;\s]{1,12}?)不去了?[，,]\s*"
    r"(?:改到|改成|改去|换成)\s*(?P<new>[^，,。！？；;\s]{1,20})"
    r"|不去(?P<old2>[^，,。！？；;\s]{1,12}?)了[，,]\s*"
    r"(?:改到|改成|改去|换成)\s*(?P<new2>[^，,。！？；;\s]{1,20})"
)


def _detect_plan_change(text):
    """认「X不去了，改到Y」式计划斜改（见上方 _PLAN_CHANGE 注释）。

    返回 {"phrase": 换值动词, "fact": 新值, "old_value": 旧值,
    "new_value": 新值, "plan_change": True, "span": (起, 止)}；
    不认返回 None。fact 先只给新值本身，整句由调用方按旧值换进
    旧行原文补全（sqlite_store._complete_plan_change）。"""
    if not isinstance(text, str) or not text.strip():
        return None
    for m in _PLAN_CHANGE_RE.finditer(text):
        old = (m.group("old") or m.group("old2") or "").strip()
        new = (m.group("new") or m.group("new2") or "").strip()
        new = new.rstrip("了呢啊吧哦嘛").strip()
        if not old or not new or old == new:
            continue
        if is_correction_meta_fragment(new):
            continue
        if len(old) < 2 or old in _PLAN_CHANGE_BAD_OLD:
            continue
        if old.startswith(("我", "你", "他", "她", "它")):
            continue
        verb = next(v for v in _PLAN_CHANGE_VERBS if v in m.group(0))
        return {
            "phrase": verb,
            "fact": new,
            "old_value": old,
            "new_value": new,
            "plan_change": True,
            "span": (m.start(), m.end()),
        }
    return None


def _detect_correction(text):
    """从一句话里认出“纠错意图 + 新说法”。

    返回 {"phrase": 触发的说法, "fact": 新说法}，不是纠错时返回 None。
    认法（2026-11-22 通用纠正：看意图，不只看“不对”两个字）：
    - 说法必须在句首，或在分隔符/人称代词之后——“我记错了，我住深圳”
      里“记错了”前面是“我”，以前的分隔符规则把它拦掉了；“我昨天
      记错了开会时间”里“记错了”前面是“天”，还是不认；
    - “不对”后面必须是个边界（标点/语气词/人称），排除“不对劲”这种词；
    - 多个说法同时出现时取最早的，同一位置取最长的（“更正一下”赢过
      “更正”，“其实是”赢过“其实”）；
    - 新说法 = 说法后面那一句的话（到第一个句号为止），同一轮里
      后面的句子是别的内容，不算进新说法里；句尾挂着的否定截掉
      （“我住深圳，不是北京”→“我住深圳”）；
    - “我不是 X，Y”/“不是 X，Y”这种否定句式：Y 才是新说法——先看
      “而是/其实是”，没有就取第一个逗号后面的；两个都没有（比如
      “我不是很确定”）就不是纠错，返回 None；
    - “我住深圳，不是北京”这种句中的“不是”：新说法在“不是”前面；
    - “我现在住深圳了”：后面是谓语，前面补“我”拼回整句；还要求
      新说法带单值槽位（住处/名字），不带槽位的“现在……”走正常保存；
    - “不对，应该是深圳”：新说法先剥掉“应该是”剩“深圳”，再由
      调用方按槽位补成整句（见 sqlite_store._complete_correction_fragment）；
    - 指令式说法（“改一下/更正/纠正一下”）后面必须跟一个像事实的新
      说法——够长，或带一个事实动词；光秃秃一个短名词（“改一下名字”）
      是指令，不是纠正；
    - 新说法太短（只剩一个字或空）不算纠错，走正常保存。
    例子：
    - “不对，我喜欢看纪录片。”→ fact “我喜欢看纪录片。”
    - “你记错了，我喜欢用 Go 写代码”→ fact “我喜欢用 Go 写代码”
    - “我不是喜欢科幻电影，我喜欢纪录片。”→ fact “我喜欢纪录片。”
    - “我不是很确定”→ None（只是犹豫，没有替换说法）
    - “我觉得不对劲”→ None（“不对”是词的一部分）
    - “我之前说错了，我住深圳”→ fact “我住深圳”
    - “其实我住深圳”→ fact “我住深圳”
    - “不对，应该是深圳”→ fact “深圳”
    - “我住深圳，不是北京”→ fact “我住深圳”
    - “我现在住深圳了”→ fact “我住深圳了”
    - “改一下名字”→ None（指令，没有替换事实）
    """
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None
    # 计划斜改（实测问题二）先认：结构明确（否定旧值+换值动词+
    # 新值），且要赶在“换成”弱信号之前——「成都不去了，换成重庆」
    # 走弱信号只会剩下碎片新说法，落不了账。
    plan = _detect_plan_change(text)
    if plan is not None:
        return plan
    best = None  # (出现位置, -说法长度, 说法, 新说法)
    for phrase in _CORRECTION_PHRASES:
        start = 0
        while True:
            idx = text.find(phrase, start)
            if idx < 0:
                break
            start = idx + 1
            if idx != 0 and text[idx - 1] not in _CORRECTION_ALLOWED_BEFORE:
                continue
            if phrase == "不对":
                after = text[idx + len(phrase):idx + len(phrase) + 1]
                if after and after not in _BUDUI_BOUNDARY:
                    continue
            fact = _correction_fact_after(text, idx, phrase)
            if fact is None:
                continue
            key = (idx, -len(phrase))
            if best is None or key < (best[0], best[1]):
                best = (idx, -len(phrase), phrase, fact)
            break  # 同一个说法只取第一次出现。
    if best is None:
        return None
    _idx, _neglen, phrase, fact = best
    if any(is_correction_meta_fragment(c) for c in _correction_clauses(fact)):
        # 住所纠正问题源头（2026-12-11）：最早纠正词后面截出的若是
        # “刚说错了”这类元话语（可带否定旧值），它不是新事实——
        # 跳过它和否定段，取后面的真事实；没有真事实就不认纠正，
        # 元句本身由 _looks_like_fact 拦下、不落行。
        after_meta = _fact_after_correction_meta(text)
        if after_meta:
            fact = after_meta
        elif phrase in ("不对", "错了", "纠正一下", "更正一下",
                        "更正", "改一下"):
            # 元话语拖句尾（“不对，我平时喜欢粗钢笔，刚才说错了”）：
            # 强纠正信号已在句首定性，元话语之前、信号之后的就是
            # 新事实。弱信号不走这条——“其实我喜欢细尖，刚说错了”
            # 分不清是纠正还是撤回刚说的，宁可不认纠正。
            kept = [
                c for c in _correction_clauses(fact)
                if not is_correction_meta_fragment(c)
                and c not in _CORRECTION_SIGNAL_CLAUSES
                and not _is_negated_old_clause(c)
            ]
            fact = "，".join(kept) if kept else None
            if not fact:
                return None
        else:
            return None
    return {"phrase": phrase, "fact": fact}


def _correction_fact_after(text, idx, phrase):
    """纠错说法后面（或前面，见句中的“不是”）的那句新说法。

    拿不准、没有替换说法时返回 None（调用方找下一个出现位置、或换
    下一个说法试）。"""
    after = text[idx + len(phrase):]
    if phrase in _CORRECTION_NEGATION:
        if idx == 0:
            # 否定句式：新说法在“而是/其实是”后面，或在第一个逗号后面。
            for marker in ("而是", "其实是"):
                pos = after.find(marker)
                if pos >= 0:
                    return _clean_correction_fact(after[pos + len(marker):])
            comma = after.find("，")
            if comma < 0:
                comma = after.find(",")
            if comma >= 0:
                return _clean_correction_fact(after[comma + 1:])
            return None
        # 句中（“我住深圳，不是北京”）：新说法在“不是”前面，取前面
        # 最后一小句（“不对，我住深圳，不是北京”里是“我住深圳”）；
        # 前面只是光秃秃的纠错信号（“不对，不是北京”）或又是否定时不认。
        before = text[:idx].rstrip("，,：:、；; \t")
        segment = re.split(r"[，,：:、；;]", before)[-1].strip()
        if not segment or segment in ("不对", "不是", "错了", "没有", "不", "算了"):
            return None
        if segment.startswith(_CORRECTION_NEGATION):
            return None
        return _clean_correction_fact(segment) if len(segment) >= 2 else None
    if phrase == "我现在":
        # “我现在住深圳了”：后面是谓语（“住深圳了”），前面补“我”拼回整句。
        # 只认“……了”（状态变了）：“我现在喜欢用 Go 写代码”只是现状陈述，
        # 不是在改旧说法，不触发；还要求新说法带单值槽位（住处/名字）——
        # “我现在把数据库改成 PostgreSQL 了”不是槽位事实，是模型推断的
        # 新说法，得走待确认守卫（旧的已确认记忆不能被推断直接覆盖），
        # 不能短路进纠正分支。
        fact = _clean_correction_fact("我" + after)
        if fact is None:
            return None
        if fact.rstrip("。！？；，、.!?;,").endswith("了"):
            if _infer_fact_slot(fact)[0] is None:
                return None
            return fact
        # 多子句（2026-11-24 隐患 1）：“我现在住深圳了，喜欢吃海鲜”
        # 整句结尾不是“了”，但第一小句就是状态变更——按逗号取第一
        # 小句做同样的校验（以“了”结尾 + 带单值槽位），认第一小句
        # 为新说法；第一小句也不合格时照旧不触发。
        first = re.split(r"[，,]", fact)[0].strip()
        if first and first != fact:
            if not first.rstrip("。！？；、.!?;").endswith("了"):
                return None
            if _infer_fact_slot(first)[0] is None:
                return None
            return first
        return None
    fact = _clean_correction_fact(after)
    if fact is None:
        return None
    if phrase in _CORRECTION_WEAK and fact[0] in "不没也还别":
        # 弱信号 + 否定/让步开头的新说法（“其实也不是很喜欢吃”）：
        # 只是在否定，不是在给替换说法，不触发。
        return None
    if phrase in _CORRECTION_INSTRUCTION:
        # 指令式说法：后面必须跟一个像事实的新说法——够长，或带事实动词。
        if len(fact) < 4 and not any(v in fact for v in _CORRECTION_FACT_VERBS):
            return None
    return fact


def _clean_correction_fact(raw):
    """把纠错说法后面那截收成一句新说法：剥引导词和句首的“是”，只取
    同一句，截掉句尾挂着的否定（“我住深圳，不是北京”→“我住深圳”）。
    太短（只剩一个字或空）时返回 None。"""
    fact = (raw or "").lstrip("，,：:、；; \t")
    for prefix in _CORRECTION_FACT_PREFIXES:
        if fact.startswith(prefix):
            fact = fact[len(prefix):].lstrip("，,：:、；; \t")
            break
    if fact.startswith(("不是", "不", "没")) and "，" in fact:
        # “不是北京，我住深圳”：否定只是陪衬，真正的新说法在逗号后面。
        fact = fact.split("，", 1)[1].lstrip("，,：:、；; \t")
    if fact.startswith("是") and len(fact) > 1 and fact[1] not in "的吗吧呢啊？?":
        fact = fact[1:]
    fact = fact.strip()
    term = re.search(r"[。！？\n]", fact)
    if term:
        fact = fact[:term.end()].strip()
    for tail in ("，不是", "，不对"):
        if tail in fact:
            fact = fact.split(tail)[0].strip()
    if any(w in fact for w in ("不算", "不作数", "当我没说", "撤回", "取消",
                               "别记", "不要记", "删掉", "忘掉", "收回")):
        # 新说法本身是撤回指令（“说错了，前面那句不算”）：那是撤回，
        # 不是纠正，不触发（调用方走撤回那条路）。
        return None
    if fact.startswith("不是"):
        # 光秃秃的“不是北京”（没给替换）只是否认，不是在纠正。
        return None
    if len(fact.rstrip("。！？；，、.!?;,")) < 2:
        return None
    return fact


def _latest_user_content(messages):
    """取消息列表里最后一条 user 消息的内容（本轮用户刚说的那句）。

    add_turn 收到的可能是最近几轮的消息（CLI/网页都只带最近 6 条），
    纠错只看最新那句——以前轮次的纠错在它那轮已经处理过了。
    没有 user 消息时返回 ""。
    """
    for message in reversed(messages or []):
        if (message or {}).get("role") == "user":
            return (message or {}).get("content") or ""
    return ""

def _strip_correction_sentences(latest_user):
    """去掉纠错句，留非纠正部分（Plan C 2 号）。

    一句一句看：含纠错说法的那句，只留说法前面的部分（有实质内容
    才留，比如“我喜欢喝示例物品5，你记错了，我叫小宋”里留“我喜欢喝示例物品5”），
    说法后面的新说法已由 correct_memory 处理，不再重复存；
    没有纠错说法的句子原样留。
    返回剩下的句子列表，没有剩下时返回 []。
    """
    kept = []
    for sentence in re.split(r"[。！？\n]+", latest_user or ""):
        sentence = sentence.strip()
        if not sentence:
            continue
        detected = _detect_correction(sentence)
        if detected is None:
            kept.append(sentence)
            continue
        if detected.get("plan_change") and detected.get("span"):
            # 斜改句：纠正段从旧值处起，前半截是引子（“刚定的
            # 事情，”）不是独立事实——只有像句独立陈述（带事实
            # 动词）才留，免得把引子当事实存下。
            before = sentence[:detected["span"][0]].strip()
            before = before.strip("，,：:、；; \t")
            if len(before) >= 2 and any(
                ch in before for ch in "喜欢爱吃喝住叫去在是有"
            ):
                kept.append(before)
            continue
        before = sentence[:sentence.find(detected["phrase"])].strip()
        before = before.strip("，,：:、；; \t")
        if len(before) >= 2:
            kept.append(before)
    return kept

# 碎片纠正：纠正新说法是个碎片（不完整的一句）时，先补成整句再改。
_FRAGMENT_MAX_LEN = 12  # 碎片一般很短，超过这个长度就当完整的一句处理

# 含糊指代：值本身没有内容（“那个”“这个”“它”），补不出来，直接走老路。
_VAGUE_FRAGMENT_VALUES = (
    "那个", "这个", "它", "他", "她", "那", "这",
    "那个东西", "这个东西", "那东西", "这东西",
)

def _detect_correction_fragment(text):
    """认出纠错新说法是不是个“碎片”（不完整的一句）。

    碎片 = “是 + 值”（“是绿色”）或光秃秃一个短语（“绿色”“喜欢绿色”）。
    返回碎片里的“值”（“绿色”），不是碎片时返回 None。
    完整的一句（“我喜欢绿色。”）有主语，不算碎片。
    """
    if not isinstance(text, str):
        return None
    s = text.strip().rstrip("。！？；，、.!?;,").strip()
    if not s or len(s) > _FRAGMENT_MAX_LEN:
        return None
    if s.startswith("是"):
        value = s[1:].strip("，,：:、；; \t")
        return value or None
    # 光秃秃一个短语：不以主语开头——“绿色”“喜欢绿色”。
    if s[0] in ("我", "你", "他", "她", "它", "这", "那"):
        return None
    return s

# _RETRACTION_SIGNALS（撤回信号）：整句只有这些词（加句末标点）时，
# 意思是“刚说的那句撤回、不记了”——直接丢掉待定区里的上一轮，
# 不存、不问。只认“整句只有信号”：“不对，我喜欢看纪录片。”这种
# 带替换内容的不是撤回，走纠错。没有“没有”——光秃秃的“没有”常常
# 是在回答助手刚问的问题（“你喜欢喝示例物品9吗？”“没有。”），不是撤回
# 上一句，误杀会丢掉刚说的重要事实。
_RETRACTION_SIGNALS = frozenset(
    [
        "不不不",
        "不对不对",
        "不不",
        "不对",
        "不是",
        "算了",
        "别记",
        "别记了",
        "不要记",
        "不要记了",
        "不记了",
        "别存",
        "不要存",
        "错了",
        "说错了",
        "收回",
        "撤回",
    ]
)

_RETRACTION_TRAILING_PUNCT = "。！？.!?~～ \t\n"

# 条件句开头：不是既定事实，提取时整句去掉（和 FakeMemory 认同一套）。
_CONDITIONAL_LEADS = ("如果", "假设", "假如", "要是", "万一")

# 玩笑标记：句里出现这些词，这句就是在开玩笑/说着玩，不是既定事实
# （Plan C 闸门 1 的代码兜底；提示词第 13 条仍在，模型判断是第一道，
# 这里是第二道——模型哪天没拦住，代码拦）。
# 写法收紧：只认带明确标记的说法——“我喜欢开玩笑”这种真偏好不带
# 这些标记，不会被误拦。
_JOKE_MARKERS = (
    "开玩笑的", "开玩笑呢", "开玩笑了", "我开玩笑", "只是开玩笑",
    "开个玩笑", "逗你玩", "闹着玩", "说着玩", "别当真",
    "瞎说的", "胡说的",
)

# 明显不可能的数字（只认这两类最稳的，其余交给模型判断）：
# - 年龄超过 120 岁（人类最长寿 122 岁，留一点余量）；
# - 身高超过 3 米（人类最高 2.72 米）。
_JOKE_AGE_LIMIT = 120

_JOKE_HEIGHT_LIMIT_M = 3.0

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "两": 2}

_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

_AGE_RE = re.compile(r"([一二三四五六七八九十百千两\d]+)\s*岁")

# 身高只认两种写法：“身高 3.5 米”“我 3.5 米高”——“我 100 米跑”
# 这种跑步距离不认（“米”后面没有“高”，也不是“身高”开头）。
_HEIGHT_RE = re.compile(
    r"(?:身高\s*([一二三四五六七八九十百千两\d]+(?:\.\d+)?)\s*米"
    r"|我\s*([一二三四五六七八九十百千两\d]+(?:\.\d+)?)\s*米高)"
)

# 身份陈述的触发词：按“先 user、后 agent”试——“你叫我小宋”里的
# “你叫”是叫“我”，不是在给 Agent 起名；每组内按触发词从长到短试。
_IDENTITY_USER_TRIGGERS = ("我的名字是", "我的名字叫", "你叫我", "叫我", "我叫")

_IDENTITY_AGENT_TRIGGERS = ("以后你叫", "现在你叫", "你的名字是", "你的名字叫", "你叫", "助手叫", "助手的名字是", "助手的名字叫")

_IDENTITY_VALUE_MAX_LEN = 12  # 名字值最多 12 字

_IDENTITY_TRAILING_PARTICLES = "了啊呀呢吧哦嘛呗啦喽哈"  # 名字末尾的语气词，去掉

# 问句尾巴：值以这些结尾时整句是问句（“你叫十三好不好”是在问，
# 不是在起名），不当身份陈述认。
_IDENTITY_QUESTION_SUFFIXES = ("好不好", "行不行", "可以吗", "好吗")

def _is_bare_retraction(text):
    """整句只有撤回信号时返回 True（Plan C 待定区撤回）。

    “不不不。”“不对。”“算了。”这种——只有信号加句末标点。
    “不对，我喜欢看纪录片。”带替换内容，不是撤回，返回 False。
    """
    if not isinstance(text, str):
        return False
    stripped = text.strip().strip(_RETRACTION_TRAILING_PUNCT).strip()
    return stripped in _RETRACTION_SIGNALS

def _detect_identity_statement(sentence):
    """从一句话里认出“身份/称呼陈述句”（Plan C 闸门 2，代码定、不是模型定）。

    只认陈述句：带“什么/吗/?”的一律不认（“你叫什么？”是提问，
    不是在告诉名字）。认到返回 {"slot", "value", "text"}：
    - agent_name（十二的名字）：“你叫十二”“以后你叫十二了”
      → text "Agent 的名字是十二，你叫十二"（带“你叫”二字，
      离线关键词召回问“你叫什么”时也能找着）；
    - user_name（用户 的称呼）：“我叫小宋”→ 原句存（去句末标点）；
      “叫我小宋”/“你叫我小宋”→ "我叫小宋，请称呼我小宋"。
    名字值最多 12 字，末尾的语气词（了/啊/呀/呢/吧/哦/嘛/呗/啦/喽/哈）去掉；
    值以“好不好/行不行/可以吗/好吗”结尾时整句是问句，返回 None。
    认不到返回 None。
    """
    if not isinstance(sentence, str):
        return None
    text = sentence.strip().strip("。！？；，、.!?;,")
    if not text:
        return None
    if any(q in text for q in ("什么", "吗", "？", "?")):
        return None
    if any(marker in text for marker in _JOKE_MARKERS):
        # 玩笑里的起名不当真（“开玩笑的，你叫十三”不是在改名）。
        return None
    for triggers, slot in (
        (_IDENTITY_USER_TRIGGERS, SLOT_USER_NAME),
        (_IDENTITY_AGENT_TRIGGERS, SLOT_AGENT_NAME),
    ):
        for trigger in triggers:
            idx = text.find(trigger)
            if idx < 0:
                continue
            rest = text[idx + len(trigger):]
            # 值到第一个标点为止。
            value = re.split(r"[，。！？、；;,\s]", rest, maxsplit=1)[0].strip()
            value = value.rstrip(_IDENTITY_TRAILING_PARTICLES)
            # 问句尾巴：整句是在问“这样叫好不好”，不是在起名。
            if any(value.endswith(suffix) for suffix in _IDENTITY_QUESTION_SUFFIXES):
                return None
            if not value or len(value) > _IDENTITY_VALUE_MAX_LEN:
                continue
            if slot == SLOT_USER_NAME:
                if trigger in ("叫我", "你叫我"):
                    canonical = f"我叫{value}，请称呼我{value}"
                else:
                    canonical = text  # “我叫小宋”这类原句直接存
            else:
                canonical = f"Agent 的名字是{value}，你叫{value}"
            return {"slot": slot, "value": value, "text": canonical}
    return None

def _parse_chinese_number(text):
    """把“十/百/千”组合的中文数字转成整数（只做年龄、身高这点小事）。

    一百五十 → 150，二十 → 20，一千二百三十四 → 1234。
    认不出来（混了阿拉伯数字、带“点”这种）返回 None，不猜。
    """
    if not text or not all(ch in _CN_DIGITS or ch in _CN_UNITS for ch in text):
        return None
    total = 0
    current = 0
    seen_unit = False
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        else:
            unit = _CN_UNITS[ch]
            if current == 0:
                current = 1  # “十”就是 10，“百”就是 100
            total += current * unit
            current = 0
            seen_unit = True
    total += current
    if not seen_unit and total == 0:
        return None
    return total

def _is_joke_or_exaggeration(sentence):
    """Plan C 闸门 1 的代码兜底：明显是玩笑/夸张的句子返回 True。

    只认最稳的三类，其余交给提示词第 13 条（模型判断）：
    - 句里带明确玩笑标记（开玩笑的/逗你玩/闹着玩/说着玩/别当真/
      瞎说的/胡说的）——整句当玩笑处理，连着的真话也一起去掉，
      宁可漏记一句（用户会再说），不把玩笑存成事实；
    - 年龄超过 120 岁（阿拉伯数字或中文数字，如 150 岁/一百五十岁）；
    - 身高超过 3 米（身高 3.5 米/我 3.5 米高）。
    “我一百岁了”（100 岁）、“姚明 2.26 米”这种没超线的正常话不拦。
    """
    if not isinstance(sentence, str) or not sentence:
        return False
    if any(marker in sentence for marker in _JOKE_MARKERS):
        return True
    age_match = _AGE_RE.search(sentence)
    if age_match:
        raw = age_match.group(1)
        age = int(raw) if raw.isdigit() else _parse_chinese_number(raw)
        if age is not None and age > _JOKE_AGE_LIMIT:
            return True
    height_match = _HEIGHT_RE.search(sentence)
    if height_match:
        raw = height_match.group(1) or height_match.group(2)
        if raw is None:
            return False
        if "." in raw:
            try:
                height = float(raw)
            except ValueError:
                height = None
        elif raw.isdigit():
            height = float(raw)
        else:
            parsed = _parse_chinese_number(raw)
            height = float(parsed) if parsed is not None else None
        if height is not None and height > _JOKE_HEIGHT_LIMIT_M:
            return True
    return False

def _filter_extraction_messages(messages):
    """Plan C 闸门 1：从待提交的对话里去掉不该进提取的东西，
    返回过滤后的消息列表（assistant 的话原样透传，只当提取上下文）。

    去掉三类 user 句子：
    - 条件/假设句开头的（如果/假设/假如/要是/万一）——不是既定事实；
    - 身份/称呼陈述句——身份事实只走确定性的槽位路径
      （_upsert_slot_memory），不经过模型提取，避免同一事实存两份；
    - 玩笑/夸张句（_is_joke_or_exaggeration）——明确玩笑标记、
      年龄超 120 岁、身高超 3 米；其余玩笑仍靠提示词第 13 条拦。
    一条 user 消息里句子全被去掉时，整条消息不要了。
    """
    kept = []
    for message in messages or []:
        role = (message or {}).get("role")
        content = (message or {}).get("content") or ""
        if role != "user":
            if role == "assistant":
                kept.append({"role": "assistant", "content": content})
            continue
        sentences = re.split(r"[。！？\n]+", content)
        kept_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if sentence.startswith(_CONDITIONAL_LEADS):
                continue
            if _detect_identity_statement(sentence) is not None:
                continue
            if _is_joke_or_exaggeration(sentence):
                continue
            kept_sentences.append(sentence)
        if kept_sentences:
            kept.append(
                {"role": "user", "content": "。".join(kept_sentences) + "。"}
            )
    return kept

def _correction_result(outcome):
    """把 correct_memory 的返回收成调用方好用的样子（只留必要字段）。

    {"status", "memory_id", "old_text", "new_text",
     "candidates": [{"id", "text"}]（ambiguous 时给调用方展示用）,
     "reason": 没改成的原因（给人看的）,
     "layer": 哪一层定的（exact/single/judge/judge_blocked/ask/none，
     见 correct_memory）,
     "resolution": 这次纠正的结果（updated/judge_blocked/ask/
     not_found/unchanged/failed，见 correct_memory）,
     "audit": 审计信息（picked_id/judge_reason/old_new_similarity/
     candidate_scores/context_ids，见 correct_memory）}。
    """
    outcome = outcome or {}
    return {
        "status": outcome.get("status"),
        "memory_id": outcome.get("memory_id"),
        "old_text": outcome.get("old_text"),
        "new_text": outcome.get("new_text"),
        "candidates": [
            {"id": (c or {}).get("id"), "text": (c or {}).get("text")}
            for c in (outcome.get("candidates") or [])
        ],
        "reason": outcome.get("reason") or "",
        "layer": outcome.get("layer") or "none",
        "resolution": outcome.get("resolution") or "failed",
        "audit": outcome.get("audit") or {},
    }

def _parse_pending_selection(text, candidates):
    """用户回“第 1 条/第一个/1”或直接引用某条候选原文时，认出他指的是哪条。

    返回挑中的候选（{"id", "text"}），认不出时返回 None——认不出
    就当放弃这次纠错（add_turn 会清掉待确认、不再问），绝不猜一条。
    认法（按明确程度从高到低）：
    - “第 1 条 / 第1条 / 第一个 / 1”：数字指明第几条；
    - 直接引用候选原文：某条候选里连续 4 个字出现在用户的话里，
      且只有这一条对得上（两条都对得上时不猜，返回 None）。
      比如候选是“我喜欢看科幻电影”，用户说“科幻电影那条”——
      “科幻电影”这 4 个字只在这一条里，就认它。
    """
    if not isinstance(text, str) or not candidates:
        return None
    stripped = text.strip()
    match = re.search(r"第\s*(\d+)\s*条", stripped)
    if match:
        n = int(match.group(1))
        return candidates[n - 1] if 1 <= n <= len(candidates) else None
    match = re.search(r"第\s*([一二三四五六七八九十])\s*个", stripped)
    if match:
        n = _CHINESE_NUMERALS[match.group(1)]
        return candidates[n - 1] if 1 <= n <= len(candidates) else None
    if re.fullmatch(r"\d+", stripped):
        n = int(stripped)
        return candidates[n - 1] if 1 <= n <= len(candidates) else None
    # 直接引用原文：候选里连续 4 个字出现在用户的话里，且只有一条对得上。
    norm_text = _normalize_memory_text(stripped)
    matched = []
    for cand in candidates:
        norm_cand = _normalize_memory_text((cand or {}).get("text") or "")
        if len(norm_cand) < 4:
            continue
        windows = {norm_cand[i:i + 4] for i in range(len(norm_cand) - 3)}
        if any(window in norm_text for window in windows):
            matched.append(cand)
    if len(matched) == 1:
        return matched[0]
    return None

def _parse_judge_choice(content, candidates):
    """从 DeepSeek 纠错判断的返回里抠出它选的候选 id（供 _judge_correction 用）。

    认三种写法：{"choice": "<候选 id>"}（标准）、{"choice": "none"}
    （分不清/没有冲突的）、直接写 id 本身（或第几条的数字序号）。
    返回 (id 或 None, reason)：
    - 选中的 id 时 reason 是 None；
    - choice 是 none 时 reason 是 "similar"（两条都像、分不开）或
      "unrelated"（哪个都不像、没关系），取自返回里的 "reason" 字段；
      reason 缺失或认不出时默认 "similar"——重试一次是安全的，
      最坏也只是多调一次然后问 用户。
    分不清、格式不对、选的 id 不在候选里时 id 都是 None，调用方
    走问 用户 的流程，绝不猜。模型有时会在 JSON 外面包一层
    ```json 围栏，先剥掉再解析。
    """
    if not isinstance(content, str) or not content.strip():
        return None, "similar"
    text = content.strip()
    # 去掉 ```json ... ``` 这种围栏（模型有时会包一层）。
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    ids = {(c or {}).get("id") for c in candidates or []}
    choice = None
    reason = None
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            choice = data.get("choice")
            reason = data.get("reason")
        elif isinstance(data, (str, int)) and not isinstance(data, bool):
            # 整段就是答案本身（比如直接写了个 id，或写了个数字序号）。
            choice = data
    except ValueError:
        # 不是 JSON：整段就是它写的答案（比如直接写了个 id）。
        choice = text
    if isinstance(reason, str):
        reason = reason.strip().lower()
        if reason not in ("similar", "unrelated"):
            reason = None
    else:
        reason = None
    if isinstance(choice, int) and not isinstance(choice, bool):
        # 数字序号也认（1 → 第 1 条）。
        if 1 <= choice <= len(candidates or []):
            return (candidates[choice - 1] or {}).get("id"), None
        return None, "similar"
    if not isinstance(choice, str):
        return None, "similar"
    choice = choice.strip().strip("\"'")
    if choice.lower() in ("none", "unclear", "不知道", "分不清", ""):
        return None, reason or "similar"
    if choice in ids:
        return choice, None
    if choice.isdigit():
        n = int(choice)
        if 1 <= n <= len(candidates or []):
            return (candidates[n - 1] or {}).get("id"), None
    return None, "similar"



# ---------- 纠正原话提炼（2026-11-24 webfix 一） ----------
# 实测毛病：用户纠正的原话/元句（“刚才那句说错了，我只吃示例物品7”）
# 被整句当成新事实存成现行记忆——账本里躺着一句“刚才那句说错了”
# 当事实，既难看又污染检索。规矩：supersede 的新文本必须是提炼后
# 的事实；原话可以作为 verbatim 记录存在，但不许成为现行事实。
# 提炼只认句首的元话语（说错了/记错了这类“关于上一句的话”），
# 不是元句开头的文本原样返回，不猜、不改写事实内容本身。

_META_LEAD_RE = re.compile(
    r"^(?:我)?(?:刚才|刚刚|刚|之前)?(?:那句|这句|那句话|这句话)?(?:话)?"
    r"(?:说错了|写错了|讲错了|记错了|搞错了|记岔了|口误了|打错字了"
    r"|打错了字|嘴瓢了|手误了|说反了|写反了|记反了|说串了)[，,：:\s]*"
)
# 与 _META_LEAD_RE 的元话语词表保持同步：剥完两层还剩元标记就
# 提炼不出（“口误了，口误了，口误了”不许剩一句“口误了”当事实）。
_META_MARKERS = (
    "说错了", "写错了", "讲错了", "记错了", "搞错了", "记岔了",
    "口误了", "打错字了", "打错了字", "嘴瓢了", "手误了", "说反了",
    "写反了", "记反了", "说串了",
)


def is_correction_meta_sentence(text):
    """一句话是不是纠正的元句（句首在说“上一句说错了”这类话）。
    只认句首元话语开头；事实内容里提到“记错了”（“他记错了时间”）
    不算。"""
    if not isinstance(text, str):
        return False
    return _META_LEAD_RE.match(text.strip()) is not None


def distill_correction_fact(text):
    """把纠正原话提炼成事实本身；不是元句时原样返回（去首尾空白）。

    提炼动作只有三样，都是确定性剥离，不改写内容：
    1. 剥句首元话语前缀（“刚才那句说错了，”→ 空），可叠两层；
    2. 剩下的还带纠正信号（“不对，……”）时走 _detect_correction
       取它的新说法；
    3. _clean_correction_fact 收尾（剥“其实是/是”等引导词、截句尾
       挂着的否定）。
    剥完为空/太短/前几个字里还留着元标记 → 返回 None（提炼不出，
    调用方别拿原话顶替现行事实）。
    """
    if not isinstance(text, str):
        return None
    t = text.strip()
    if not t:
        return None
    changed = False
    for _ in range(2):
        match = _META_LEAD_RE.match(t)
        if match is None or match.end() == 0:
            break
        t = t[match.end():].lstrip("，,：: \t")
        changed = True
    if not changed:
        return t
    detected = _detect_correction(t)
    if detected is not None and (detected.get("fact") or "").strip():
        t = detected["fact"].strip()
    cleaned = _clean_correction_fact(t)
    if cleaned:
        t = cleaned
    t = t.strip().rstrip("。").strip()
    if len(t) < 2:
        return None
    if any(marker in t[:8] for marker in _META_MARKERS):
        return None
    return t


# ---- 2026-12-13 独立验收返修：判官 normalized 程序校验 / 他人行标记 ----

_OTHER_PERSON_RE = re.compile(
    r"(联系人3|哥哥|弟弟|妹妹|联系人1|爸爸|联系人2|爷爷|外婆|外公|老婆|老公"
    r"|妻子|丈夫|儿子|女儿|孩子|朋友|同事|老板|邻居|室友|他们|她们)"
    r"|^(?:对了)?(他|她)"
)


def other_person_marker(text):
    """旧行是不是在说别人：返回亲属/关系名词或句首他/她，否则 None。

    故意收在封闭关系名词上，不猜人名；误认的代价只是无锚定时
    后台挂起，不会顶错行。
    """
    m = _OTHER_PERSON_RE.search(text or "")
    return (m.group(1) or m.group(2)) if m else None


_TOPIC_STOPWORDS = (
    "对了", "其实", "平时", "平常", "一般", "一直", "总是", "经常",
    "喜欢", "讨厌", "不喜欢", "记住", "现在", "以后", "觉得", "比较",
    "我们", "咱们", "我", "你", "他", "她", "都", "也", "就", "还",
    "很", "挺", "爱", "用", "是", "的", "了", "式", "在", "有",
    "不", "没", "个", "这", "那", "更", "时", "候",
)


def _topic_anchors(text, remove=()):
    s = text or ""
    for r in remove:
        if r:
            s = s.replace(r, " ")
    for w in sorted(_TOPIC_STOPWORDS, key=len, reverse=True):
        s = s.replace(w, " ")
    anchors = set()
    for chunk in re.split(r"[^\u4e00-\u9fffA-Za-z0-9]+", s):
        if len(chunk) >= 2:
            anchors.update(chunk[i:i + 2] for i in range(len(chunk) - 1))
        elif chunk and chunk in "吃喝看听玩住叫":
            anchors.add(chunk)
    return anchors


def validate_normalized_new_fact(normalized, selected, target_text,
                                 negated_values=()):
    """裸值判官补句的程序校验：必须含新值、话题与旧行一致、
    不得凭空拼出单值槽。返回 (ok, reason)；不过的调用方挂起不顶，
    不许退回裸值硬顶（判官已幻觉，整单不可信）。
    """
    n = (normalized or "").strip().strip("，。！？；、,;!? ")
    core = re.sub(r"^是", "", (selected or "").strip()
                  .strip("，。！？；、,;!? ")).rstrip("的了啊呀哦呢吧")
    if not n or not core or core not in n:
        return False, "判官补句未含新值"
    new_slot, new_value = _infer_fact_slot(n)
    target_slot, _tv = _infer_fact_slot(target_text or "")
    if new_slot is not None and new_slot != target_slot:
        return False, "判官补句凭空拼出单值槽"
    if new_slot is not None:
        if new_value and core not in new_value and new_value not in core:
            return False, "判官补句槽值与新值不一致"
        return True, "同槽且槽值就是新值"
    neg_cores = [(v or "").rstrip("的") for v in negated_values or ()]
    anchors = _topic_anchors(target_text, remove=neg_cores + [core])
    if not anchors:
        return False, "旧行无可核话题锚"
    if not any(a in n for a in anchors):
        return False, "判官补句话题与旧行无关"
    return True, "含新值且话题一致"


def shares_topic_anchor(new_text, old_text):
    """新旧是否共享内容话题锚（去功能词后的二字锚）：向量不可用时
    的确定性锚定之一，「钥匙挂窗边→钥匙挂门口」算，无关行不算。"""
    anchors = _topic_anchors(old_text)
    return bool(anchors) and any(a in (new_text or "") for a in anchors)
