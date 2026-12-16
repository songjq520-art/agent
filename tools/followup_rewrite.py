# tools/followup_rewrite.py（短句接上文：分类 + Standalone 改写，A4，2026-12-06）
#
# 背景（事故）：用户 在 QQ 里接着上文说“帮我扩大范围”，十二当时接不住
# 上文、答非所问。根因不在模型，在机制：短句本身不自包含（“范围”指什么
# 全在上文里），检索拿短句去搜只会捞回半句话碎片、把模型带得更偏。
# 这里补两个环节，都在主模型回答之前跑：
#   1. 分类（classify_turn）：每轮先判这句是新任务（new_task）、对上一
#      任务的增量调整（followup_delta）、接着上文的追问
#      （followup_question）还是闲聊（chitchat）。规则优先（信号词 +
#      长度 + 有没有上文/在办的任务），拿不准才问小模型兜底；小模型
#      不可用就按规则的保守默认走，绝不因为分类把聊天搞挂。
#   2. 改写（rewrite_followup）：followup 的句子用小模型（flash，
#      temperature=0）改写成自包含句——检索和路由用改写句，历史里
#      仍存原句。改写结果要过健全性检查（过长/过短/和原句及上文
#      完全无关就弃用），模型不可用同样静默降级用原句。
#
# 小模型调用走 model_caller 注入点：默认实现用 DeepSeekProvider 的
# flash 档（和判官 semantic_judge 同款接法）；测试传假 caller。
# 注意成本：分类规则能定的不调模型；改写只对 followup 短句调，
# 一轮最多两次小调用（分类兜底 + 改写），都是 flash 小输出。

import logging
import re

from memory.speech_act import analyze_speech_act

logger = logging.getLogger(__name__)

# 分类结果（四个常量，日志和任务状态里都用这几个字符串）。
NEW_TASK = "new_task"
FOLLOWUP_DELTA = "followup_delta"
FOLLOWUP_QUESTION = "followup_question"
CHITCHAT = "chitchat"
ALL_KINDS = (NEW_TASK, FOLLOWUP_DELTA, FOLLOWUP_QUESTION, CHITCHAT)

# 改写时带最近几轮历史（一轮 = user+assistant 两条，约 4 轮 = 8 条）。
REWRITE_HISTORY_MESSAGES = 8
# 改写结果的健全性边界：短句改写后一般几十个字；超过这个长度基本
# 是模型在解释/发挥，弃用。相对原句放得太长也不行（见函数内检查）。
REWRITE_MAX_CHARS = 120

# --- 分类信号词（规则层） ---
# 增量调整：对上一件事“接着做 / 改参数”的词。
_DELTA_WORDS = (
    "继续", "扩大", "缩小", "换成", "改成", "换个", "换一个",
    "再来", "接着做", "按这个", "照这个", "就这个", "就它",
    "试试", "试一下", "试第二", "第二条", "第一条",
)
# 指代词：句子靠上文才能懂的词。
_REFER_WORDS = (
    "那个", "这个", "上面", "刚才", "上一个", "上一条", "这条",
    "这件事", "那件事", "它", "他", "她", "呢",
)
# 问法标记：很短的句子里有这些，多半是光秃秃的追问。
_QUESTION_MARKERS = ("？", "?", "吗", "为什么", "怎么", "多少", "是不是", "能不能", "可不可以", "什么")
# 确认/应答短句：有在办的任务时，视为对上一任务的确认（增量推进）。
_ACK_WORDS = ("好", "好的", "可以", "行", "嗯", "对", "就这样", "确认", "开始吧", "做吧")
# 新任务的祈使开头：带这些开头、又没有指代/增量信号的，多半是新吩咐
# （增量信号在分类里先判，所以“帮我扩大范围”不会被这条抢走）。
_NEW_TASK_STARTERS = ("帮我", "请", "给我", "我想", "我要", "查一下", "看一下", "算一下", "找一下")
# 闲聊：打招呼/道谢/告别类，短句整句命中才算（避免误伤正事）。
_CHITCHAT_EXACT = (
    "你好", "您好", "hi", "hello", "嗨", "谢谢", "谢谢你", "多谢",
    "再见", "拜拜", "晚安", "早安", "早上好", "下午好", "晚上好",
    "哈哈", "哈哈哈", "嗯嗯", "哦哦", "在吗", "在不在",
)


class FollowupModelUnavailable(Exception):
    """小模型没接好/不可用：调用方降级走规则/原句，不许崩。"""


def default_model_caller(prompt):
    """默认小模型调用：DeepSeek flash、temperature=0、思考关、输出上限 200。

    没 Key / 模型没接好时抛 FollowupModelUnavailable；调用失败抛
    RuntimeError——rewrite_followup / classify_turn 都会吞掉降级。
    """
    from config import get_api_key as _fetch_key

    key_value = _fetch_key("deepseek")
    if not key_value:
        raise FollowupModelUnavailable(
            "改写小模型没接好：没找到 DEEPSEEK_API_KEY。"
        )
    from providers.deepseek import DeepSeekProvider

    provider = DeepSeekProvider(key_value)
    result = provider.chat_messages(
        [{"role": "user", "content": prompt}],
        thinking="disabled",
        temperature=0,
        max_tokens=200,
        caller="followup_rewrite",
    )
    return (result or {}).get("text") or ""


def _recent_history(history, limit=REWRITE_HISTORY_MESSAGES):
    """取最近 limit 条格式合法的历史消息（老的在前）。"""
    msgs = [
        m for m in (history or [])
        if isinstance(m, dict) and isinstance(m.get("content"), str)
    ]
    return msgs[-limit:]


def _has_context(history, task_state):
    """有没有可接的上文：有历史消息，或有在办的任务状态。"""
    if _recent_history(history, limit=1):
        return True
    return bool(task_state and (task_state.get("last_task") or "").strip())


def _history_text(history):
    """把最近历史拼成给小模型看的文本（role: content 逐行）。"""
    lines = []
    for m in _recent_history(history):
        role = "用户" if m.get("role") == "user" else "助手"
        lines.append(f"{role}：{m['content']}")
    return "\n".join(lines)


def classify_turn(text, history=None, task_state=None, model_caller=None):
    """给本轮用户话分类：new_task / followup_delta / followup_question / chitchat。

    规则优先，顺序：
      1. 整句是打招呼/道谢类短句 → chitchat；
      2. 没有上文（无历史、无在办任务）→ new_task（没上文可接）；
      3. 含增量信号词（继续/扩大/缩小/换成…）且不长 → followup_delta；
      4. 是确认应答短句且有在办任务 → followup_delta（确认推进）；
      5. 含指代词（那个/上面/刚才/呢…）且不长 → followup_question
         （追问靠指代词认；只有问法标记的完整问句——“示例城市明天天气
         怎么样”——一般是自带话题的新问题，不能凭“怎么”就判追问）；
      6. 很短（≤10 字）且带问法标记 → followup_question（“为什么”、
         “什么意思”这类光秃秃的追问）；
      7. 新任务祈使开头（帮我/请/给我…）→ new_task；
      8. 较长（>10 字）且带问法标记的完整问句 → new_task（自带话题）；
          长句（>20 字）→ new_task（长句一般自包含）；
      9. 剩下的拿不准：有 model_caller 就问小模型兜底，问不出/
         （注：没有信号词的极短句——如单独一句“问题B”——不硬判
         delta：它完全可能是个新话题，硬判会把上一任务状态错拼
         进提示；宁可走兜底，判成 followup_question 也只是多一次
         改写尝试，不注入任务状态块。）
          不可用 → 有在办任务时保守判 followup_question（接上文
          总比当新任务答非所问强），否则 new_task。
    """
    s = (text or "").strip()
    if not s:
        return CHITCHAT
    if s.lower() in _CHITCHAT_EXACT:
        return CHITCHAT
    if not _has_context(history, task_state):
        return NEW_TASK
    has_task = bool(task_state and (task_state.get("last_task") or "").strip())
    short = len(s) <= 20
    _speech = analyze_speech_act(s)
    if _speech.has_question and _speech.confidence == "high":
        if any(s.startswith(w) for w in _NEW_TASK_STARTERS) and not _speech.question_slot:
            return NEW_TASK
        _referential = bool(re.search(
            r"^(?:那|这)|那个|这个|上面|刚才|它|他|她|来着", s))
        return (FOLLOWUP_QUESTION
                if _speech.question_slot or _referential or len(s) <= 8
                else NEW_TASK)
    if short and any(w in s for w in _DELTA_WORDS):
        return FOLLOWUP_DELTA
    if has_task and len(s) <= 6 and s.rstrip("。！!~～ ") in _ACK_WORDS:
        return FOLLOWUP_DELTA
    if short and any(w in s for w in _REFER_WORDS):
        return FOLLOWUP_QUESTION
    if len(s) <= 10 and any(w in s for w in _QUESTION_MARKERS):
        return FOLLOWUP_QUESTION
    if any(s.startswith(w) for w in _NEW_TASK_STARTERS):
        return NEW_TASK
    if len(s) > 10 and any(w in s for w in _QUESTION_MARKERS):
        # 较长的完整问句（带问法标记、又没有指代词）一般自带话题、
        # 是自包含的新问题，如“示例城市明天的天气怎么样？”。
        return NEW_TASK
    if len(s) > 20:
        return NEW_TASK
    # 拿不准：小模型兜底分类（只给四个标签让它选）。
    kind = _classify_with_model(s, history, task_state, model_caller)
    if kind is not None:
        return kind
    return FOLLOWUP_QUESTION if has_task else NEW_TASK


def _classify_with_model(text, history, task_state, model_caller):
    """小模型兜底分类：返回四个标签之一；不可用/答得不对返回 None。"""
    caller = model_caller or default_model_caller
    task_line = ""
    if task_state and task_state.get("last_task"):
        task_line = f"\n正在进行的任务：{task_state['last_task']}"
    prompt = (
        "判断用户最新一句话属于哪一类，只回答标签本身，不要解释。\n"
        "标签：new_task（新任务）/ followup_delta（对上一任务的增量调整）/"
        " followup_question（接着上文的追问）/ chitchat（闲聊）。\n"
        f"最近对话：\n{_history_text(history) or '（无）'}{task_line}\n"
        f"用户最新一句：{text}"
    )
    try:
        raw = caller(prompt)
    except Exception:
        logger.warning("追问分类的小模型不可用，按规则默认走。", exc_info=True)
        return None
    raw = (raw or "").strip()
    for kind in ALL_KINDS:
        if kind in raw:
            return kind
    return None


def _bigrams(text):
    """字符二元组集合（健全性检查用：判断改写和原句/上文有没有关系）。"""
    s = re.sub(r"\s+", "", text or "")
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set()


def _rewrite_sane(original, rewritten, history, task_state):
    """改写结果健全性检查：过长/过短/与原句及上文完全无关 → 不合格。

    “有关”的判法：改写句和（原句 + 上一任务 + 最近几轮用户话）之间
    至少共享一个字符二元组。改写本来就是把上文的词搬进句子里，
    一个共享词都没有的改写只可能是模型在自由发挥。
    """
    if not rewritten:
        return False
    if len(rewritten) > REWRITE_MAX_CHARS:
        return False
    if len(rewritten) > max(40, len(original) * 6):
        return False
    if len(rewritten) < 2:
        return False
    context_parts = [original or ""]
    if task_state and task_state.get("last_task"):
        context_parts.append(task_state["last_task"])
    for m in _recent_history(history, limit=4):
        if m.get("role") == "user":
            context_parts.append(m["content"])
    context_grams = set()
    for part in context_parts:
        context_grams |= _bigrams(part)
    if context_grams and not (_bigrams(rewritten) & context_grams):
        return False
    return True


def rewrite_followup(text, history=None, task_state=None, model_caller=None):
    """把一句不自包含的追问改写成自包含句；改不了就原样返回。

    - 没有历史（最近一轮都没有）→ 跳过，不调模型；
    - 模型不可用/抛错 → 原样返回（静默降级，只记日志）；
    - 改写结果没过健全性检查 → 原样返回。
    """
    s = (text or "").strip()
    if not s:
        return text
    if not _recent_history(history, limit=1):
        return text
    caller = model_caller or default_model_caller
    task_line = ""
    if task_state and task_state.get("last_task"):
        task_line = f"\n正在进行的任务：{task_state['last_task']}"
    prompt = (
        "把用户最新一句话改写成一句自包含的话：结合最近对话补全它省略的"
        "对象、范围和指代，让没看过上文的人也能懂。只输出改写后的那句话，"
        "不要解释、不要加引号。改写不能改变原意，也不要添加用户没提的要求。\n"
        f"最近对话：\n{_history_text(history)}{task_line}\n"
        f"用户最新一句：{s}"
    )
    try:
        raw = caller(prompt)
    except Exception:
        logger.warning("追问改写的小模型不可用，本轮用原句。", exc_info=True)
        return text
    rewritten = (raw or "").strip().strip("“”\"'「」").strip()
    # 模型有时会带个前缀（如“改写：”），剥掉再判。
    rewritten = re.sub(r"^(改写后|改写)[:：]\s*", "", rewritten)
    if not _rewrite_sane(s, rewritten, history, task_state):
        logger.info("追问改写结果没过健全性检查，本轮用原句：%r", rewritten[:80])
        return text
    if rewritten == s:
        return text
    logger.info("追问改写：%r → %r", s, rewritten)
    return rewritten


def task_state_block(task_state):
    """上一任务状态拼成给主模型看的提示块（followup_delta 时注入）。

    没有在办任务返回空串。内容只带任务原话和最近的增量调整，
    提醒主模型“这是增量、不是新任务”。
    """
    if not task_state or not (task_state.get("last_task") or "").strip():
        return ""
    lines = [
        "【上一任务状态】",
        f"正在进行的任务：{task_state['last_task']}",
    ]
    params = task_state.get("params") or {}
    deltas = params.get("deltas") or []
    if deltas:
        lines.append("此前的增量调整：" + "；".join(deltas[-3:]))
    if task_state.get("last_tool"):
        lines.append(f"最近用过的工具：{task_state['last_tool']}")
    lines.append(
        "用户这句话是对上面这个任务的增量调整，请在原任务基础上按增量"
        "处理，不要当成一个全新的任务。"
    )
    return "\n".join(lines)
