# tools/persona_mode.py（双挡判定：聊天挡 / 干活挡，人格层第 2 件，2026-12-08）
#
# 背景（《十二手感根治方案》第三节②）：十二以前只有一个挡——
# 干活挡：系统提示被工具/确认/进度规矩占满，闲聊也按汇报模式
# 输出，所以死板。现在分两个挡：
#   - 聊天挡（默认）：人格领头，程序规矩（步骤汇报、请示收尾）
#     退后，回复按回话原则 + 说话样本走；
#   - 干活挡：用户 明确交代一件事、或它开始调工具了，进这一挡。
#     规矩领头，但汇报语气还是人格的，不许切成公文腔。
# 切换条件写死在本模块的规则里，不让模型自己猜：
#   明确任务指令 → 干活挡；明确闲聊/状态信号 → 聊天挡；任务的
#   后续问句（增量调整、接着问结果）留在干活挡，直到出现明确
#   闲聊信号；其余拿不准的，沿用上一挡，没有上一挡就聊天挡
#   （方案原话：判定拿不准时按聊天挡处理）。
# 本模块只做纯规则判定 + 挡位说明文本，不调模型、不读库。

import re

CHAT = "chat"
WORK = "work"
ALL_MODES = (CHAT, WORK)

# 明确任务信号：祈使开头 + 办事动词。命中任意一个就算 用户 在
# 交代一件事（增量信号由 turn_kind 的 followup_delta 另行覆盖，
# 所以「帮我扩大范围」两条路都通向干活挡）。
_TASK_STARTERS = ("帮我", "请你", "给我", "替我", "麻烦你")
_TASK_WORDS = (
    "查一下", "看一下", "算一下", "找一下", "搜一下", "写一下",
    "整理一下", "检查一下", "跑一下", "试一下", "装一下",
    "删掉", "删除", "改成", "换成", "关掉", "关闭", "打开", "开启",
    "部署", "提醒我", "记一下", "存一下", "发给", "发一下",
    "下载", "订一下",
)
# 「把 X 关/删/改/开/发 …」句式：中间隔着指代词，靠句式认。
_TASK_BA_RE = re.compile(r"^把.{1,12}?(关|删|改|开|发|交|存)")

# 明确闲聊/状态信号：他在说自己的状态，不是在交代事。命中且
# 没有任务信号时回聊天挡（任务信号先判，所以「累了，帮我查
# 一下限购」走干活挡，不被「累」抢走）。
_CHAT_WORDS = (
    "累", "烦", "无聊", "想家", "想睡", "困了", "睡醒", "醒了",
    "饿", "开心", "难受", "头疼", "不舒服", "哈哈", "想你",
)


def _has_task_signal(s):
    if any(s.startswith(w) for w in _TASK_STARTERS):
        return True
    if any(w in s for w in _TASK_WORDS):
        return True
    return bool(_TASK_BA_RE.match(s))


def _has_chat_signal(s):
    return any(w in s for w in _CHAT_WORDS)


def classify_persona_mode(text, prev_mode=None, turn_kind=None,
                          has_active_task=False):
    """判本轮挡位：返回 "chat" 或 "work"。

    参数 prev_mode：本会话上一轮的挡位（None = 还没有）；
    参数 turn_kind：A4 的轮次分类（new_task / followup_delta /
    followup_question / chitchat），调用方有就传，没有传 None、
    只按文本信号判。
    参数 has_active_task：当前会话是否有进行中的活跃任务（分寸第一期
    T2 解耦 followup_delta：无活跃任务且上一挡不是 work 时，闲聊补句
    留在 chat，不再硬切 work）。
    判定顺序（写死）：
      1. turn_kind 是 chitchat → 聊天挡；
      2. 文本带明确任务信号 → 干活挡；
      3. turn_kind 是 followup_delta 且（有活跃任务 或 上一挡是 work）→ 干活挡；
      4. 文本带明确闲聊/状态信号 → 聊天挡；
      5. 其余（含 followup_question 的后续问句、拿不准的短句）：
         沿用上一挡；没有上一挡 → 聊天挡。
    """
    s = (text or "").strip()
    prev = prev_mode if prev_mode in ALL_MODES else None
    if turn_kind == "chitchat":
        return CHAT
    if s and _has_task_signal(s):
        return WORK
    if turn_kind == "followup_delta" and (has_active_task or prev == WORK):
        return WORK
    if s and _has_chat_signal(s):
        return CHAT
    return prev or CHAT


_MODE_BLOCKS = {
    CHAT: (
        "【本轮挡位：聊天】这一轮是日常聊天：人格领头——按回话原则"
        "和说话样本的语气回话，先有人味再谈事；不列计划、不分条报"
        "进度、不以请示收尾；不要主动调用工具，除非 用户 明确交代"
        "要做一件事。"
    ),
    WORK: (
        "【本轮挡位：干活】这一轮在办正事：规矩领头——按事确认、"
        "安全边界、做完留痕，一件一件办利索；但汇报和回答的语气"
        "照说话样本来，还是家里人说话，不许切成公文腔。"
    ),
}


def persona_mode_block(mode):
    """挡位说明文本：拼进系统消息（DeepSeek 循环路）或 model_prompt
    （其他路）。mode 不是 chat/work 时返回空串（不拼）。"""
    return _MODE_BLOCKS.get(mode or "", "")
