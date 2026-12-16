# channels/approval.py（渠道确认出口，A3，2026-12-06）
# 作用：网页端有确认卡 UI，渠道（QQ 等）没有——工具循环停在确认卡
# 上时，ask() 返回 reply="" + needs_approval，渠道层以前只取 reply，
# 用户只收到沉默。这里给渠道层补上确认出口的三件小事：
#   1. format_approval_prompt：把 needs_approval（ask 返回的现成确认
#      卡数据：summary / tool / risk_level）翻成一条人话提示消息，
#      说清要确认什么、怎么回；
#   2. classify_approval_reply：用户下一条消息是不是对挂起卡的应答
#      ——确认词口径与 tools/followup_rewrite 的确认应答短句对齐
#      （整句命中、短句才算，长句里带个「好」字不算批准）；
#   3. 挂起本身按 conversation_key 存（在 web/server.py 的渠道接线
#      里），A 会话的卡只能被 A 会话的应答处理，跨会话批不到。
# 批准语义与按事确认完全一致：一轮时效、绑原任务、四种例外照旧
# 单独建卡——本模块只负责「把卡送到用户面前 + 把应答送回去」，
# 不碰判定（判定在 tools/tool_gateway.py / tools/matter_approval.py）。

# 确认应答词：与 followup_rewrite._ACK_WORDS 对齐（那边是「有在办
# 任务时的确认推进」，这边是「对挂起确认卡的批准」，口径一致），
# 再补「同意 / 没问题」两个卡面常用词。
CONFIRM_WORDS = (
    "确认", "好", "好的", "可以", "行", "嗯", "对", "就这样",
    "开始吧", "做吧", "同意", "没问题",
)

# 取消应答词：命中走 resolve_approval 的 cancel 路（告诉模型用户
# 没同意、接着把那轮跑完），不是简单丢弃。
CANCEL_WORDS = ("取消", "不要", "算了", "不用了", "停", "别删", "不删了")

# 应答判定只认短句：超过这个长度的话多半是新消息，不许拿里面
# 夹带的确认词当批准（和 followup 的 ≤6 字口径一致，这边放宽到
# 8 字容纳「没问题，删吧」这类仍属应答的话——不，宁严勿宽：
# 与 followup 一致用 6 字，超了就按新消息处理，卡还留在任务里，
# 用户在网页端仍可处理，渠道侧重新触发即可，不会误批）。
_MAX_REPLY_CHARS = 6

_TRAILING = "。！!~～… "


def classify_approval_reply(text):
    """判一条渠道消息是不是对挂起确认卡的应答。

    返回 "confirm" / "cancel" / None（None = 不是应答，按新消息
    处理）。只认整句短句：去空白和句末标点后整句命中词表才算。
    """
    s = (text or "").strip().rstrip(_TRAILING).strip()
    if not s or len(s) > _MAX_REPLY_CHARS:
        return None
    if s in CONFIRM_WORDS:
        return "confirm"
    if s in CANCEL_WORDS:
        return "cancel"
    return None


def format_approval_prompt(needs_approval):
    """把 needs_approval 翻成发给渠道用户的一条确认提示。

    用 ask() 返回的现成字段（summary 是网页确认卡上那句人话摘要、
    tool 是工具名），不新造数据结构。说清三件事：要确认什么、
    回「确认」即批准、回其他内容不批。
    """
    na = needs_approval or {}
    summary = (na.get("summary") or "").strip() or "确认执行这个操作"
    tool = (na.get("tool") or "").strip()
    head = f"有一步需要你确认：{summary}"
    if tool:
        head += f"（工具：{tool}）"
    return (
        head + "。\n"
        "回复「确认」我就执行；回复「取消」就不做；"
        "回复其他内容，我会当成新消息处理，这一步先不执行。"
    )
