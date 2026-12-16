# web/server.py（本地网页入口的服务程序）
# 作用：在你自己的电脑上跑一个很小的网页服务，让你用浏览器和 Agent 对话。
# 原理：只用 Python 自带库（http.server），不装任何新依赖。
#   打开浏览器访问 http://127.0.0.1:8000，就能看到聊天页面（web/index.html）；
#   你在页面里发消息，服务把消息交给 main.py 的 run_question()（和黑窗口
#   里打字走的是同一套逻辑：路由 → 模型 → 预算 → 日志），再把回答返回给页面。
#   对话历史和预算跟踪器由服务进程一直拿着，和 chat_loop() 的做法一样。
# 安全：只监听 127.0.0.1（本机），不对外网开放，别人打不开你的页面；
#       不记录 API Key，日志和记账走原来那套（logs/agent.log、logs/budget_usage.json）。
# 用法（在项目根目录下）：
#   python -m web.server            # 默认本机 8000 端口
#   python -m web.server --port 8080  # 换个端口
#   然后在浏览器打开 http://127.0.0.1:8000
# 停止：按 Ctrl+C。
#
# 接口（给页面用的，前后端只通过这几个接口打交道，页面里不写后端逻辑）：
#   GET  /            → 聊天页面（web/index.html）
#   GET  /api/status  → 模型状态 + 预算 + 记忆是否启用（JSON，含 memory_enabled）
#   POST /api/chat    → 发消息，请求 JSON {"message": "..."}，
#                        返回 JSON {"reply": 回答, "model": 模型名,
#                        "mode": "real" 或 "demo", "cost_usd": 成本,
#                        "usage": Token 用量}；
#                        工具循环停在确认卡上时返回
#                        {"mode": "waiting_approval",
#                         "needs_approval": {task_id, approval_id, tool,
#                         args, risk_level, expires_at}}，本轮不写历史、
#                         不存记忆，等确认结果回来再恢复；
#                        出错时返回 {"error": 原因}。
#   POST /api/chat/confirm → 处理一张确认卡，请求 JSON
#                        {"task_id": 任务 id, "approval_id": 确认编号,
#                         "decision": "confirm"（确认执行）或 "cancel"（取消）}，
#                        确认了就执行存着的参数、把停住的那轮跑完，
#                        返回和 /api/chat 成功时一样的字典；
#                        取消了也跑完（模型按“用户没同意”继续答）。
#                        已经处理过、超时、参数被改过时回 409 + 原因，
#                        不会执行第二次。
#   GET  /api/approvals/pending → 所有等确认的任务（JSON
#                        {"approvals": [{task_id, goal, approval}]}），
#                        刷新页面后还能找回没点的卡；已经过期的卡不列
#                        （10 分钟没点，点了也没用）。
#   POST /api/reset   → 开新对话：先把当前对话总结保存，再清空历史，
#                        返回 {"ok": true}。
#   GET  /api/conversations → 最近对话列表（JSON {"conversations": [...]}，
#                        每条只有 id、标题、开始/更新时间，不带正文）。
#   GET  /api/conversations/current → 当前对话（41 号：刷新后恢复用，
#                        JSON {"id", "title", "summary", "messages",
#                        "transcript_status"}；没在聊时 messages 为空）。
#   POST /api/conversations/open → 回到一段旧对话，请求 JSON {"id": 对话 id}，
#                        返回 {"id", "title", "summary", "messages",
#                        "transcript_status"}：
#                        messages 是恢复的最近几轮（原样），有全文记录时
#                        恢复全文，页面按它重画聊天区，接着聊；找不到时回 404。
#   GET  /api/tasks/active → 正在跑的任务 + 进度（12 号：前端轮询用，
#                        JSON {"tasks": [{task_id, goal, status, progress}]}）。
#   GET  /api/tasks/unresolved → 没交代的任务（12 号：UNKNOWN + PAUSED，
#                        JSON {"tasks": [...]}），给页面上“恢复卡住的任务”入口用。
#   POST /api/tasks/<id>/resume → 续跑一条没交代的任务（12 号），
#                        跑完后返回和 /api/chat 成功时一样的字典
#                        （多一个 "ok": True）；又停在确认卡上时返回
#                        waiting_approval 字典；任务不对时回 409。
#   POST /api/tasks/<id>/discard → 作废一条没交代的任务（12 号），
#                        返回 {"ok": true}；任务不对时回 409。
#   GET  /api/memories → 已存记忆列表（JSON {"memories": [...], "memory_enabled": bool}，
#                        每条含 id、text、metadata：source/created_at/confidence/
#                        user_confirmed/confirmed；记忆未启用时列表为空）。
#   GET  /api/memories/<id>/scope → 删除范围预览（deletion_scope 的原样返回：
#                        删哪条、删几行 history、哪些地方不在删除范围内）。
#   POST /api/memories/<id>/forget → 忘一条记忆，请求 JSON {"confirmed": true}，
#                        只有 confirmed 为 true 才调 delete_memory(approve=True)；
#                        没确认时回 400、什么都不删。
#   POST /api/memories/correct → 纠正一条记忆，请求 JSON
#                        {"memory_id": id（页面上选的那条，优先用它）,
#                         "old_text": 旧内容（没选 id 时用它找）,
#                         "new_text": 正确的说法}，
#                        返回 correct_memory 的状态字典（updated / ambiguous /
#                        not_found / unchanged / failed）；ambiguous 时带候选列表，
#                        由页面让 用户 选一条再提交，不猜。
#
# 注意（给以后看代码的人）：
#   - 对话历史存在内存里（ChatState.messages），重启服务后清空；
#     但每段对话结束时都会总结保存（摘要 + 最近几轮存在硬盘上，
#     memory/conversation_summary.json），重启后左边“最近”列表里能找回，
#     点一条就能接着聊；新对话开始时读回最新摘要当上下文。
#   - 服务用 ThreadingHTTPServer，每个请求一个线程；ChatState 里有一把锁，
#     问、清空、读状态都走这把锁，一次只处理一个请求，历史和预算不会乱。
#   - 长期记忆走 mem0（见 memory/memory_store.py）：服务启动时建一个
#     Mem0Store（常驻只建一次），每轮提问前语义检索、回答后自动存；
#     记忆库建不好时不带记忆运行，服务照常启动。
#   - 监听地址和端口集中在下面的 ServerConfig 里改（命令行参数、环境变量
#     或默认值），不要在别处写死；默认仍是 127.0.0.1，不开放局域网。
#   - 身份验证还没做，预留了 authenticator 钩子（见 make_handler）；
#     以后开放局域网/手机访问时，先接上校验，再把 host 改成 0.0.0.0。
#   - 渠道层（channels/，万能接口）：main() 里按总开关
#     SHIER_CHANNELS_ENABLED（缺省关）接线（见 start_channels）：
#     handler 走 ChatState.ask，也就是 run_question 那条现成通路，
#     不另起对话入口。关着时服务行为和没有渠道层时一模一样，
#     /api/status 里也没有 channels 键；开了之后 /api/status 多一个
#     "channels" 键报每扇门的健康，缺凭据的门标 not_configured、
#     缺席不报错，服务照常启动。

import argparse
import ipaddress
import json
import logging
import os
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
from datetime import date

# 让直接运行 python web/server.py 也能找到项目根目录的 main.py、config.py。
# 用 python -m web.server 运行时本来就不需要这一行，加上也不影响。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import MONTHLY_BUDGET_USD, BudgetTracker, get_model_status  # noqa: E402
from main import (
    _memory_block,
    format_remember_not_stored_receipt,
    is_remember_command,
    remember_content,
    remember_result_event,
    retrieve_memory_context,
    run_question,
)  # noqa: E402
from tools.timing import Timer  # noqa: E402
from memory.conversation_summary import (  # noqa: E402
    CONVERSATION_SUMMARY_KEEP_LAST_ROUNDS,
    CONVERSATION_SUMMARY_TOKEN_LIMIT,
    ConversationSummaryStore,
    _truncate_summary,
    estimate_messages_tokens,
    make_deepseek_summarizer,
    summary_block,
)
from memory.conversation_store import (  # noqa: E402
    WEB_DEFAULT_KEY,
    ConversationStore,
    key_for_inbound,
    session_meta_for_inbound,
    web_conversation_key,
)
from memory.conversation_transcript import (  # noqa: E402
    TranscriptStore,
    message_fingerprint,
)
from memory.redaction import _redact_sensitive  # noqa: E402
from memory.correction_text import _infer_fact_slot  # noqa: E402
from memory.sqlite_store import resolve_event_date  # noqa: E402

logger = logging.getLogger("agent")

# INDEX_PATH（聊天页面文件）：按 server.py 的位置找，不依赖当前工作目录。
INDEX_PATH = Path(__file__).resolve().parent / "index.html"

# _MEMORY_SAVE_HISTORY_MAX（回答后存记忆时最多带最近几条消息）：
# 只带最近 6 条（约 3 轮），和 main.py 里记忆提取带的历史长度一致；
# 每轮都把全部历史发去提取又贵又慢，只带最近的就够了。
_MEMORY_SAVE_HISTORY_MAX = 6

# TRANSCRIPT_AUTO_PRUNE_ENABLED（对话全文自动保留期流转开关）：默认关。
# 2026-12-14 用户 点选“先止血，关掉自动清原文”——保留期口径定下来之前，
# 启动时绝不自动 prune/调模型写摘要/清空逐字原文。只有显式
# prune_transcripts(manual=True) 的手动入口还能跑；不要顺手打开本开关。
TRANSCRIPT_AUTO_PRUNE_ENABLED = False


@dataclass
class ServerConfig:
    """网页服务的监听配置（host 和 port 的唯一来源，别处不要写死）。

    默认只监听本机 127.0.0.1:8000，不对外网开放。
    改地址/端口的方式（优先级从高到低）：
      1. 命令行参数：python -m web.server --host 127.0.0.1 --port 8080
      2. 环境变量：AGENT_WEB_HOST / AGENT_WEB_PORT
      3. 下面 host / port 的默认值
    未来扩展（现在不做）：
      - 想开放局域网/手机访问：先接身份验证（见 make_handler 的
        authenticator 钩子），再把 host 改成 0.0.0.0；不要只改 host 不加校验。
      - 端口被占用：换个端口就行，不用改代码。
    """

    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls):
        """从环境变量读配置；读不到或格式不对时用默认值。"""
        host = os.environ.get("AGENT_WEB_HOST") or cls.host
        try:
            port = int(os.environ.get("AGENT_WEB_PORT") or cls.port)
        except ValueError:
            port = cls.port
        return cls(host=host, port=port)


def _summarize_delete_texts(texts):
    """删除确认卡里列出全部要删的记忆（第四轮 #5）：相同原文只列一次、
    后面标 ×N；太长时把过长的原文截短，实在放不下才用“等 N 条”收尾。"""
    counts = []
    seen = {}
    for text in texts:
        if text in seen:
            counts[seen[text]][1] += 1
        else:
            seen[text] = len(counts)
            counts.append([text, 1])

    def _piece(text, n, limit=None):
        shown = text if limit is None or len(text) <= limit else text[:limit] + "…"
        return f"「{shown}」" if n == 1 else f"「{shown}」×{n}"

    joined = "、".join(_piece(t, n) for t, n in counts)
    if len(joined) <= 60:
        return joined
    joined = "、".join(_piece(t, n, 12) for t, n in counts)
    if len(joined) <= 60:
        return joined
    kept = []
    hidden = 0
    for text, n in counts:
        piece = _piece(text, n, 12)
        if kept and len("、".join(kept)) + 1 + len(piece) > 55:
            hidden += n
            continue
        kept.append(piece)
    if hidden:
        kept.append(f"等 {hidden} 条")
    return "、".join(kept)


def _human_approval_summary(tool, args):
    """确认卡上的人话摘要（第三轮 #5）：卡上只显示一句话，不贴 JSON。

    delete_memory：删除记忆「{text}」；delete_memories：删除 N 条记忆
    （全部原文列出来，相同原文标 ×N，太长了再精简）；update_memory：把「old」改成「new」；
    revive_memory：恢复记忆「{text}」。不认的工具给一句通用话。
    """
    args = args or {}
    if tool == "delete_memory":
        text = (args.get("text") or "").strip()
        return f"删除记忆「{text}」" if text else "删除一条记忆"
    if tool == "delete_memories":
        items = args.get("items") or []
        if not items:
            return "删除多条记忆"
        texts = [((item or {}).get("text") or "").strip() for item in items]
        texts = [t for t in texts if t]
        if not texts:
            return f"删除 {len(items)} 条记忆"
        if len(texts) == 1:
            return f"删除记忆「{texts[0]}」"
        return f"删除 {len(texts)} 条记忆：{_summarize_delete_texts(texts)}"
    if tool == "update_memory":
        old = (args.get("old_text") or "").strip()
        new = (args.get("new_text") or "").strip()
        if old and new:
            return f"把记忆「{old}」改成「{new}」"
        return "修改一条记忆"
    if tool == "revive_memory":
        text = (args.get("text") or "").strip()
        return f"恢复记忆「{text}」" if text else "恢复一条已删记忆"
    if tool == "inspect_read_external":
        action_labels = {
            "list": "列出目录",
            "search": "窄搜日志/文件",
            "read_tail": "只读文件尾部",
            "read_lines": "只读分页",
        }
        action_label = action_labels.get(args.get("action") or "", "受控只读")
        path = (args.get("path") or "").strip()
        scope_root = (args.get("scope_root") or path).strip()
        return (
            f"工作区外受控只读（{action_label}）：目标「{path}」，"
            f"批准范围「{scope_root}」（仅限本轮只读，不含写删）"
        )
    if tool == "run_command":
        argv = [str(a) for a in (args.get("argv") or [])]
        cmd = " ".join(argv)[:160].strip()
        return f"执行命令「{cmd}」" if cmd else "执行一条本地命令"
    return "确认执行这个操作"


def _clean_approval_args(args):
    """确认卡上能给用户看的参数：去掉内部键（_ 开头）和 memory_id，
    只留人能看懂的原文。确认执行时后端用存着的任务参数，不靠前端
    传回来的这份，所以这里只做展示、不影响执行。items 里每条的
    memory_id 也去掉。"""
    if not isinstance(args, dict):
        return args
    out = {}
    for key, value in args.items():
        if str(key).startswith("_") or key == "memory_id":
            continue
        if isinstance(value, list):
            value = [
                {k: v for k, v in item.items() if k != "memory_id"}
                if isinstance(item, dict)
                else item
                for item in value
            ]
        out[key] = value
    return out


def _redacted_messages(messages):
    """显示层脱敏（第三轮 #9）：返回给页面的消息副本里，密码/卡号/
    密钥这类敏感内容替换成“【已隐藏敏感信息】”，只改返回的副本，
    不改内存里的历史和存着的记录。摘要卡本来就是脱敏过的，
    气泡一直是明文——这里把气泡也补上。"""
    out = []
    for item in messages or []:
        item = dict(item or {})
        if isinstance(item.get("content"), str):
            item["content"] = _redact_sensitive(item["content"])
        out.append(item)
    return out


def _correction_reply_text(correction):
    """纠正执行完后的确定性回复（2026-11-23 model fix #3，措辞）：
    改好了就直接说“已经改好了”，不提确认、不事后反问“要不要改”。
    correction 不是 updated 时返回 None（调用方保留模型原回复）。
    模型回答是存记忆之前生成的，不知道纠正已经改好了，才会说
    “等你确认后，我会把……存成新的说法”这种过时的话。"""
    if not isinstance(correction, dict):
        return None
    if correction.get("status") != "updated":
        return None
    old_text = (correction.get("old_text") or "").strip()
    new_text = (correction.get("new_text") or "").strip()
    if correction.get("resolution") == "already_corrected_in_turn":
        # 分寸第一期 T5：本轮已由工具改好、save_turn 复核命中的纠正，回执说人话：
        # 只报「改好了+新事实」，不念账本旧文、不暴露内部双处理。
        import re as _re

        clean_new = _re.sub(r"^(?:对了|顺便|另外)[，,\s]+", "", new_text).strip() or new_text
        if clean_new:
            return f"已经改好了：{clean_new}。"
        return "已经改好了。"
    if old_text and new_text and old_text != new_text:
        return f"已经改好了：把“{old_text}”改成了“{new_text}”。"
    if new_text:
        return f"已经改好了：{new_text}。"
    return "已经改好了。"


def _slot_conflict_reply_text(store, stored, user_text=None):
    """无纠正词的新陈述存成新行、同槽旧行还在时的回复（2026-11-23
    model fix #3，措辞）：只认记下了，不反问“要不要改”。
    stored 是本轮存下的句子列表；没有同槽冲突时返回 None（调用方
    保留模型原回复）。store 没有 _find_same_slot_conflicts 时返回 None。"""
    if user_text:
        from memory.speech_act import analyze_speech_act
        if analyze_speech_act(user_text).has_question:
            return None
    for sent in stored or []:
        slot, value = _infer_fact_slot(sent)
        if slot is None:
            continue
        try:
            conflicts = store._find_same_slot_conflicts(slot, value)
        except Exception:
            return None
        if conflicts:
            return f"记下了：{sent.rstrip('。！')}。"
    return None


class ChatState:
    """一次服务运行里的对话状态：共用的预算跟踪器 + 对话历史 + mem0 长期记忆库。

    做法和 main.py 的 chat_loop() 一样：整个服务进程只用一个
    BudgetTracker 和一个 messages 历史（user 和 assistant 消息按时间顺序）。
    成功拿到回答后，才把本轮 user 问题和 assistant 回答追加进历史；
    演示模式或调用失败时，历史不动。
    对话历史只保存在内存里，重启服务后清空；但每段对话结束（开新对话、
    回到旧对话、停服务）时都会总结保存——摘要 + 最近几轮存在硬盘上
    （memory/conversation_summary.json），重启后左边“最近”列表里能找回。
    长期记忆：memory_store 不传时不带记忆；传了时，每轮提问前先语义检索
    相关记忆拼进发给模型的问题里（历史里仍记原话），回答成功后把本轮
    及最近的消息存进长期记忆（mem0 自动提取，不用确认）。
    对话摘要：summary_store 不传时不记摘要；传了时，每轮后历史超
    32,000 token 就总结压缩一次、记一笔最近对话，新对话开始时读回
    最新摘要当上下文。
    记忆数据只保存在本地（memory/mem0_chroma/ + memory/history.db），不上传。
    """

    def __init__(self, budget_tracker=None, memory_store=None, summary_store=None,
                 tool_gateway=None, task_store=None, search_service=None,
                 transcript_store=None, conversation_store=None, summarizer=None,
                 compact_token_limit=None, compact_keep_rounds=None,
                 followup_caller=None, correction_inbox=None, trace_path=None):
        self.tracker = budget_tracker or BudgetTracker()
        # 会话持久化（A1，2026-12-06）：历史按 conversation_key 分开存，
        # self.messages 只是「当前活跃会话」那一份的视图（见下面的
        # messages property）。conversation_store 不传时不落盘，行为
        # 和以前一样（纯内存）；传了时每轮完成即落盘、会话首次用时
        # 按键恢复「摘要 + 摘要之后最近 N 轮」。
        self.conversation_store = conversation_store
        # 会话压缩（A2）用的 summarizer：不传时借 summary_store 的；
        # 两个都没有就不压缩（摘要库那条老路不受影响）。
        self._summarizer = summarizer
        self.compact_token_limit = (
            compact_token_limit
            if compact_token_limit is not None
            else CONVERSATION_SUMMARY_TOKEN_LIMIT
        )
        self.compact_keep_rounds = (
            compact_keep_rounds
            if compact_keep_rounds is not None
            else CONVERSATION_SUMMARY_KEEP_LAST_ROUNDS
        )
        self._histories = {}
        self._history_seqs = {}
        self._key_meta = {}
        # 轻量任务状态（A4b，2026-12-06）：按 conversation_key 存
        # {last_task, params, last_tool}，外加每会话最近一轮的分类
        # 结果（可观测痕迹，页面/测试可读）。只存内存、不落盘——
        # 它是“接上文”用的工作状态，不是事实真相；服务重启后从
        # 第一轮重新攒起（历史本身有第 1 包的落盘恢复兜底）。
        self._task_states = {}
        self._last_turn_kinds = {}
        # 双挡状态（人格层第 2 件，2026-12-08）：按 conversation_key
        # 存本会话当前挡位（chat/work），判定规则在
        # tools/persona_mode.py（写死、不让模型猜）。只存内存：
        # 挡位是接话的工作状态，不是事实；重启后第一轮按默认
        # 聊天挡起，再随对话切换。
        self._persona_modes = {}
        # 分寸第一期（T3/T5）：按 conversation_key 存会话级临时分寸状态
        # （可序列化 dict：prefer_short / no_repeat_confirm / TTL 等）。
        self._session_tacts = {}
        # 分寸第一期（T1/T3）：旁路透视单路径（None 用默认 data/traces/turn_traces.jsonl）。
        self._trace_path = trace_path
        # 纠正闭环·待提炼清单（人格层第 3 件，2026-12-08）：不传
        # 时第一次捕获才按默认路径建（data/persona/…）；捕获只是
        # 记账，失败永远不拦聊天（见 _capture_dissatisfaction_locked）。
        self._correction_inbox = correction_inbox
        # 追问分类/改写用的小模型 caller（A4）：不传时用
        # tools.followup_rewrite.default_model_caller（flash），
        # 测试时传假的进来。
        self._followup_caller = followup_caller
        self._web_key = WEB_DEFAULT_KEY
        self._active_key = self._web_key
        self.messages = []
        self.memory_store = memory_store
        self.summary_store = summary_store
        # 工具循环用的网关、任务存储、搜索服务：不传时第一次用才建
        # （懒加载——服务启动时不建任务文件、不碰搜索服务的 Key）；
        # 测试时传假的进来。
        self._tool_gateway = tool_gateway
        self._task_store = task_store
        self._search_service = search_service
        # 全文记录存储（38 号）：不传时第一次用才建，测试时传假的进来。
        self._transcript_store = transcript_store
        # 渠道层（channels/）：start_channels() 接线成功后挂在这里
        # （ChannelService），没接线/总开关关时为 None；status() 据此
        # 决定要不要在返回里带 channels 健康，None 时不带、行为不变。
        self.channel_service = None
        # _lock（并发锁）：服务用 ThreadingHTTPServer，每个请求一个线程。
        # 没有这把锁，两个 /api/chat 同时跑会互相污染历史（你问你的、他答他的，
        # 追加顺序乱掉），还可能同时通过预算检查、多记一笔费用。
        # 所以问、清空、读状态都走这把锁，一次只处理一个请求；本机单人用，
        # 等一会儿没关系，顺序和预算不会错。调用模型时会一直拿着锁，
        # 期间别的请求（包括看状态、清空）会等一等，这是为了保证一致性。
        # RLock：ask() 外层要先切会话键再进 _ask_impl（它自己也拿锁），
        # 同一线程重入必须放行；跨线程的串行语义和 Lock 一样。
        self._lock = threading.RLock()

    # ---------- 会话键与历史（A1，2026-12-06） ----------

    @property
    def messages(self):
        """当前活跃会话的历史（视图）：背后是 _histories[活跃键] 那一份。

        以前整个服务共用一条全局列表；现在按 conversation_key 分开：
        网页一条、每个渠道私聊/群聊各一条，互不可见。老代码和测试
        照旧读写 self.messages，读到的永远是当前活跃会话那一份。
        """
        return self._histories.setdefault(self._active_key, [])

    @messages.setter
    def messages(self, value):
        value = list(value)
        self._histories[self._active_key] = value
        # 外部整体换入的历史没有落盘 seq 对照，seq 一律记 None：
        # 压缩推进 summary_upto_seq 时遇到 None 就停手，不猜。
        self._history_seqs[self._active_key] = [None] * len(value)

    def _seq_list(self):
        """当前活跃会话历史对应的落盘 seq 列表（和 messages 等长对齐）。"""
        seqs = self._history_seqs.get(self._active_key)
        msgs = self._histories.get(self._active_key) or []
        if seqs is None or len(seqs) != len(msgs):
            seqs = [None] * len(msgs)
            self._history_seqs[self._active_key] = seqs
        return seqs

    def _is_web_active(self):
        """当前活跃会话是不是网页那条（摘要库/全文记录只服务网页）。"""
        return self._active_key == self._web_key

    # ---------- 轻量任务状态（A4b，2026-12-06） ----------

    def task_state(self, conversation_key=None):
        """读某会话的轻量任务状态（{last_task, params, last_tool}）。

        不传键时读当前活跃会话；没有状态时返回 None。返回的是副本，
        改它不影响内部那份。
        """
        key = conversation_key if conversation_key is not None else self._active_key
        state = self._task_states.get(key)
        if state is None:
            return None
        return {
            "last_task": state.get("last_task"),
            "params": dict(state.get("params") or {}),
            "last_tool": state.get("last_tool"),
        }

    def last_turn_kind(self, conversation_key=None):
        """某会话最近一轮的分类结果（new_task/followup_*/chitchat）。

        分类的可观测痕迹：日志里每轮都记，这里再留一份最近值，
        页面展示和测试核对都从这儿读。没有时返回 None。
        """
        key = conversation_key if conversation_key is not None else self._active_key
        return self._last_turn_kinds.get(key)

    def persona_mode(self, conversation_key=None):
        """某会话当前挡位（chat/work）；还没判过返回 None。

        可观测痕迹：页面展示和测试核对都从这儿读（同
        last_turn_kind 的口径）。
        """
        key = conversation_key if conversation_key is not None else self._active_key
        return self._persona_modes.get(key)

    def session_tact(self, conversation_key=None):
        """某会话当前的临时分寸状态副本（没有时返回空 dict）。"""
        key = conversation_key if conversation_key is not None else self._active_key
        st = self._session_tacts.get(key)
        return dict(st) if isinstance(st, dict) else {}

    @property
    def correction_inbox(self):
        """待提炼清单（第一次访问时按默认路径建）：审阅方（审阅方）
        从这里读 pending；测试可经构造参数注入临时清单。"""
        if self._correction_inbox is None:
            from memory.correction_inbox import CorrectionInbox, default_inbox_path

            self._correction_inbox = CorrectionInbox(default_inbox_path())
        return self._correction_inbox

    def _capture_dissatisfaction_locked(self, prompt):
        """纠正闭环·捕获（调用方已拿锁）：本轮 用户 的话命中不满
        信号时，把「他的原话 + 上一轮十二的回复」攒进待提炼清单。

        在本轮处理之前记：记的是他对上一轮的不满，上一轮的回复
        还在历史尾部。捕获纯记账——识别/落盘出任何问题都只记日志，
        绝不拦聊天（同分类/改写的降级口径）。
        """
        try:
            from memory.correction_inbox import detect_dissatisfaction

            category = detect_dissatisfaction(prompt)
            if not category:
                return None
            prev_assistant = ""
            for msg in reversed(self.messages):
                if msg.get("role") == "assistant":
                    prev_assistant = msg.get("content") or ""
                    break
            key = self._active_key or ""
            channel = key.split(":", 1)[0] if ":" in key else "web"
            entry = self.correction_inbox.append(
                conversation_key=key,
                channel=channel,
                user_text=prompt,
                prev_assistant_text=prev_assistant,
                category=category,
            )
            logger.info(
                "correction_captured | id=%s category=%s conv=%s",
                entry["id"], category, key,
            )
            return category
        except Exception:
            logger.warning("纠正闭环捕获失败，本轮照常聊。", exc_info=True)
            return None

    def _update_task_state_locked(self, prompt, turn_kind, outcome):
        """一轮成功后更新当前会话的任务状态（调用方已拿锁）。

        new_task：本轮的话成为新的 last_task、增量参数清零；
        followup_delta：任务不变，把这句记进 params.deltas；
        followup_question / chitchat：任务状态不动（问问/闲聊
        不改变“正在办的事”）。last_tool 只从本轮 outcome 的
        searches 痕迹里认（用过站外搜索就记 web_search），认不出
        就保留旧值——这是轻量状态，宁可旧、不可编。
        """
        key = self._active_key
        state = self._task_states.setdefault(
            key, {"last_task": None, "params": {}, "last_tool": None}
        )
        if turn_kind == "new_task":
            state["last_task"] = prompt
            state["params"] = {}
        elif turn_kind == "followup_delta":
            deltas = state["params"].setdefault("deltas", [])
            deltas.append(prompt)
            del state["params"]["deltas"][:-5]
        if outcome and outcome.get("searches"):
            state["last_tool"] = "web_search"

    def _switch_web_key(self, new_key, *, migrate_state=None):
        """网页会话换键（拿到正式 conversation id / 打开旧对话时）。

        migrate_state=True（或默认仅在首轮临时键 WEB_DEFAULT_KEY 换正式键时）
        把内存里正在聊的历史与临时分寸/挡位/任务状态跟着迁过去；
        切换旧对话（open_conversation）或开新对话（reset）传 migrate_state=False，
        绝不把上一场对话的临时状态误迁进另一场对话。
        """
        old_key = self._web_key
        should_migrate = (old_key == WEB_DEFAULT_KEY) if migrate_state is None else bool(migrate_state)
        if new_key != old_key:
            if should_migrate:
                if old_key in self._histories and new_key not in self._histories:
                    self._histories[new_key] = self._histories.pop(old_key)
                    self._history_seqs[new_key] = self._history_seqs.pop(
                        old_key, [None] * len(self._histories[new_key])
                    )
                # 分寸第一期 T3：首轮换键同步迁移分寸/挡位/分类/任务状态，
                # 避免首轮拿到正式 conversation_id 后临时状态丢在旧键里。
                for _state_map in (
                    self._persona_modes,
                    self._last_turn_kinds,
                    self._task_states,
                    self._session_tacts,
                ):
                    if old_key in _state_map and new_key not in _state_map:
                        _state_map[new_key] = _state_map.pop(old_key)
            self._web_key = new_key
        self._active_key = new_key

    def _sync_web_key_from_summary(self):
        """网页会话有了正式 conversation id 后，把键对齐过去。

        摘要库 sync 之前 current_id 可能是 None（键先用 web:dm:local）；
        sync 建好记录后键换成 web:conv:<id>，落盘的旧轮次跟着改名，
        不留两套真相。失败只记日志，不拦聊天。
        """
        if self.summary_store is None or not self._is_web_active():
            return
        try:
            conv_id = getattr(self.summary_store, "current_id", None)
        except Exception:
            return
        if not conv_id:
            return
        new_key = web_conversation_key(conv_id)
        old_key = self._web_key
        if new_key == old_key:
            return
        if self.conversation_store is not None:
            try:
                self.conversation_store.rename_session(old_key, new_key)
            except Exception:
                logger.warning("网页会话落盘改名失败。", exc_info=True)
        self._switch_web_key(new_key, migrate_state=True)

    def _activate_key(self, key, meta=None):
        """把活跃会话切到 key（调用方已拿锁）：首次用时从落盘恢复。"""
        if meta:
            self._key_meta[key] = meta
        self._active_key = key
        self._ensure_history_loaded(key)

    def _ensure_history_loaded(self, key):
        """某会话第一次被用到时，从 conversation_store 恢复上下文。

        恢复口径：摘要留在 sessions 表里（渠道问答时拼进提示），
        内存历史只装摘要之后最近 N 轮原文（store.restore_context）。
        已加载过的会话不重复恢复（内存那份才是正在聊的真相）。
        """
        if key in self._histories:
            return
        self._histories[key] = []
        self._history_seqs[key] = []
        if self.conversation_store is None:
            return
        try:
            ctx = self.conversation_store.restore_context(key)
        except Exception:
            logger.warning("恢复会话历史失败：key=%s。", key, exc_info=True)
            return
        self._histories[key] = [dict(m) for m in ctx["messages"]]
        self._history_seqs[key] = list(ctx["seqs"])

    def _session_summary_block(self, key):
        """某会话已有的摘要拼成提示块（没有摘要/没落盘时返回空串）。"""
        if self.conversation_store is None:
            return ""
        try:
            session = self.conversation_store.get_session(key)
        except Exception:
            logger.warning("读会话摘要失败：key=%s。", key, exc_info=True)
            return ""
        if not session:
            return ""
        return summary_block(session.get("summary") or "")

    def _maybe_compact_session_locked(self):
        """会话级压缩（A2，调用方已拿锁）：超阈值时把最老一批消息
        先 flush 进长期记忆、再摘要进 sessions 表并推进 upto_seq。

        和摘要库 maybe_compact 的分工：网页会话有 summary_store 时
        走摘要库那条老路（这里跳过）；其余会话（渠道各键、或没配
        summary_store 的网页）走这里。原文永远留在 messages 表，
        这里只裁内存历史。summarizer 没配/返回空时什么都不动，
        下一轮再试——尤其不许推进 summary_upto_seq。
        """
        if self.conversation_store is None:
            return False
        if self._is_web_active() and self.summary_store is not None:
            return False
        summarizer = self._summarizer
        if summarizer is None and self.summary_store is not None:
            summarizer = getattr(self.summary_store, "summarizer", None)
        if summarizer is None:
            return False
        key = self._active_key
        messages = self._histories.get(key) or []
        if not messages:
            return False
        try:
            if estimate_messages_tokens(messages) <= self.compact_token_limit:
                return False
        except Exception:
            logger.warning("估算会话 token 失败，跳过压缩。", exc_info=True)
            return False
        keep = self.compact_keep_rounds * 2
        if len(messages) <= keep:
            return False
        old_turns = list(messages[:-keep])
        seqs = self._seq_list()
        old_seqs = seqs[:-keep]
        if any(seq is None for seq in old_seqs):
            # 落盘 seq 对不齐（多半是外部整体换入的历史），不猜 upto，
            # 这次不压，等历史重新对齐后再说。
            return False
        # 第一步：要点先 flush 进长期记忆——必须走 save_turn 入口门
        # （它内部过 intake_gate），绝不直写账本。失败不拦压缩：
        # 要点丢一轮还有原文在 messages 表里，下次压缩会再带上。
        if self.memory_store is not None:
            try:
                self.memory_store.save_turn(
                    [dict(m) for m in old_turns], turn_id=f"compact:{key}"
                )
            except Exception:
                logger.warning("压缩前 flush 长期记忆失败。", exc_info=True)
        # 第二步：生成摘要。返回空就不推进 upto_seq、也不裁历史。
        session = None
        try:
            session = self.conversation_store.get_session(key)
        except Exception:
            logger.warning("读会话记录失败，跳过压缩。", exc_info=True)
            return False
        previous_summary = (session or {}).get("summary") or None
        try:
            new_summary = summarizer(old_turns, previous_summary)
        except Exception:
            logger.warning("会话压缩摘要失败，下一轮再试。", exc_info=True)
            return False
        if not (new_summary or "").strip():
            return False
        try:
            self.conversation_store.update_summary(
                key,
                _truncate_summary(new_summary.strip()),
                upto_seq=old_seqs[-1],
            )
        except Exception:
            logger.warning("写回会话摘要失败。", exc_info=True)
            return False
        del messages[: len(old_turns)]
        del seqs[: len(old_turns)]
        return True

    @property
    def tool_gateway(self):
        """工具网关（懒加载）：第一次用时才建，测试可注入假的。"""
        if self._tool_gateway is None:
            from tools.tool_gateway import ToolGateway

            self._tool_gateway = ToolGateway()
        return self._tool_gateway

    @property
    def task_store(self):
        """任务存储（懒加载）：第一次用时才建，测试可注入假的。"""
        if self._task_store is None:
            from tasks.task_store import TaskStore

            self._task_store = TaskStore()
        return self._task_store

    @property
    def search_service(self):
        """搜索服务：不传时为 None，循环自己建一个带翻译器的；
        测试时传假服务进来。"""
        return self._search_service

    @property
    def transcript_store(self):
        """全文记录存储（懒加载）：第一次用时才建，测试可注入假的。"""
        if self._transcript_store is None:
            self._transcript_store = TranscriptStore()
        return self._transcript_store

    def reset(self):
        """开新对话：先开新的，上一段的总结放后台慢慢做（40 号）。

        以前这里拿着锁同步调模型把整段对话总结一遍，长对话那一下要
        十几秒，期间整个对话都锁着，点“新对话”就卡住。现在锁里只做
        快事：把当前消息快照下来、换一条空记录、清空历史，立刻返回；
        总结在后台线程里跑——调模型那十几秒不拿锁，算好了再拿锁写回
        旧那段记录（按 id 认准，不写串到新对话里），新对话的第一轮
        不用等它；失败只记日志，不拦聊天。
        后台写回时拿同一把锁：摘要存储自己不加锁，调用方必须保证一次
        只有一个地方在调，锁就是这道保证。
        锁里还有一件快事（第 4 批补的）：先 sync() 一下——只记标题、
        更新时间、最近几轮，不调模型，很快。作用是把刚结束那段记进
        列表：没 sync 过的对话（比如只聊了两句就点新对话），旧记录
        还没进列表，后台 flush 按 id 找它就找不到（_find_record 只
        查列表），摘要就丢了。sync 过之后列表里立刻有这段，标题也
        有了，摘要好了后台再补。
        预算不动，只清聊天记录。摘要没启用时就是原来的清空。
        返回 {"closed_id": 刚结束那段对话的 id（没有时是 None）,
              "summarizing": 后台是不是在总结（有话要总结时 True）}，
        页面拿 closed_id 去轮询那段的摘要，好了在顶部显示摘要卡片。
        """
        with self._lock:
            snapshot = [dict(m) for m in self.messages]
            # A4b：开新对话，上一段的轻量任务状态和分类痕迹一并清掉，
            # 别让新对话接上旧任务的“上文”。
            self._task_states.pop(self._active_key, None)
            self._last_turn_kinds.pop(self._active_key, None)
            self._persona_modes.pop(self._active_key, None)
            self._session_tacts.pop(self._active_key, None)
            closed_id = None
            previous_summary = ""
            if self.summary_store is not None and snapshot:
                try:
                    # 第 4 批（40 号补）：先把刚结束那段记进列表（只记标题、
                    # 最近几轮，不调模型），再拿它的 id——顺序不能反：
                    # 全新对话还没 sync 过时 current_id 是 None，先 sync
                    # 才会建记录、有了 id；后台 flush 按这个 id 才能找到它。
                    # 没 sync 过的对话（比如只聊了两句就点新对话），不先
                    # sync，旧记录进不了列表，摘要就丢了。
                    self.summary_store.sync(snapshot)
                except Exception:
                    logger.warning("开新对话时记上一段失败。", exc_info=True)
            if self.summary_store is not None:
                try:
                    closed_id = self.summary_store.current_id
                    record = self.summary_store.current_record() or {}
                    previous_summary = record.get("summary") or ""
                except Exception:
                    closed_id = None
                    previous_summary = ""
            if self.summary_store is not None:
                try:
                    self.summary_store.begin_conversation()
                except Exception:
                    logger.warning("开新对话失败。", exc_info=True)
            if self.summary_store is not None:
                # 新对话有新 id：网页会话键跟着换到新键上（A1），
                # 上一段的历史留在旧键下（落盘里也在），不串。
                try:
                    new_conv_id = self.summary_store.current_id
                except Exception:
                    new_conv_id = None
                if new_conv_id:
                    self._switch_web_key(web_conversation_key(new_conv_id), migrate_state=False)
            self.messages = []
        # 锁外再开后台线程：有话要总结、摘要启用了、总结器配了才总结。
        summarizing = bool(
            snapshot
            and self.summary_store is not None
            and closed_id
            and self.summary_store.summarizer is not None
        )
        if summarizing:
            store = self.summary_store
            lock = self._lock
            summarizer = store.summarizer

            def _flush_old():
                # 调模型总结是纯函数（只读快照 + 旧摘要），不用拿锁；
                # 算好了再拿锁写回去，新对话的第一轮不用等这十几秒。
                try:
                    summary_text = summarizer(list(snapshot), previous_summary or None)
                except Exception:
                    logger.warning("后台总结上一段对话失败。", exc_info=True)
                    return
                try:
                    with lock:
                        store.flush(
                            snapshot, record_id=closed_id, summary_text=summary_text
                        )
                except Exception:
                    logger.warning("后台总结上一段对话失败。", exc_info=True)

            threading.Thread(target=_flush_old, daemon=True).start()
        return {"closed_id": closed_id, "summarizing": summarizing}

    def _flush_summary_locked(self):
        """把当前对话收尾总结（调用方已拿着锁）：失败只记日志，不拦聊天。"""
        if self.summary_store is None:
            return
        try:
            self.summary_store.flush(self.messages)
        except Exception:
            logger.warning("总结当前对话失败。", exc_info=True)

    def flush_summary(self):
        """服务停止时把当前对话收尾总结（带锁的公开版，供 main() 调）。"""
        with self._lock:
            self._flush_summary_locked()

    def list_conversations(self):
        """最近对话列表（给网页左边用）：摘要没启用时返回空列表。"""
        with self._lock:
            if self.summary_store is None:
                return []
            try:
                return self.summary_store.list_conversations()
            except Exception:
                logger.warning("读最近对话列表失败。", exc_info=True)
                return []

    def get_conversation(self, conv_id):
        """按 id 取一条对话记录的完整内容（标题、摘要、最近几轮）。

        40 号：点“新对话”后，上一段的摘要在后台慢慢补，页面拿 reset()
        返回的 closed_id 来这里轮询，摘要好了就能读到、在顶部显示卡片。
        找不到（或摘要没启用）时返回 None。
        """
        with self._lock:
            if self.summary_store is None:
                return None
            try:
                record = self.summary_store.get_conversation(conv_id)
            except Exception:
                logger.warning("读对话记录失败：id=%s。", conv_id, exc_info=True)
                return None
            # 第三轮 #9：记录里的 recent 消息也要脱敏再返回（只改副本，
            # 不改存着的记录）。
            if record is not None and record.get("recent"):
                record = dict(record)
                record["recent"] = _redacted_messages(record["recent"])
            return record

    def open_conversation(self, conv_id):
        """回到一段旧对话：立刻恢复那段的摘要 + 最近几轮，上一段的总结放后台做。

        返回 {"id", "title", "summary", "messages", "transcript_status"}：
        messages 是恢复的最近几轮（原样），页面按它重画
        聊天区，接着聊；找不到时返回 None。
        38 号：有全文记录时恢复全文（不只最近 5 轮）；全文已按保留期
        变摘要时，messages 仍是最近几轮，transcript_status 告诉页面
        “全文已转成摘要”，页面可以提一句。
        摘要没启用时也返回 None（没有可回的对话）。
        2026-11-21 网页测第二轮 #9：以前这里拿着锁同步调模型把当前
        对话总结完（几秒）才加载旧对话，切对话就卡住。改成照 reset()
        的做法：锁里只做快事（记当前对话、恢复目标对话、立刻返回），
        上一段的总结在后台线程里跑，算好了按 id 写回上一段的记录，
        不写串到刚恢复的这段里。点的是当前这段时不用总结。
        """
        with self._lock:
            if self.summary_store is None:
                return None
            # 先把当前对话记进列表（只记标题、不调模型），拿到当前 id——
            # 和 reset() 一样的顺序：没 sync 过的对话先 sync 才有 id，
            # 后台 flush 按 id 才能找到它。
            snapshot = [dict(m) for m in self.messages]
            if snapshot:
                try:
                    self.summary_store.sync(snapshot)
                except Exception:
                    logger.warning("切换对话时记当前对话失败。", exc_info=True)
            prev_id = None
            prev_summary = ""
            try:
                prev_id = self.summary_store.current_id
                prev_record = self.summary_store.current_record() or {}
                prev_summary = prev_record.get("summary") or ""
            except Exception:
                prev_id = None
            try:
                record = self.summary_store.open_conversation(conv_id)
            except Exception:
                logger.warning("回到旧对话失败：id=%s。", conv_id, exc_info=True)
                return None
            if record is None:
                return None
            # 网页会话键切到这段对话的键上（A1）：不迁移原会话的临时分寸/挡位/任务状态。
            self._switch_web_key(web_conversation_key(conv_id), migrate_state=False)
            self.messages = [dict(m) for m in record.get("recent") or []]
            transcript_status = None
            try:
                transcript = self.transcript_store.get(record["id"])
            except Exception:
                logger.warning("读对话全文记录失败。", exc_info=True)
                transcript = None
            if transcript is not None and transcript.get("status") == "full":
                # 38 号：全文还在，恢复全文，不只最近 5 轮。
                self.messages = [dict(m) for m in transcript.get("messages") or []]
            transcript_status = (transcript or {}).get("status")
            result = {
                "id": record["id"],
                "title": record.get("title") or "新对话",
                "summary": record.get("summary") or "",
                "messages": _redacted_messages([dict(m) for m in self.messages]),
                "transcript_status": transcript_status,
            }
        # 锁外再开后台线程：上一段对话的总结慢慢做（照 reset() 的做法）。
        # 只有确实换了一段、上一段有话要总结、总结器配了才总结。
        if (
            prev_id
            and prev_id != conv_id
            and snapshot
            and self.summary_store is not None
            and self.summary_store.summarizer is not None
        ):
            store = self.summary_store
            lock = self._lock
            summarizer = store.summarizer

            def _flush_prev():
                # 调模型总结是纯函数（只读快照 + 旧摘要），不用拿锁；
                # 算好了再拿锁写回去，不卡切换。
                try:
                    summary_text = summarizer(list(snapshot), prev_summary or None)
                except Exception:
                    logger.warning("后台总结上一段对话失败。", exc_info=True)
                    return
                try:
                    with lock:
                        store.flush(
                            snapshot, record_id=prev_id, summary_text=summary_text
                        )
                except Exception:
                    logger.warning("后台总结上一段对话失败。", exc_info=True)

            threading.Thread(target=_flush_prev, daemon=True).start()
        return result

    def current_conversation(self):
        """当前正在聊的对话（41 号：刷新后恢复用）。

        返回 {"id", "title", "summary", "messages", "transcript_status"}：
        messages 是服务端内存里的完整历史；有全文记录时优先用全文
        （摘要压缩裁掉的前面几轮也在里面）。标题/摘要只取正在聊的
        这一条记录，不回落到“最近”列表最新那条。
        没在聊（刚启动、或刚开新对话还没说话）时返回 None，
        页面显示空白欢迎页。
        """
        with self._lock:
            self._active_key = self._web_key
            if not self.messages:
                # 刚启动、刚开新对话还没说话：没什么可恢复的。
                # 注意：只看 messages——摘要文件里那份是上一段对话，
                # 不能当成当前对话恢复。
                return None
            if self.summary_store is None:
                return {
                    "id": None,
                    "title": "新对话",
                    "summary": "",
                    "messages": _redacted_messages([dict(m) for m in self.messages]),
                    "transcript_status": None,
                }
            record = self.summary_store.current_record() or {}
            conv_id = record.get("id") or self.summary_store.current_id
            transcript = None
            if conv_id:
                try:
                    transcript = self.transcript_store.get(conv_id)
                except Exception:
                    logger.warning("读对话全文记录失败。", exc_info=True)
                    transcript = None
            if transcript is not None and transcript.get("status") == "full":
                messages = [dict(m) for m in transcript.get("messages") or []]
            else:
                messages = [dict(m) for m in self.messages]
            return {
                "id": conv_id,
                "title": record.get("title") or "新对话",
                "summary": record.get("summary") or "",
                "messages": _redacted_messages(messages),
                "transcript_status": (transcript or {}).get("status"),
            }

    def current_summary(self):
        """新对话提问时用的摘要（给页面顶部的摘要卡片用，和发给模型的是同一份）。

        reset() 之后正在聊的是空记录，这里会回落到列表最新那条——
        也就是刚结束的“上一段对话”的摘要；没有摘要时返回空串，
        页面不显示卡片。摘要没启用时也返回空串。
        """
        with self._lock:
            if self.summary_store is None:
                return ""
            try:
                return self.summary_store.current_summary() or ""
            except Exception:
                logger.warning("读当前摘要失败。", exc_info=True)
                return ""

    def status(self):
        """给页面状态栏用的：模型状态 + 本月预算使用情况 + 记忆是否启用。

        预算分两账本显示（用户 2026-11-11 定）：工具账本（tool_cost_usd，
        上限 $5）和聊天账本（chat_cost_usd，不设限），同时给人民币换算
        （汇率见 config.USD_CNY_RATE）。老键 monthly_budget_usd /
        total_cost_usd / remaining_usd 保留兼容：remaining_usd 现在是
        工具账本剩下的预算（$5 减工具账本），不是总数剩下的。
        渠道层接了线时（state.channel_service 非 None）多一个
        "channels" 键：每扇门一份健康（缺凭据的门 status 为
        not_configured）；没接线时没有这个键，返回和以前一模一样。
        """
        with self._lock:
            summary = self.tracker.budget_summary_cny()
            result = {
                "model_status": get_model_status(),
                "monthly_budget_usd": MONTHLY_BUDGET_USD,
                "total_cost_usd": round(self.tracker.total_cost_usd, 6),
                "remaining_usd": round(self.tracker.remaining_usd(), 6),
                "tool_cost_usd": round(self.tracker.tool_cost_usd, 6),
                "chat_cost_usd": round(self.tracker.chat_cost_usd, 6),
                "tool_cost_cny": summary["tool_cost_cny"],
                "chat_cost_cny": summary["chat_cost_cny"],
                "tool_budget_cap_cny": summary["tool_budget_cap_cny"],
                "usd_cny_rate": summary["usd_cny_rate"],
                "budget_corrupted": bool(getattr(self.tracker, "corrupted", False)),
                "unknown_cost": bool(self.tracker.unknown_cost),
                "memory_enabled": self.memory_store is not None,
            }
            if self.channel_service is not None:
                result["channels"] = self.channel_service.health()
            return result

    def ask(self, prompt, conversation_key=None, inbound=None):
        """问一句话（入口）：按会话键切好活跃会话再进 _ask_impl。

        网页调用不传键，用网页会话；渠道调用传 conversation_key
        （或直接传 inbound，由它算键 + 抽元数据）——历史、落盘、
        恢复都记在那条键下，问完活跃键切回网页那条，网页路径的
        行为和以前一模一样。
        """
        meta = None
        if inbound is not None:
            if conversation_key is None:
                conversation_key = key_for_inbound(inbound)
            meta = session_meta_for_inbound(inbound)
        with self._lock:
            if conversation_key is None:
                self._active_key = self._web_key
                self._ensure_history_loaded(self._web_key)
                return self._ask_impl(prompt, None)
            previous_key = self._active_key
            self._activate_key(conversation_key, meta=meta)
            try:
                return self._ask_impl(prompt, conversation_key)
            finally:
                self._active_key = previous_key

    def _ask_impl(self, prompt, conversation_key=None):
        """问一句话，返回给页面展示的字典。

        成功时：{"reply": 回答, "model": 模型名, "mode": "real",
                  "cost_usd": 成本, "usage": Token 用量}，
        并把本轮问答追加进历史。
        本轮是聊天纠错（“你记错了……”）时，成功返回里多一个
        "correction" 键：{"status", "memory_id", "old_text",
        "new_text", "candidates", "reason"}（见 Mem0Store.add_turn），
        页面按它展示“改好了 / 请挑一条 / 改失败了”。
        演示模式（无 Key）时：{"reply": 提示, "model": None,
        "mode": "demo", "cost_usd": None, "usage": None}，历史不动。
        调用失败时：直接抛 RuntimeError，调用方转成错误返回，历史不动。
        有 mem0 记忆库时：提问前先语义检索，把相关记忆拼成提示块和问题
        一起发给模型（只改发给模型的那一份，历史里仍记原话）；没搜到
        记忆时原样提问。回答成功后，把本轮及最近的消息存进长期记忆。
        记忆检索或保存出问题时不拦聊天：检索失败就原样提问，保存失败
        不影响已经拿到的回答（add_turn 内部已把异常吞掉）。
        锁顺序：这里先拿 ChatState 的锁，add_turn 内部再拿 mem0 的全局
        写锁；全项目统一这个顺序（先 ChatState 锁，再 mem0 写锁），
        不会死锁。
        """
        with self._lock:
            # 第 0 步地基：计时——搜记忆、调模型、存记忆各花多久都记下来，
            # 26 号“慢在哪”才有数。只量时间、不改行为。
            timer = Timer()
            # 2026-11-19：本轮的 turn_id 在检索之前就生成——强化要按会话记，
            # 检索发生时这轮的编号必须已经有了；“记住”直存、run_question
            # 的检索强化、收尾存记忆都用同一个 id。
            turn_id = uuid.uuid4().hex
            # 纠正闭环·捕获（人格层第 3 件）：先记他对上一轮的不满
            # （如果这句是不满的话），再处理本轮——捕获不拦聊天。
            captured_dissat_cat = self._capture_dissatisfaction_locked(prompt)
            # 25 号：“记住……”先直存（和命令行同一条路），别等下一轮。
            # 直存用 add_memory_text：原文存、记 source="user" 已确认、
            # 自带去重（库里已有就不重复存），不经过提取、不调模型，所以快。
            # 直存放在搜记忆之前：搜的时候就能找到刚存的这条，模型按
            # 【用户确认】直接当事实回，不用再 hedging“仅供参考”。
            # 直存成了，本轮收尾就跳过 add_turn——这条“记住”已经在库里了，
            # 再让提取跑一遍会多存一条推断出来的重复记忆。
            # 直存失败时不跳过：走老路（add_turn 待定区），至少记忆不会丢。
            # （上一轮待定区的提交会因此晚一轮，和命令行“记住”跳过整轮
            # run_question 的做法一致，不丢数据。）
            remember_stored = False
            remember_handled = False
            remember_event = None
            remember_result = None
            if self.memory_store is not None and is_remember_command(prompt):
                content = remember_content(prompt)
                if content:
                    try:
                        import inspect as _inspect

                        try:
                            _am_params = _inspect.signature(
                                self.memory_store.add_memory_text
                            ).parameters
                        except (TypeError, ValueError):
                            _am_params = {}
                        _am_kwargs = {
                            "source": "user",
                            "turn_id": turn_id,
                            "semantic_judge": True,
                        }
                        if "turn_context" in _am_params or any(
                            p.kind is _inspect.Parameter.VAR_KEYWORD
                            for p in _am_params.values()
                        ):
                            _am_kwargs["turn_context"] = {"explicit_remember": True}
                        remember_result = self.memory_store.add_memory_text(
                            content, **_am_kwargs
                        )
                        remember_event = remember_result_event(remember_result)
                        remember_stored = remember_event in ("ADD", "UNCHANGED")
                        remember_handled = True
                    except Exception:
                        logger.warning(
                            "“记住”直存失败，本轮仍按正常流程回答。", exc_info=True
                        )
            # A4（2026-12-06）：先分类、必要时改写，再检索——检索和
            # 路由用改写后的自包含句，历史和存记忆仍用原话（原话在
            # 下面的 original_prompt 和收尾里，一处不改）。
            # “记住……”直存轮不分类不改写（它是指令、不是问答）。
            turn_kind = "new_task"
            effective_prompt = prompt
            task_state = self.task_state()
            if not is_remember_command(prompt):
                try:
                    from tools import followup_rewrite as _fw

                    history_snapshot = list(self.messages)
                    turn_kind = _fw.classify_turn(
                        prompt, history_snapshot, task_state,
                        model_caller=self._followup_caller,
                    )
                    if turn_kind in (_fw.FOLLOWUP_DELTA, _fw.FOLLOWUP_QUESTION):
                        effective_prompt = _fw.rewrite_followup(
                            prompt, history_snapshot, task_state,
                            model_caller=self._followup_caller,
                        )
                except Exception:
                    # 分类/改写出任何问题都不许拦聊天：按新任务、用
                    # 原句继续（模块内部已对模型不可用做了降级，
                    # 这里是最后一道兜底）。
                    logger.warning("追问分类/改写失败，本轮按原句继续。", exc_info=True)
                    turn_kind = "new_task"
                    effective_prompt = prompt
            self._last_turn_kinds[self._active_key] = turn_kind
            # 双挡（人格层第 2 件）+ 分寸场合判断（第一期 T2/T3）：
            # 先按活跃任务状态解耦 followup_delta 判双挡，再生成结构化
            # SceneDecision；分类或场合判断出任何异常都不拦聊天。
            from tools.persona_mode import classify_persona_mode

            prev_mode = self._persona_modes.get(self._active_key)
            has_active_task = bool(
                isinstance(task_state, dict)
                and (task_state.get("last_task") or "").strip()
            )
            turn_mode = classify_persona_mode(
                prompt,
                prev_mode=prev_mode,
                turn_kind=turn_kind,
                has_active_task=has_active_task,
            )
            degraded_codes = []
            scene_decision = None
            try:
                from tools.response_tact import decide_scene

                scene_decision = decide_scene(
                    prompt,
                    history=list(self.messages),
                    task_state=task_state,
                    turn_kind=turn_kind,
                    persona_mode=turn_mode,
                    prev_mode=prev_mode,
                    model_caller=self._followup_caller,
                )
                turn_mode = scene_decision.persona_mode
            except Exception:
                logger.warning("分寸场合判断失败，本轮按双挡继续。", exc_info=True)
                degraded_codes.append("scene_decide_failed")
            self._persona_modes[self._active_key] = turn_mode
            # 分寸第一期 T5：会话级临时分寸当轮立即生效 + 后续轮次按 TTL 衰减。
            try:
                from tools.response_tact import update_session_tact

                active_session_tact, next_session_tact = update_session_tact(
                    self._session_tacts.get(self._active_key),
                    scene_decision,
                )
                if next_session_tact:
                    self._session_tacts[self._active_key] = next_session_tact
                else:
                    self._session_tacts.pop(self._active_key, None)
            except Exception:
                logger.warning("会话临时分寸更新失败，沿用现状。", exc_info=True)
                active_session_tact = self.session_tact()
            logger.info(
                "turn_class | kind=%s conv=%s rewritten=%s",
                turn_kind, self._active_key, effective_prompt != prompt,
            )
            # 提问前检索记忆：有结果就拼提示块，没结果就什么都不拼。
            # A5a（2026-12-06）：走全项目唯一的 retrieve_memory_context
            # （search 一次 + 相关性门 + note_context 一次），
            # run_question 靠下面传的 memory_retrieved=True 跳过，
            # 不再搜第二遍。分寸第一期 T3：纯陪聊收紧相关性阈值，
            # 并把同一次检索的 ID+分数带到透视单。
            model_prompt = effective_prompt
            recalled_trace = []
            if self.memory_store is not None:
                from main import (
                    CHAT_MEMORY_RELEVANCE_MIN_SCORE,
                    MEMORY_RELEVANCE_MIN_SCORE,
                )

                _min_score = (
                    CHAT_MEMORY_RELEVANCE_MIN_SCORE
                    if (
                        scene_decision is not None
                        and scene_decision.scene == "chat"
                        and scene_decision.persona_mode == "chat"
                    )
                    else MEMORY_RELEVANCE_MIN_SCORE
                )
                with timer.measure("memory_search_ms"):
                    memories = retrieve_memory_context(
                        self.memory_store,
                        effective_prompt,
                        turn_id=turn_id,
                        min_score=_min_score,
                        trace_out=recalled_trace,
                        speech_text=prompt,
                    )
                block = _memory_block(memories)
                if block:
                    model_prompt = block + "\n\n" + effective_prompt
            if turn_kind == "followup_delta":
                # A4b：增量调整时把上一任务状态带进提示，主模型按
                # 增量处理、别当新任务（状态块拼在最前面，和摘要块
                # 同一层级）。
                from tools.followup_rewrite import task_state_block

                state_block = task_state_block(task_state)
                if state_block:
                    model_prompt = state_block + "\n\n" + model_prompt
            if conversation_key is not None:
                # 渠道会话自己的摘要（A1/A2）：恢复时拼进提示，和网页
                # 摘要一个位置；网页那份摘要不许串进渠道会话（下面
                # run_question 也因此不传 summary_store）。
                session_block = self._session_summary_block(conversation_key)
                if session_block:
                    model_prompt = session_block + "\n\n" + model_prompt
            if remember_handled:
                # 第四轮 #8 + 返修 R2：仅 ADD/UNCHANGED 回“记下了”；
                # SENSITIVE/DROPPED/HELD/PENDING/STALE/ASK/空均如实短回执，
                # 敏感回执不复述原文，且本轮不再调模型、收尾跳过 save_turn。
                if remember_stored:
                    content = remember_content(prompt)
                    receipt = f"记下了：{content}。"
                    event_date = resolve_event_date(content)
                    if event_date:
                        try:
                            d = date.fromisoformat(event_date)
                            weekday = "一二三四五六日"[d.weekday()]
                            receipt = (
                                f"记下了：{content}（{d.month}月{d.day}日，周{weekday}）。"
                            )
                        except ValueError:
                            pass
                    receipt_model = "程序直存"
                else:
                    receipt = format_remember_not_stored_receipt(
                        remember_event, remember_result
                    )
                    receipt_model = "程序拦截"
                return self._finish_turn_locked(
                    prompt,
                    receipt,
                    receipt_model,
                    0.0,
                    None,
                    timer=timer,
                    skip_memory_save=True,
                    turn_id=turn_id,
                )
            # 45 号：记忆工具要用的记忆库绑到当前上下文（循环里调
            # 记忆工具时能读到；没启用记忆库时等于没绑，工具会报
            # “记忆库没启用”。出块就恢复，不串到别的请求。）
            from tools.memory_tool import bound_memory_store

            with bound_memory_store(self.memory_store):
                outcome = run_question(
                    model_prompt,
                    budget_tracker=self.tracker,
                    messages=self.messages,
                    memory_store=self.memory_store,
                    # 渠道会话不传摘要库：那是网页会话的摘要，串进来
                    # 就成了两套真相；渠道摘要已在上面按会话键拼好。
                    summary_store=(
                        None if conversation_key is not None
                        else self.summary_store
                    ),
                    tool_gateway=self.tool_gateway,
                    task_store=self.task_store,
                    search_service=self.search_service,
                    original_prompt=prompt,
                    turn_id=turn_id,
                    # A5a：本轮记忆已在上面检索过并拼进 model_prompt，
                    # run_question 不许再搜第二遍（没记忆库时它那边
                    # 本来也不搜，传 True 无副作用）。
                    memory_retrieved=True,
                    # A4：路由按改写后的自包含句分难易；没改写时
                    # 传 None，run_question 按原话路由（老行为）。
                    route_text=(
                        effective_prompt if effective_prompt != prompt else None
                    ),
                    # 按事确认（2026-12-06）：这里只传当前对话 id 作
                    # 隔离键——循环会把它绑到本轮任务上（＋task_id），
                    # 批准只顶这一轮，这轮内同事项步骤不再逐步弹确认
                    # 卡，轮结束即失效（见 tools/matter_approval.py）。
                    # 拿不到对话 id 时传 None，网关退回按任务兜底。
                    # 渠道会话（A1）用自己的会话键当隔离键。
                    matter_scope=(
                        f"conv:{conversation_key}"
                        if conversation_key is not None
                        else (
                            f"conv:{self.summary_store.current_id}"
                            if self.summary_store is not None
                            and getattr(self.summary_store, "current_id", None)
                            else None
                        )
                    ),
                    # A6b：渠道名顺着会话键传下去——系统提示里第 14
                    # 条（逐步报进度）只在网页（channel=None）生效。
                    channel=(
                        conversation_key.split(":", 1)[0]
                        if conversation_key
                        else None
                    ),
                    # 人格层第 2 件：本轮挡位（上面刚判好的）。
                    persona_mode=turn_mode,
                    # 分寸第一期 T3：透传场合决策与会话临时分寸。
                    scene_decision=scene_decision,
                    session_tact=active_session_tact,
                )
            # 双挡收尾：本轮真动了工具（停在确认卡上、或用过
            # 搜索），下一轮起按干活挡接（方案：开始调工具就进
            # 干活挡）；没动工具就保持上面判好的挡位。
            if outcome["mode"] == "waiting_approval" or outcome.get("searches"):
                self._persona_modes[self._active_key] = "work"
            # run_question 里量的时间（调模型、读摘要）并进本轮的计时。
            for _name, _ms in (outcome.get("timings") or {}).items():
                timer.record(_name, _ms)
            if outcome["mode"] == "demo":
                return {
                    "reply": outcome["message"],
                    "model": None,
                    "mode": "demo",
                    "cost_usd": None,
                    "usage": None,
                    "timings_ms": timer.as_dict(),
                }
            if outcome["mode"] == "waiting_approval":
                # 工具循环停在确认卡上：本轮还没答完，历史、摘要、记忆
                # 都不动；任务已经存盘了，页面按 needs_approval 显示确认卡，
                # 用户 点了之后走 /api/chat/confirm 恢复。
                # 记下这轮在历史里的位置：恢复时回答插回这里，不追加在
                # 后来新消息的后面。本轮还没写进历史，位置就是现在历史
                # 的长度。记失败也不拦卡（恢复时按旧做法追加到末尾）。
                approval = outcome["approval"] or {}
                waiting_task = outcome["task"] or {}
                if waiting_task.get("task_id"):
                    try:
                        waiting_task["history_index"] = len(self.messages)
                        # 2026-11-19：本轮的编号也存进任务里——确认恢复后
                        # 收尾存记忆还用这个 id，强化记的“这轮用过”和存
                        # 进去的那轮是同一轮。
                        waiting_task["turn_id"] = turn_id
                        self.task_store.save(waiting_task)
                    except Exception:
                        logger.warning("等确认任务的插入位置没记下来。", exc_info=True)
                # 第 0 步留的小缺口：停在确认卡上那轮的计时也要进服务端日志
                # （以前只进返回、不进日志，慢在哪查不到）。
                logger.info(
                    "timing | web round total=%.1fms %s",
                    timer.total_ms(),
                    timer.as_dict(),
                )
                return {
                    "reply": "",
                    "model": None,
                    "mode": "waiting_approval",
                    "cost_usd": outcome.get("cost_usd"),
                    "usage": None,
                    "timings_ms": timer.as_dict(),
                    "needs_approval": {
                        "task_id": waiting_task.get("task_id"),
                        "run_id": waiting_task.get("run_id"),
                        "approval_id": approval.get("approval_id"),
                        "tool": approval.get("tool"),
                        "args": _clean_approval_args(approval.get("args")),
                        "summary": _human_approval_summary(
                            approval.get("tool"), approval.get("args")
                        ),
                        "risk_level": approval.get("risk_level"),
                        "expires_at": approval.get("expires_at"),
                    },
                }
            result = outcome["result"]
            # A4b：这轮答成了，更新本会话的轻量任务状态（下一轮的
            # 分类和增量处理靠它接上文）。
            self._update_task_state_locked(prompt, turn_kind, outcome)
            trace_ctx = {
                "turn_kind": turn_kind,
                "persona_mode": self._persona_modes.get(self._active_key) or turn_mode,
                "scene_decision": scene_decision,
                "recalled_memories": recalled_trace,
                "provider": (outcome.get("route") or {}).get("provider"),
                "correction_captured": bool(captured_dissat_cat),
                "session_tact": active_session_tact,
                "tools_used": outcome.get("tools_used") or [],
                "tool_memory_actions": outcome.get("tool_memory_actions") or [],
                "degraded_codes": degraded_codes,
            }
            return self._finish_turn_locked(
                prompt,
                result["text"],
                result["model"],
                result.get("cost_usd"),
                result.get("usage"),
                timer=timer,
                # 25 号：“记住”直存成了就跳过 add_turn，别重复存一条推断版。
                skip_memory_save=remember_stored,
                # 48 号：本轮调过的搜索记录，页面显示在回答下面。
                searches=outcome.get("searches"),
                turn_id=turn_id,
                trace_ctx=trace_ctx,
            )

    def _finish_turn_locked(self, prompt, reply_text, model_name, cost_usd, usage,
                            insert_at=None, timer=None, skip_memory_save=False,
                            searches=None, turn_id=None, trace_ctx=None):
        """一轮问答答完了的收尾（调用方已拿着锁）：把本轮问答写进历史、
        更新对话摘要、存进长期记忆。返回给页面展示的字典。
        ask() 和 resolve_approval() 共用这一段，保证确认恢复后的那轮
        和普通那轮收尾一模一样：只存 用户 的原话 + 最后的回答，
        工具中间结果不进历史、不进记忆。
        参数 insert_at：恢复的那轮在历史里的插入位置（ask() 等确认时
        记下的 history_index）。不传时追加在末尾；传了时插回这个位置，
        不追加在后来新消息的后面——等确认时新发的消息不受影响、顺序不乱。
        位置不是数时按追加处理；位置超过当前长度时钳制到末尾。
        参数 timer：第 0 步地基用的计时器（ask() 传进来的那只，里面已记了
        搜记忆、调模型的时间）；不传时这里自己 new 一只，只量收尾这两截。
        参数 skip_memory_save：25 号——本轮是“记住……”且已经直存进库时
        传 True，收尾跳过 add_turn（这条已经在库里了，再提取会重复存）。
        直存失败时不跳过，走老路。
        参数 turn_id：本轮的 id（2026-11-19）——ask() 在检索之前就生成、
        一路传下来；收尾存记忆用这个 id，和强化记的“这轮用过”是同一轮。
        不传时 save_turn 里现生成一个（老路子）。
        """
        if timer is None:
            timer = Timer()
        user_msg = {"role": "user", "content": prompt}
        assistant_msg = {
            "role": "assistant",
            "content": reply_text,
            "model": model_name,
            "cost_usd": cost_usd,
        }
        if isinstance(insert_at, bool) or not isinstance(insert_at, int):
            insert_at = None
        # 本轮两条消息在历史里的位置（落盘 seq 对齐用）：先占位 None，
        # 摘要压缩裁剪后按 removed 修正，本轮落盘时再填真实 seq。
        seq_list = self._seq_list()
        if insert_at is None:
            new_positions = [len(self.messages), len(self.messages) + 1]
            self.messages.append(user_msg)
            self.messages.append(assistant_msg)
            seq_list.extend([None, None])
        else:
            insert_pos = max(0, min(insert_at, len(self.messages)))
            new_positions = [insert_pos, insert_pos + 1]
            self.messages[insert_pos:insert_pos] = [user_msg, assistant_msg]
            seq_list[insert_pos:insert_pos] = [None, None]
        # 对话摘要：历史超上限就总结压缩一次，再把本轮记进最近对话列表；
        # 失败只记日志、不拦聊天。压缩从前面裁掉消息后，等确认的任务记着
        # 的插入位置也要跟着往前挪，不然恢复时插错地方。
        # A1（2026-12-06）：摘要库是网页会话专属的——渠道会话不许再把
        # 自己的轮次 sync 进网页的最近对话记录，渠道走会话存储那套。
        if self.summary_store is not None and self._is_web_active():
            before_len = len(self.messages)
            try:
                with timer.measure("summary_save_ms"):
                    self.summary_store.maybe_compact(self.messages)
                    self.summary_store.sync(self.messages)
            except Exception:
                logger.warning("对话摘要更新失败。", exc_info=True)
            removed = before_len - len(self.messages)
            if removed > 0:
                self._shift_waiting_history_index(removed)
                new_positions = [pos - removed for pos in new_positions]
                # 会话存储那边同步一份摘要 + upto_seq（同一份真相的
                # 两个落点）：被裁掉的最老 removed 条已经进了摘要，
                # upto_seq 就是它们里最后一条的 seq；seq 对不齐
                # （有 None）时不猜、不写。
                trimmed_seqs = seq_list[:removed]
                if (
                    self.conversation_store is not None
                    and trimmed_seqs
                    and all(seq is not None for seq in trimmed_seqs)
                ):
                    try:
                        record = self.summary_store.current_record() or {}
                        summary_text = record.get("summary") or ""
                        if summary_text:
                            self.conversation_store.update_summary(
                                self._active_key,
                                summary_text,
                                upto_seq=trimmed_seqs[-1],
                            )
                    except Exception:
                        logger.warning("同步会话摘要到会话存储失败。", exc_info=True)
                del seq_list[:removed]
            # sync 建好记录后网页会话键对齐到正式 conversation id。
            self._sync_web_key_from_summary()
        # 回答成功后存记忆：只带本轮及最近的消息（含刚追加的新问答）。
        # 聊天纠错（“你记错了”接线）：add_turn 里已经改好/问好了，
        # 这里只把纠错结果放进返回里（"correction" 键），供页面展示：
        # 改好了（updated）、已经记对了（unchanged）、分不清改哪条
        # （ambiguous，带候选列表、等 用户 下一句挑）、改失败了
        # （failed，原记忆没动）、没找到旧记忆（not_found，新说法
        # 已当新记忆存下）。没纠错时不加这个键，原来的五个键不动。
        # 先存记忆、再写全文记录：纠正执行完要改回复措辞时，全文记录里
        # 拿到的就是改好后的回复，和历史、页面一致。
        correction = None
        questions = None
        saved = None
        if self.memory_store is not None and not skip_memory_save:
            recent = self.messages[-_MEMORY_SAVE_HISTORY_MAX:]
            if insert_at is not None and not any(
                msg is user_msg for msg in recent
            ):
                # 恢复的那轮插在中间、又被后面的轮次挤出最近 6 条时，
                # 把它放进要存记忆的窗口最前面（它比窗口里的消息更早，
                # 顺序仍是时间顺序），别让它丢了记忆。
                recent = [user_msg, assistant_msg] + self.messages[
                    -(_MEMORY_SAVE_HISTORY_MAX - 2):
                ]
            with timer.measure("memory_save_ms"):
                # 26 号：后台存记忆——先回答、后台再存；纠错/撤回的轮次
                # 在 save_turn 里自动走同步（结果要立刻回给页面展示）。
                # 分寸第一期 T4：透传结构化 turn_context 给记忆门卫（旧假库兼容）。
                import inspect as _inspect

                _sd = (trace_ctx or {}).get("scene_decision") if isinstance(trace_ctx, dict) else None
                _turn_ctx = (
                    {
                        "scene": _sd.scene,
                        "turn_kind": _sd.turn_kind,
                        "correction_kind": _sd.correction_kind,
                        "wants_shorter": _sd.wants_shorter,
                    }
                    if _sd is not None
                    else None
                )
                try:
                    _st_params = _inspect.signature(
                        self.memory_store.save_turn
                    ).parameters
                except (TypeError, ValueError):
                    _st_params = {}
                _st_accepts_ctx = "turn_context" in _st_params or any(
                    p.kind is _inspect.Parameter.VAR_KEYWORD
                    for p in _st_params.values()
                )
                if _st_accepts_ctx and _turn_ctx is not None:
                    saved = self.memory_store.save_turn(
                        recent, turn_id=turn_id, turn_context=_turn_ctx
                    )
                else:
                    saved = self.memory_store.save_turn(recent, turn_id=turn_id)
            if isinstance(saved, dict):
                correction = saved.get("correction")
                questions = saved.get("questions")
        # 2026-11-23 model fix #3（措辞）：纠正已经执行完了，回复就直接
        # 说“已经改好了”，不提确认、不事后反问“要不要改”——模型回答是
        # 存记忆之前生成的，不知道纠正已经改好了，才会说“等你确认后…”
        # /“要不要我把……改成……？”这种过时的话。覆盖掉它（历史里的助手
        # 回复、全文记录、返回都用改好后的这句，保持一致）。
        from memory.speech_act import analyze_speech_act as _analyze_speech
        _user_text = (user_msg or {}).get("content") or ""
        reply_override = (
            None if _analyze_speech(_user_text).has_question
            else _correction_reply_text(correction)
        )
        if reply_override is None and isinstance(saved, dict):
            # 无纠正词的新陈述存成了新行、同槽旧行还在时（E 组 T1 那种），
            # 也只认记下了，不反问“要不要改”。
            reply_override = _slot_conflict_reply_text(
                self.memory_store, saved.get("stored"), user_text=_user_text
            )
        if reply_override is not None:
            reply_text = reply_override
            assistant_msg["content"] = reply_override
        # A1（2026-12-06）：本轮落盘——问答都答完了才写（已完成轮次
        # 进程被杀也不丢），按当前会话键写进 conversation_store，
        # 回复措辞以改好后的为准（assistant_msg 已被 override 更新）。
        # 落盘失败只记日志、不拦聊天（内存历史还在，本轮回答照常返回）。
        if self.conversation_store is not None:
            try:
                new_seqs = self.conversation_store.append_messages(
                    self._active_key,
                    [user_msg, assistant_msg],
                    meta=self._key_meta.get(self._active_key),
                )
                for pos, seq in zip(new_positions, new_seqs):
                    if 0 <= pos < len(seq_list):
                        seq_list[pos] = seq
            except Exception:
                logger.warning("本轮对话落盘失败。", exc_info=True)
            # A2：会话级压缩（渠道会话走这里；网页有摘要库时它内部
            # 会跳过，网页没摘要库时也靠它兜底）。
            try:
                self._maybe_compact_session_locked()
            except Exception:
                logger.warning("会话压缩失败。", exc_info=True)
        # 38 号：全文存盘——本轮两条新消息追加进这场对话的全文记录。
        # 只追加新消息（恢复回来的旧消息不经过这里，不重复写）；
        # 摘要压缩裁掉历史前面时不影响这里，全文已经在文件里了。
        # 恢复的那轮插在历史中间时（insert_at 给了），按后面那条消息
        # 的指纹定位、插回原来的位置，不排到最后。
        # 全文存不下来不拦聊天（失败只记日志），摘要和记忆不受影响。
        # A1：全文记录同样是网页会话专属的，渠道轮次不许写进去。
        if self.summary_store is not None and self._is_web_active():
            try:
                conv_id = self.summary_store.current_id
                if conv_id:
                    insert_before = None
                    if insert_at is not None:
                        following = self.messages[insert_at + 2 : insert_at + 3]
                        if following:
                            insert_before = message_fingerprint(following[0])
                    title = "新对话"
                    try:
                        record = self.summary_store.current_record() or {}
                        title = record.get("title") or "新对话"
                    except Exception:
                        pass
                    self.transcript_store.append(
                        conv_id,
                        title,
                        [user_msg, assistant_msg],
                        insert_before_fingerprint=insert_before,
                    )
            except Exception:
                logger.warning("对话全文存盘失败。", exc_info=True)
        response = {
            "reply": reply_text,
            "model": model_name,
            "mode": "real",
            "cost_usd": cost_usd,
            "usage": usage,
            # 第 0 步地基：本轮各截耗时（毫秒），搜记忆、调模型、存记忆各花多久都在里面。
            "timings_ms": timer.as_dict(),
        }
        # 48 号：本轮调过的搜索记录（查询词 + 实际发出的词），页面显示在
        # 回答下面；没搜过时不加这个键，原来的返回形状不动。
        if searches:
            response["searches"] = searches
        if correction is not None:
            response["correction"] = correction
        # Phase 2 #4：本轮拿不准的问题（带原文、给选项、说原因），
        # 没问题时不加这个键，原来的返回形状不动。
        if questions:
            response["questions"] = questions
        # 分寸第一期 T1/T3：旁路透视单落盘（只记骨架+ID，绝不进返回体、失败不抛）。
        try:
            from tools.turn_trace import (
                append_turn_trace,
                build_memory_actions_from_receipt,
                hash_session_key,
            )

            ctx = trace_ctx if isinstance(trace_ctx, dict) else {}
            sd = ctx.get("scene_decision")
            st = ctx.get("session_tact") if isinstance(ctx.get("session_tact"), dict) else {}
            tact_codes = []
            if st.get("prefer_short"):
                tact_codes.append("prefer_short")
            if st.get("no_repeat_confirm"):
                tact_codes.append("no_repeat_confirm")
            active_key = self._active_key or ""
            ch = active_key.split(":", 1)[0] if ":" in active_key else "web"
            append_turn_trace(
                {
                    "turn_id": turn_id,
                    "channel": ch,
                    "session_key_hash": hash_session_key(active_key),
                    "turn_kind": ctx.get("turn_kind"),
                    "persona_mode": ctx.get("persona_mode") or self._persona_modes.get(active_key),
                    "scene": getattr(sd, "scene", None),
                    "scene_confidence": getattr(sd, "confidence", None),
                    "scene_reasons": list(getattr(sd, "reasons", ()) or ()),
                    "recalled_memories": ctx.get("recalled_memories") or [],
                    "provider": ctx.get("provider"),
                    "model": model_name,
                    "memory_actions": (
                        list(ctx.get("tool_memory_actions") or [])
                        + build_memory_actions_from_receipt(saved)
                    ),
                    "correction_kind": getattr(sd, "correction_kind", None),
                    "correction_category": getattr(sd, "correction_category", None),
                    "correction_captured": bool(ctx.get("correction_captured")),
                    "session_tact_codes": tact_codes,
                    "reply_len": len(reply_text or ""),
                    "tools_used": ctx.get("tools_used") or [],
                    "cost_usd": cost_usd,
                    "duration_ms": timer.total_ms() if timer is not None else None,
                    "degraded_codes": list(ctx.get("degraded_codes") or []),
                },
                path=self._trace_path,
            )
        except Exception:
            logger.warning("透视单旁路记录失败，不影响回复。", exc_info=True)
        logger.info(
            "timing | web round total=%.1fms %s",
            timer.total_ms(),
            timer.as_dict(),
        )
        return response

    def _shift_waiting_history_index(self, removed):
        """摘要压缩从历史前面裁掉 removed 条消息后，等确认的任务记着的
        插入位置（history_index）跟着往前挪同样条数，不然恢复时插错地方。
        失败只记日志、不拦聊天——挪不成就按旧位置钳制到末尾，最多是
        以前那个“追加在新消息后面”的样子，不会丢消息、不会崩。"""
        if removed <= 0:
            return
        try:
            for task in self.task_store.list_waiting():
                index = task.get("history_index")
                if isinstance(index, int) and not isinstance(index, bool):
                    task["history_index"] = max(0, index - removed)
                    self.task_store.save(task)
        except Exception:
            logger.warning("等确认任务的插入位置没挪成。", exc_info=True)

    def list_pending_approvals(self):
        """所有等确认的任务（给页面刷新时用）：每条带 task_id、原话 goal
        和确认记录（approval_id、工具名、参数、风险、过期时间）。
        已经过期的卡不列出来：10 分钟没点的卡点了也没用（网关的
        resolve_approval 里过期检查会拦），列出来只会让人再点一次、
        再看一次“已过期”。过期判断和网关用同一个 approval_expired，
        不各写一套。
        读失败时返回空列表，页面显示“没有等确认的”，不拦聊天。"""
        from tasks.task_store import approval_expired  # noqa: E402

        with self._lock:
            try:
                tasks = self.task_store.list_waiting()
            except Exception:
                logger.warning("读等确认的任务失败。", exc_info=True)
                return []
            waiting = []
            for task in tasks:
                approval = task.get("approval") or {}
                try:
                    expired = approval_expired(approval)
                except (KeyError, TypeError, ValueError):
                    # 确认记录里没有能用的过期时间：宁可列出来让人看到、
                    # 点了再由网关判，也不在列表里悄悄藏掉一张卡。
                    expired = False
                if expired:
                    continue
                waiting.append(
                    {
                        "task_id": task.get("task_id"),
                        "goal": task.get("goal") or "",
                        "approval": {
                            "approval_id": approval.get("approval_id"),
                            "tool": approval.get("tool"),
                            "args": _clean_approval_args(approval.get("args")),
                            "summary": _human_approval_summary(
                                approval.get("tool"), approval.get("args")
                            ),
                            "risk_level": approval.get("risk_level"),
                            "expires_at": approval.get("expires_at"),
                            "task_id": approval.get("task_id") or task.get("task_id"),
                            "run_id": approval.get("run_id") or task.get("run_id"),
                        },
                    }
                )
            return waiting

    def resolve_approval(self, task_id, approval_id, decision,
                         conversation_key=None):
        """resolve_approval 入口：渠道调用传 conversation_key 时，
        先把活跃会话切到那条键再恢复（A3，2026-12-06）——恢复那轮
        的历史/收尾必须落在原会话里，不能串进网页会话；网页调用
        不传键，行为和以前一模一样。"""
        if conversation_key is None:
            return self._resolve_approval_impl(task_id, approval_id, decision)
        with self._lock:
            previous_key = self._active_key
            self._activate_key(conversation_key)
            try:
                return self._resolve_approval_impl(
                    task_id, approval_id, decision
                )
            finally:
                self._active_key = previous_key

    def _channel_name_locked(self):
        """当前活跃会话的渠道名（网页会话返回 None）。

        系统提示的渠道差异（A6b：第 14 条逐步报进度只限网页）
        靠它往下传：键的第一段就是渠道名（qq:dm:... / webhook:...），
        网页键（web:...）一律算 None。
        """
        if self._is_web_active():
            return None
        return self._active_key.split(":", 1)[0] or None

    def _resolve_approval_impl(self, task_id, approval_id, decision):
        """处理 用户 对一张确认卡的决定（确认执行 / 取消），再把停住的那轮跑完。

        参数 decision："confirm"（确认执行）或 "cancel"（取消）。
        先让网关处理确认（原子抢占 + 只执行存着的参数，见
        tools/tool_gateway.py 的 resolve_approval），再调 run_question
        恢复循环跑完：确认了就把工具结果喂回去接着跑，取消了就告诉模型
        “用户没同意”再接着跑。跑完后的收尾和 ask() 一模一样
        （写历史、更新摘要、存记忆，只存原话 + 最后回答）。
        返回：跑完了时和 ask() 成功时一样的字典（多一个 "ok": True）；
        确认被拒绝时（已经处理过、超时、参数被改过）返回
        {"ok": False, "reason": 原因}，调用方按 409 回给页面；
        恢复后又停在下一张确认卡上时返回 waiting_approval 字典
        （多一个 "ok": True），页面再显示下一张卡。
        调用失败时（模型调用报错）直接抛 RuntimeError，调用方转成错误返回。
        恢复的那轮插回它原来那轮的位置（任务里记的 history_index），
        不追加在等确认时新发的消息后面；新消息本身不受影响、顺序不乱。
        任务里没记位置时（老任务、命令行恢复）按旧做法追加到末尾。
        """
        with self._lock:
            task = self.task_store.load(task_id)
            if task is None:
                # task_id 对不上时再按 approval_id 找一次（页面可能拿的是旧卡）。
                task = self.task_store.find_by_approval(approval_id)
                if task is None:
                    return {"ok": False, "reason": f"找不到任务：{task_id}。"}
                task_id = task["task_id"]
            # 2026-11-19：等确认那轮的编号存在任务里（ask() 存的）——恢复后
            # 收尾存记忆还用这个 id；老任务没存时 run_question 里现生成一个。
            turn_id = task.get("turn_id")
            # 45 号：记忆工具要用的记忆库绑到当前上下文——确认后执行
            # 删/改记忆时，网关在这里直接调工具函数，得能读到库；
            # 下面恢复循环时模型可能再调记忆工具，也得绑着。
            from tools.memory_tool import bound_memory_store

            with bound_memory_store(self.memory_store):
                resolved = self.tool_gateway.resolve_approval(
                    self.task_store, task_id, approval_id, decision
                )
            if resolved["decision"] == "rejected":
                return {"ok": False, "reason": resolved["reason"]}
            goal = (resolved.get("task") or {}).get("goal") or task.get("goal") or ""
            if resolved["decision"] == "cancelled":
                with bound_memory_store(self.memory_store):
                    outcome = run_question(
                        goal,
                        budget_tracker=self.tracker,
                        messages=self.messages,
                        memory_store=self.memory_store,
                        summary_store=self.summary_store,
                        tool_gateway=self.tool_gateway,
                        task_store=self.task_store,
                        search_service=self.search_service,
                        resume_task=resolved["task"],
                        user_declined=True,
                        original_prompt=goal,
                        turn_id=turn_id,
                        channel=self._channel_name_locked(),
                    )
            else:  # 确认执行了
                with bound_memory_store(self.memory_store):
                    outcome = run_question(
                        goal,
                        budget_tracker=self.tracker,
                        messages=self.messages,
                        memory_store=self.memory_store,
                        summary_store=self.summary_store,
                        tool_gateway=self.tool_gateway,
                        task_store=self.task_store,
                        search_service=self.search_service,
                        resume_task=resolved["task"],
                        pending_tool_result=resolved["result"],
                        original_prompt=goal,
                        turn_id=turn_id,
                        channel=self._channel_name_locked(),
                    )
            # 第 0 步地基：恢复这轮调模型的时间并进计时，再传给收尾一起记；
            # 停在下一张确认卡上时也记一条日志（第 0 步留的小缺口）。
            _timer = Timer()
            for _name, _ms in (outcome.get("timings") or {}).items():
                _timer.record(_name, _ms)
            if outcome["mode"] == "waiting_approval":
                # 恢复后又停在下一张确认卡上：同样不写历史，等下一张卡。
                # 位置沿用原来那轮记下的（还是同一轮，没写进历史，位置不变）；
                # 只有老任务没记位置时，才按现在历史的长度记一个。
                approval = outcome["approval"] or {}
                next_task = outcome["task"] or {}
                if next_task.get("task_id") and next_task.get("history_index") is None:
                    try:
                        next_task["history_index"] = len(self.messages)
                        if turn_id:
                            next_task["turn_id"] = turn_id
                        self.task_store.save(next_task)
                    except Exception:
                        logger.warning("等确认任务的插入位置没记下来。", exc_info=True)
                logger.info(
                    "timing | web round total=%.1fms %s",
                    _timer.total_ms(),
                    _timer.as_dict(),
                )
                return {
                    "ok": True,
                    "reply": "",
                    "model": None,
                    "mode": "waiting_approval",
                    "cost_usd": outcome.get("cost_usd"),
                    "usage": None,
                    "needs_approval": {
                        "task_id": next_task.get("task_id"),
                        "run_id": next_task.get("run_id"),
                        "approval_id": approval.get("approval_id"),
                        "tool": approval.get("tool"),
                        "args": _clean_approval_args(approval.get("args")),
                        "summary": _human_approval_summary(
                            approval.get("tool"), approval.get("args")
                        ),
                        "risk_level": approval.get("risk_level"),
                        "expires_at": approval.get("expires_at"),
                    },
                }
            if outcome["mode"] == "demo":
                return {"ok": False, "reason": "恢复任务时没有可用的模型 Key。"}
            result = outcome["result"]
            response = self._finish_turn_locked(
                goal,
                result["text"],
                result["model"],
                result.get("cost_usd"),
                result.get("usage"),
                insert_at=task.get("history_index"),
                timer=_timer,
                # 48 号：确认恢复的那轮调过的搜索记录（任务里攒的，确认前
                # 调过的也在里面），页面显示在回答下面。
                searches=outcome.get("searches"),
                turn_id=turn_id,
            )
            response["ok"] = True
            return response

    # ---------- 任务状态机（12 号） ----------
    # 任务状态是显式的（CREATED / RUNNING / PAUSED / WAITING_APPROVAL /
    # COMPLETED / FAILED / UNKNOWN / CANCELLED / EXPIRED，见
    # tasks/task_store.py）；重启后不再盲目恢复一个 RUNNING 的任务，
    # 先判断状态再决定。进度和没交代的任务都在这里管。

    def active_tasks(self):
        """正在跑的任务 + 进度（12 号：前端轮询进度用）。

        注意：故意不拿 ChatState 的锁——ask() 问答全程都拿着那把锁，
        拿了锁再读就永远读不到进行中的进度；任务存储自己有锁，
        直接读它，读到的是循环每次存盘时的最新进度。
        读失败时返回空列表，页面保持“正在想…”，不拦聊天。
        """
        try:
            tasks = self.task_store.list_by_status("RUNNING")
        except Exception:
            logger.warning("读正在跑的任务失败。", exc_info=True)
            return []
        return [
            {
                "task_id": task.get("task_id"),
                "goal": task.get("goal") or "",
                "status": task.get("status"),
                "progress": task.get("progress") or {},
            }
            for task in tasks
        ]

    def list_unresolved_tasks(self):
        """没交代的任务（12 号：UNKNOWN + PAUSED），给页面上
        “恢复卡住的任务”入口用。每条带 task_id、原话 goal、状态、
        原因、创建时间。只读，不改状态。
        每条还带 tool_calls 摘要（工具名 + 状态，不带参数）：
        GPT 第一轮审查 P1 第 4 条——光说任务“结果未知”不够，
        用户 得看得出是哪条调用卡住了：executing / timeout 是
        “执行过了、结果未知，绝不重跑”；ok / failed 是“执行完了、
        结果已保存”；waiting_approval 是“还没执行，等确认”。"""
        with self._lock:
            try:
                tasks = self.task_store.list_unresolved()
            except Exception:
                logger.warning("读没交代的任务失败。", exc_info=True)
                return []
            return [
                {
                    "task_id": task.get("task_id"),
                    "goal": task.get("goal") or "",
                    "status": task.get("status"),
                    "reason": task.get("reconciled_reason") or "",
                    "created_at": task.get("created_at"),
                    "updated_at": task.get("updated_at"),
                    "tool_calls": [
                        {
                            "tool": rec.get("tool") or "",
                            "status": rec.get("status") or "",
                        }
                        for rec in (task.get("tool_calls") or [])
                        if isinstance(rec, dict)
                    ],
                }
                for task in tasks
            ]

    def resume_unresolved_task(self, task_id):
        """续跑一条没交代的任务（12 号）：UNKNOWN / PAUSED 才能续跑。

        先原子抢占成 RUNNING（别人先抢到了就回绝），再走 run_question
        的恢复路接着跑——循环接着存着的消息继续，不重执行已经执行过
        的工具调用（replay_safe + executing 检查在循环里）。
        跑完后收尾和普通一轮一样（写历史、更新摘要、存记忆，只存原话 +
        最后回答）。跑完又停在下一张确认卡上时返回 waiting_approval。
        恢复失败（模型不对、调用报错、没 Key）时把任务放回原来的状态，
        不让它挂着 RUNNING。调用失败时直接抛 RuntimeError，
        调用方转成错误返回。
        """
        with self._lock:
            task = self.task_store.load(task_id)
            if task is None:
                return {"ok": False, "reason": f"找不到任务：{task_id}。"}
            status = task.get("status")
            if status not in ("UNKNOWN", "PAUSED"):
                return {"ok": False, "reason": f"这个任务现在是{status}，不用恢复。"}
            ok, current = self.task_store.cas(
                task_id, status, lambda t: {**t, "status": "RUNNING"}
            )
            if not ok:
                return {"ok": False, "reason": "任务状态变了，可能已经有人处理过了。"}
            task = current
            # 2026-11-19：等确认那轮的编号存在任务里（ask() 存的）——恢复后
            # 收尾存记忆还用这个 id；老任务没存时 run_question 里现生成一个。
            turn_id = task.get("turn_id")
            goal = task.get("goal") or ""
            # 没存下循环消息的任务（老记录、或存盘时正好断了）：不拿空历史
            # 去问模型（模型会直接报错），按新任务从头跑——原话还在，
            # 活照样能干完。正常崩溃的任务一定有消息，走恢复路。
            resume_task = task if task.get("messages") else None
            timer = Timer()
            try:
                outcome = run_question(
                    goal,
                    budget_tracker=self.tracker,
                    messages=self.messages,
                    memory_store=self.memory_store,
                    summary_store=self.summary_store,
                    tool_gateway=self.tool_gateway,
                    task_store=self.task_store,
                    search_service=self.search_service,
                    resume_task=resume_task,
                    original_prompt=goal,
                    turn_id=turn_id,
                )
            except Exception:
                # 恢复没跑起来：把任务放回原来的状态，不挂着 RUNNING。
                try:
                    task["status"] = status
                    self.task_store.save(task)
                except Exception:
                    logger.warning("恢复失败后任务状态没放回去。", exc_info=True)
                raise
            for _name, _ms in (outcome.get("timings") or {}).items():
                timer.record(_name, _ms)
            if outcome["mode"] == "waiting_approval":
                # 又停在下一张确认卡上：同样不写历史，等下一张卡。
                # 位置按现在历史的长度记一个（续跑的那轮还没写进历史）。
                approval = outcome["approval"] or {}
                next_task = outcome["task"] or {}
                if next_task.get("task_id") and next_task.get("history_index") is None:
                    try:
                        next_task["history_index"] = len(self.messages)
                        if turn_id:
                            next_task["turn_id"] = turn_id
                        self.task_store.save(next_task)
                    except Exception:
                        logger.warning("等确认任务的插入位置没记下来。", exc_info=True)
                logger.info(
                    "timing | web round total=%.1fms %s",
                    timer.total_ms(),
                    timer.as_dict(),
                )
                return {
                    "ok": True,
                    "reply": "",
                    "model": None,
                    "mode": "waiting_approval",
                    "cost_usd": outcome.get("cost_usd"),
                    "usage": None,
                    "needs_approval": {
                        "task_id": next_task.get("task_id"),
                        "run_id": next_task.get("run_id"),
                        "approval_id": approval.get("approval_id"),
                        "tool": approval.get("tool"),
                        "args": _clean_approval_args(approval.get("args")),
                        "summary": _human_approval_summary(
                            approval.get("tool"), approval.get("args")
                        ),
                        "risk_level": approval.get("risk_level"),
                        "expires_at": approval.get("expires_at"),
                    },
                }
            if outcome["mode"] == "demo":
                # 没 Key：把任务放回原来的状态，别挂着 RUNNING。
                try:
                    task["status"] = status
                    self.task_store.save(task)
                except Exception:
                    logger.warning("恢复失败后任务状态没放回去。", exc_info=True)
                return {"ok": False, "reason": "恢复任务时没有可用的模型 Key。"}
            result = outcome["result"]
            response = self._finish_turn_locked(
                goal,
                result["text"],
                result["model"],
                result.get("cost_usd"),
                result.get("usage"),
                timer=timer,
                turn_id=turn_id,
            )
            # 循环正常收尾会把任务标 COMPLETED；万一还是 RUNNING（比如
            # 恢复的那条路没走到收尾），这里补标一下，别留悬案。
            try:
                current_task = self.task_store.load(task_id)
                if current_task is not None and current_task.get("status") == "RUNNING":
                    current_task["status"] = "COMPLETED"
                    current_task["result"] = result["text"]
                    self.task_store.save(current_task)
            except Exception:
                logger.warning("续跑任务收尾标 COMPLETED 失败。", exc_info=True)
            response["ok"] = True
            return response

    def discard_unresolved_task(self, task_id):
        """作废一条没交代的任务（12 号）：UNKNOWN / PAUSED 才能作废，
        原子改成 CANCELLED。别的狀態直接回绝，不改。"""
        with self._lock:
            task = self.task_store.load(task_id)
            if task is None:
                return {"ok": False, "reason": f"找不到任务：{task_id}。"}
            if task.get("status") not in ("UNKNOWN", "PAUSED"):
                return {
                    "ok": False,
                    "reason": f"这个任务现在是{task.get('status')}，不用作废。",
                }
            ok, _current = self.task_store.cas(
                task_id, task["status"], lambda t: {**t, "status": "CANCELLED"}
            )
            if not ok:
                return {"ok": False, "reason": "任务状态变了，可能已经有人处理过了。"}
            return {"ok": True}

    def reconcile_tasks_on_startup(self):
        """服务启动时扫一遍盘上的任务（12 号）：RUNNING 的改成 UNKNOWN
        （结果未知，不悄悄重执行），过期的 WAITING_APPROVAL 改成 EXPIRED。
        返回受影响的任务摘要，没有时返回空列表。失败只记日志，不拦启动。"""
        try:
            return self.task_store.reconcile_on_startup()
        except Exception:
            logger.warning("启动时核对任务状态失败。", exc_info=True)
            return []

    def pause_running_tasks_on_shutdown(self):
        """干净关机时把还在跑的任务标成 PAUSED（12 号）：和崩溃的 UNKNOWN
        区分开——干净关机知道它停在哪，续跑是安全的。
        返回受影响的任务摘要，没有时返回空列表。失败只记日志。"""
        try:
            return self.task_store.pause_running_on_shutdown()
        except Exception:
            logger.warning("关机时暂停任务失败。", exc_info=True)
            return []

    def prune_transcripts(self, *, manual=False):
        """按保留期流转对话全文（38 号）：满 30 天变摘要、满 1 年再精简。
        止血后默认不自动跑（TRANSCRIPT_AUTO_PRUNE_ENABLED=False）：启动调用
        的无参路径直接返回 []，不调模型、不清原文、不堵启动；只有显式
        manual=True 才执行。失败只记日志。返回流转的动作列表。
        摘要优先用摘要文件里那份，没有时调模型现生成；都拿不到就不动。"""
        if not manual and not TRANSCRIPT_AUTO_PRUNE_ENABLED:
            return []
        if self.summary_store is None:
            return []
        summarizer = getattr(self.summary_store, "summarizer", None)

        def _lookup(conv_id):
            try:
                rec = self.summary_store.get_conversation(conv_id)
            except Exception:
                return ""
            return (rec or {}).get("summary") or ""

        try:
            return self.transcript_store.prune(
                summarizer=summarizer, summary_lookup=_lookup
            )
        except Exception:
            logger.warning("对话全文保留期流转失败。", exc_info=True)
            return []

    def prune_turn_traces(self, keep_days=None, now=None):
        """按 30 天保留期清理过期透视单行（分寸第一期 T1/自审补接线）。
        服务启动时跑一遍；失败只记日志，绝不拦启动。返回删除条数。"""
        try:
            from tools.turn_trace import DEFAULT_KEEP_DAYS, prune_turn_traces as _prune

            days = DEFAULT_KEEP_DAYS if keep_days is None else keep_days
            return _prune(keep_days=days, path=self._trace_path, now=now)
        except Exception:
            logger.warning("透视单过期清理失败，不拦启动。", exc_info=True)
            return 0

    # ---------- 长期记忆管理（“长期记忆”页面用） ----------
    # 原则：网页层只做“传话”——列出、展示范围、把 用户 的确认传下去；
    # 真正的忘（深度删除）和改（纠错）都在 Mem0Store 里，
    # 走同一套删除两道关（归属校验 + approve=True）和纠错流程，
    # 网页层不自己实现删除/纠正，也绝不绕过它们。

    def list_memories(self):
        """返回已存记忆列表（供页面展示用）。

        每项是 get_all() 的原样返回：{"id", "text", "metadata"}，
        metadata 里有 source（user/inferred/unconfirmed）、created_at
        （形成时间）、confidence、user_confirmed/confirmed。
        记忆未启用时返回空列表；读失败时也返回空列表（页面显示“暂无记忆”，
        不拦聊天）。
        """
        with self._lock:
            if self.memory_store is None:
                return []
            try:
                return self.memory_store.get_all()
            except Exception:
                logger.warning("读记忆列表失败。", exc_info=True)
                return []

    def list_protection_events(self):
        """返回最近的保护事件（供页面“保护记录”那块展示用）。

        记忆未启用时返回空列表；读失败时也返回空列表（页面显示
        “暂无保护记录”，不拦聊天）。事件本身在 Mem0Store 里读
        （memory/protection-events.jsonl），这里只做传话。
        """
        with self._lock:
            if self.memory_store is None:
                return []
            try:
                return self.memory_store.list_protection_events()
            except Exception:
                logger.warning("读保护事件失败。", exc_info=True)
                return []

    def memory_scope(self, memory_id):
        """返回一条记忆的删除范围（deletion_scope 的原样返回）。

        记忆未启用时返回 None；其他错误时也返回 None（调用方按“找不到”处理）。
        这个方法只读不删——删不删由 用户 看了范围、点了确认之后，
        再调 forget_memory() 决定。
        """
        with self._lock:
            if self.memory_store is None:
                return None
            try:
                return self.memory_store.deletion_scope(memory_id)
            except Exception:
                logger.warning("取删除范围失败：id=%s。", memory_id, exc_info=True)
                return None

    def forget_memory(self, memory_id, confirmed):
        """忘一条记忆（深度删除）。

        confirmed 必须是 True——用户 在页面上看了删除范围、点了“确认删除”，
        才算同意。没确认时抛 PermissionError，什么都不删；
        适配器里 delete_memory(approve=True) 那道关也还在，
        两道关缺一个都不删。
        记忆未启用时抛 RuntimeError。
        返回 True（删干净了）或 False（这条记忆已经不在库里了）；
        删了一半、验不过时抛 RuntimeError（信息里写清删到哪一步了，
        调用方把原话展示给 用户，让他决定补删还是手动检查）。
        """
        with self._lock:
            if not confirmed:
                raise PermissionError("删除记忆需要先确认删除范围。")
            if self.memory_store is None:
                raise RuntimeError("记忆未启用。")
            deleted = self.memory_store.delete_memory(memory_id, approve=True)
            # 归一化（2026-11-21 网页测第二轮 #6）：SQLite 版
            # delete_memory 返回 {"deleted": bool, ...} 字典，mem0 版
            # 返回布尔——调用方（/api/memories/<id>/forget）只认布尔，
            # 字典恒为真会把“没删掉”也报成删掉了。这里统一成严格布尔。
            if isinstance(deleted, dict):
                return deleted.get("deleted") is True
            return bool(deleted)

    def correct_memory(self, old_text, new_text, memory_id=None):
        """纠正一条记忆（返回 correct_memory 的状态字典）。

        memory_id 是页面上选的那条记忆的 id：给了就先按 id 取准旧文本
        再纠正——原文对上了就不用猜，多条相似也不怕；
        没给时按 old_text 找（找不到/对上多条时返回 not_found/ambiguous，
        让页面问 用户，不猜、不改）。
        记忆未启用时抛 RuntimeError。
        """
        with self._lock:
            if self.memory_store is None:
                raise RuntimeError("记忆未启用。")
            if memory_id:
                # 按 id 取准旧文本：get_all 里找得到才纠，找不到说明
                # 这条已经被删了，直接报 not_found，不凭空改。
                owned = {
                    item["id"]: item
                    for item in self.memory_store.get_all(include_sensitive=True)
                }
                item = owned.get(memory_id)
                if item is None:
                    return {
                        "status": "not_found",
                        "memory_id": None,
                        "old_text": None,
                        "new_text": new_text,
                        "candidates": [],
                        "reason": "库里没有这条记忆，可能已经被删了。",
                    }
                old_text = item["text"]
                if old_text.strip().rstrip("。") == new_text.strip().rstrip("。"):
                    return {
                        "status": "unchanged",
                        "memory_id": memory_id,
                        "old_text": old_text,
                        "new_text": new_text,
                        "candidates": [],
                        "reason": "新内容和原来的说法一样，没有改动。",
                    }
            return self.memory_store.correct_memory(old_text, new_text)

    def list_pending_questions(self):
        """还没回答的待问问题（Phase 2 #4），按创建时间从旧到新。

        记忆未启用时返回空列表；读失败时也返回空列表，不拦页面。
        """
        if self.memory_store is None:
            return []
        try:
            return self.memory_store.list_pending_questions()
        except Exception:
            logger.warning("读待问问题失败。", exc_info=True)
            return []

    def answer_question(self, question_id, choice):
        """回答一个待问问题（Phase 2 #4），按答案改库。

        choice 只能是“进核心 / 当一次性经历 / 不存”（见
        SQLiteStore.answer_question）。记忆未启用时 ok=False。
        """
        if self.memory_store is None:
            return {"ok": False, "reason": "记忆未启用。"}
        return self.memory_store.answer_question(question_id, choice)


def make_handler(state, authenticator=None):
    """按给定的对话状态，生成一个请求处理类。

    这样写是为了让测试能传一个用临时预算文件的 ChatState，
    不碰真实的 logs/budget_usage.json。

    authenticator（身份验证钩子，未来预留）：一个函数，收到请求处理对象，
    返回 True 放行、False 拒绝（回 401）。现在默认 None，即不校验，
    因为服务只监听本机 127.0.0.1，只有本机能连。
    未来开放局域网/手机访问时，先在这里接上真正的校验（比如比对
    请求头里的 Token），再把 host 改成 0.0.0.0；不要只改 host 不加校验。
    """

    class ChatHandler(BaseHTTPRequestHandler):
        """处理网页请求的类：只认下面列出的地址，其他一律 404。

        聊天：GET /、GET /api/status、POST /api/chat、POST /api/reset；
        对话：GET /api/conversations、GET /api/conversations/current、
        POST /api/conversations/open；
        任务：GET /api/tasks/active、GET /api/tasks/unresolved、
        POST /api/tasks/<id>/resume、POST /api/tasks/<id>/discard；
        记忆管理：GET /api/memories、GET /api/memories/<id>/scope、
        POST /api/memories/<id>/forget、POST /api/memories/correct、
        GET /api/questions/pending、POST /api/questions/answer。
        """

        # 日志只写到 Python 的 logging（不往页面里写），保持安静：
        # 每次请求只记一行方法和地址，不记消息内容（消息里可能有隐私）。
        def log_message(self, format, *args):  # noqa: A002 - 标准库要求的名字
            sys.stderr.write(
                "%s - %s\n" % (self.address_string(), format % args)
            )

        def _send_json(self, data, status=200):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self):
            try:
                body = INDEX_PATH.read_bytes()
            except OSError:
                # send_error 的状态行只能用 latin-1，这里用 ASCII，避免中文编不进去。
                self.send_error(404, "index.html not found")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self):
            """身份验证钩子：没接 authenticator 时一律放行；接了就按它说的办。"""
            if authenticator is None:
                return True
            try:
                return bool(authenticator(self))
            except Exception:
                # 校验函数自己出错时按拒绝处理，不让请求继续往下走。
                traceback.print_exc()
                return False

        def _handle_safely(self, fn):
            """包一层通用异常处理：接口里没料到的错误，记到服务端日志，
            给前端回一个通用的 500，不把错误详情（路径、堆栈）泄露出去。"""
            try:
                fn()
            except Exception:
                traceback.print_exc()
                try:
                    self._send_json({"error": "服务内部出错，请稍后再试。"}, status=500)
                except Exception:
                    # 回错时又出错（比如客户端已断开），就不再管了。
                    pass

        def do_GET(self):  # noqa: N802 - 标准库要求的名字
            self._handle_safely(self._do_get)

        def _read_json_body(self):
            """读 POST 请求体并解析成 JSON 对象。

            返回 (payload, error, status)：成功时 payload 是字典、
            error 是 None；失败时 payload 是 None、error 是给前端看的
            错误信息、status 是对应的 HTTP 状态码。
            Content-Length 无效、请求体不是合法 JSON、或解析出来不是
            JSON 对象时，都在这里拦住（和 /api/chat 原来那套校验一致）。
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None, "请求头 Content-Length 无效。", 400
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return None, "请求不是合法的 JSON。", 400
            if not isinstance(payload, dict):
                return None, '请求内容必须是 JSON 对象，例如 {"message": "你好"}。', 400
            return payload, None, 200

        def _do_get(self):
            if not self._check_auth():
                self._send_json({"error": "未授权：请先通过身份验证。"}, status=401)
                return
            # 问号后面是查询参数（比如 ?x=1），路由只看问号前面的路径。
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_html()
            elif path == "/api/status":
                self._send_json(state.status())
            elif path == "/api/approvals/pending":
                # 等确认的任务：刷新页面后还能找回没点的卡。
                self._send_json({"approvals": state.list_pending_approvals()})
            elif path == "/api/conversations":
                # 最近对话列表：摘要没启用时列表为空，页面显示“暂无对话”。
                self._send_json({"conversations": state.list_conversations()})
            elif path.startswith("/api/conversations/") and path != "/api/conversations/current":
                # 40 号：按 id 取一条对话记录（标题、摘要、最近几轮）——
                # 点“新对话”后，上一段的摘要在后台慢慢补，页面拿 reset()
                # 返回的 closed_id 来这里轮询，好了在顶部显示摘要卡片。
                conv_id = unquote(path[len("/api/conversations/"):].strip("/"))
                if not conv_id:
                    self._send_json({"error": "请先选一段对话。"}, status=400)
                    return
                record = state.get_conversation(conv_id)
                if record is None:
                    self._send_json(
                        {"error": "找不到这段对话，可能已经被删了。"}, status=404
                    )
                    return
                self._send_json(record)
            elif path == "/api/conversations/current":
                # 当前对话（41 号）：刷新后恢复用。有内容就接着显示，
                # 没有返回 messages 为空，页面显示空白欢迎页。
                current = state.current_conversation()
                if current is None:
                    self._send_json(
                        {
                            "id": None,
                            "title": "",
                            "summary": "",
                            "messages": [],
                            "transcript_status": None,
                        }
                    )
                else:
                    self._send_json(current)
            elif path == "/api/tasks/active":
                # 正在跑的任务 + 进度（12 号）：前端发消息后轮询它，
                # 长任务跑到哪了就显示在哪。正在跑的没有时列表为空。
                self._send_json({"tasks": state.active_tasks()})
            elif path == "/api/tasks/unresolved":
                # 没交代的任务（12 号）：页面上“恢复卡住的任务”入口用。
                self._send_json({"tasks": state.list_unresolved_tasks()})
            elif path == "/api/memories":
                # 记忆列表：记忆未启用时 memory_enabled 为 False、列表为空，
                # 页面据此显示“记忆未启用”，不报错。
                self._send_json(
                    {
                        "memory_enabled": state.memory_store is not None,
                        "memories": state.list_memories(),
                    }
                )
            elif path == "/api/questions/pending":
                # 待问 用户 的问题（Phase 2 #4）：还没回答的都列出来，
                # 页面据此显示“待问”列表。记忆未启用时列表为空。
                self._send_json({"questions": state.list_pending_questions()})
            elif path == "/api/protection-events":
                # 保护记录：快照失败、恢复失败这些事的可见留痕，新的在前。
                # 记忆未启用时列表为空，页面显示“暂无保护记录”。
                self._send_json(
                    {
                        "memory_enabled": state.memory_store is not None,
                        "events": state.list_protection_events(),
                    }
                )
            elif path.startswith("/api/memories/") and path.endswith("/scope"):
                # 删除范围预览：GET /api/memories/<id>/scope。
                # id 在路径中间那段（可能含 URL 编码，先解码再查）。
                memory_id = unquote(path[len("/api/memories/") : -len("/scope")].strip("/"))
                if state.memory_store is None:
                    self._send_json({"error": "记忆未启用。"}, status=503)
                    return
                scope = state.memory_scope(memory_id)
                if scope is None or not scope.get("found"):
                    self._send_json(
                        {"error": "找不到这条记忆，可能已经被删了。"}, status=404
                    )
                    return
                self._send_json(scope)
            else:
                # 中文错误信息放 JSON 正文里（UTF-8 安全），不用 send_error，
                # 因为它的状态行只能用 latin-1，中文放不进去。
                self._send_json({"error": "没有这个地址。"}, status=404)

        def do_POST(self):  # noqa: N802 - 标准库要求的名字
            self._handle_safely(self._do_post)

        def _do_post(self):
            if not self._check_auth():
                self._send_json({"error": "未授权：请先通过身份验证。"}, status=401)
                return
            path = self.path.split("?", 1)[0]
            if path == "/api/reset":
                # 40 号：开新对话立刻返回（上一段的总结在后台做，不卡住页面）；
                # closed_id 是刚结束那段对话的 id，summarizing 说后台是不是
                # 在总结它——页面拿 closed_id 去轮询那段的摘要，好了在顶部
                # 显示摘要卡片；没话要总结时 summarizing 是 False、没有卡片。
                result = state.reset()
                self._send_json(
                    {
                        "ok": True,
                        "summary": "",
                        "closed_id": result.get("closed_id"),
                        "summarizing": bool(result.get("summarizing")),
                    }
                )
                return
            if path.startswith("/api/tasks/") and path.endswith("/resume"):
                # 续跑一条没交代的任务（12 号）：POST /api/tasks/<id>/resume。
                # 跑完后返回和 /api/chat 成功时一样的字典（多一个 "ok": True）；
                # 又停在下一张确认卡上时返回 waiting_approval 字典
                # （多一个 "ok": True），页面再显示下一张卡；
                # 任务不对（找不到、状态不对、没 Key）时回 409 + 原因，
                # 不执行。调用失败时回 502。
                task_id = unquote(path[len("/api/tasks/") : -len("/resume")].strip("/"))
                if not task_id:
                    self._send_json({"error": "请先选一个任务。"}, status=400)
                    return
                try:
                    result = state.resume_unresolved_task(task_id)
                except Exception:
                    # 恢复时调用失败（模型不对、网络断等）：任务状态已经
                    # 放回去了（见 resume_unresolved_task），这里只回 502，
                    # 不把原始异常暴露出去。
                    traceback.print_exc()
                    self._send_json({"error": "调用失败，请稍后再试。"}, status=502)
                    return
                if not result.get("ok", True):
                    self._send_json(
                        {"error": result.get("reason") or "这个任务恢复不了。"},
                        status=409,
                    )
                    return
                self._send_json(result)
                return
            if path.startswith("/api/tasks/") and path.endswith("/discard"):
                # 作废一条没交代的任务（12 号）：POST /api/tasks/<id>/discard。
                # 任务不对（找不到、状态不对）时回 409 + 原因，不改。
                task_id = unquote(path[len("/api/tasks/") : -len("/discard")].strip("/"))
                if not task_id:
                    self._send_json({"error": "请先选一个任务。"}, status=400)
                    return
                result = state.discard_unresolved_task(task_id)
                if not result.get("ok", True):
                    self._send_json(
                        {"error": result.get("reason") or "这个任务作废不了。"},
                        status=409,
                    )
                    return
                self._send_json(result)
                return
            if path == "/api/chat/confirm":
                # 处理一张确认卡：请求 {"task_id", "approval_id",
                # "decision": "confirm" 或 "cancel"}。
                # 确认了就执行存着的参数、把停住的那轮跑完；取消了也跑完
                # （模型按“用户没同意”继续答）。已经处理过、超时、
                # 参数被改过时回 409 + 原因，不会执行第二次。
                payload, error, status = self._read_json_body()
                if error is not None:
                    self._send_json({"error": error}, status=status)
                    return
                task_id = str(payload.get("task_id") or "").strip()
                approval_id = str(payload.get("approval_id") or "").strip()
                decision = str(payload.get("decision") or "").strip()
                if not task_id or not approval_id:
                    self._send_json(
                        {"error": "确认卡信息不完整（缺 task_id 或 approval_id）。"},
                        status=400,
                    )
                    return
                if decision not in ("confirm", "cancel"):
                    self._send_json(
                        {"error": "确认决定只认 confirm（确认执行）或 cancel（取消）。"},
                        status=400,
                    )
                    return
                try:
                    result = state.resolve_approval(task_id, approval_id, decision)
                except RuntimeError as exc:
                    # 服务端日志保留完整异常，方便排查；前端只回通用提示，
                    # 不把原始异常暴露出去。状态码仍是 502。
                    traceback.print_exc()
                    self._send_json({"error": "调用失败，请稍后再试。"}, status=502)
                    return
                if not result.get("ok", True):
                    self._send_json(
                        {"error": result.get("reason") or "这张确认卡已经处理过了。"},
                        status=409,
                    )
                    return
                self._send_json(result)
                return
            if path == "/api/conversations/open":
                # 回到一段旧对话：请求 {"id": 对话 id}。
                # 立刻恢复那段的最近几轮；上一段的总结在后台做
                # （state.open_conversation 里做，不卡住页面）；
                # 找不到回 404。
                payload, error, status = self._read_json_body()
                if error is not None:
                    self._send_json({"error": error}, status=status)
                    return
                conv_id = str(payload.get("id") or "").strip()
                if not conv_id:
                    self._send_json({"error": "请先选一段对话。"}, status=400)
                    return
                result = state.open_conversation(conv_id)
                if result is None:
                    self._send_json(
                        {"error": "找不到这段对话，可能已经被删了。"}, status=404
                    )
                    return
                self._send_json(result)
                return
            if path.startswith("/api/memories/") and path.endswith("/forget"):
                # 忘一条记忆：POST /api/memories/<id>/forget，请求 {"confirmed": true}。
                # confirmed 不是 true 时回 400、什么都不删——删除的确认必须
                # 是 用户 在页面上看了范围之后点的，不能靠前端默认带上。
                memory_id = unquote(path[len("/api/memories/") : -len("/forget")].strip("/"))
                payload, error, status = self._read_json_body()
                if error is not None:
                    self._send_json({"error": error}, status=status)
                    return
                if payload.get("confirmed") is not True:
                    self._send_json(
                        {"error": "删除前请先确认删除范围：请先查看删除范围，再点“确认删除”。"},
                        status=400,
                    )
                    return
                if state.memory_store is None:
                    self._send_json({"error": "记忆未启用。"}, status=503)
                    return
                try:
                    deleted = state.forget_memory(memory_id, confirmed=True)
                except PermissionError as exc:
                    # 理论上走不到（上面已确认、这里传 approve=True），
                    # 万一适配器那道关拦住了，按 403 回，不删。
                    self._send_json({"error": str(exc)}, status=403)
                    return
                except RuntimeError as exc:
                    # 删了一半、验不过：把适配器写清的进度原样告诉 用户
                    # （只含 id 和行数，不含记忆原文），让他决定补删还是手动检查。
                    self._send_json({"error": f"删除失败：{exc}"}, status=500)
                    return
                if deleted:
                    self._send_json({"ok": True, "deleted": True})
                else:
                    self._send_json(
                        {
                            "ok": True,
                            "deleted": False,
                            "reason": "这条记忆已经不在库里了。",
                        }
                    )
                return
            if path == "/api/memories/correct":
                # 纠正一条记忆：POST /api/memories/correct，请求
                # {"memory_id": id（页面上选的那条）, "old_text": 旧内容,
                #  "new_text": 正确的说法}。memory_id 和 old_text 至少给一个；
                # new_text 不能为空。返回 correct_memory 的状态字典，
                # ambiguous 时带候选列表，页面让 用户 选一条再提交。
                payload, error, status = self._read_json_body()
                if error is not None:
                    self._send_json({"error": error}, status=status)
                    return
                memory_id = str(payload.get("memory_id") or "").strip() or None
                old_text = str(payload.get("old_text") or "").strip()
                new_text = str(payload.get("new_text") or "").strip()
                if not new_text:
                    self._send_json({"error": "请输入纠正后的内容。"}, status=400)
                    return
                if not memory_id and not old_text:
                    self._send_json(
                        {"error": "请先选一条要纠正的记忆，或写明旧内容。"}, status=400
                    )
                    return
                if state.memory_store is None:
                    self._send_json({"error": "记忆未启用。"}, status=503)
                    return
                result = state.correct_memory(old_text, new_text, memory_id=memory_id)
                self._send_json(result)
                return
            if path == "/api/questions/answer":
                # 回答一个待问问题：POST /api/questions/answer，请求
                # {"question_id": id, "choice": "进核心" / "当一次性经历" / "不存"}。
                # choice 不在这三个里时回 400、什么都不改。
                payload, error, status = self._read_json_body()
                if error is not None:
                    self._send_json({"error": error}, status=status)
                    return
                question_id = str(payload.get("question_id") or "").strip()
                choice = str(payload.get("choice") or "").strip()
                if not question_id or choice not in ("进核心", "当一次性经历", "不存"):
                    self._send_json(
                        {"error": "请选一个问题，并选：进核心 / 当一次性经历 / 不存。"},
                        status=400,
                    )
                    return
                result = state.answer_question(question_id, choice)
                self._send_json(result)
                return
            if path != "/api/chat":
                self._send_json({"error": "没有这个地址。"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json({"error": "请求头 Content-Length 无效。"}, status=400)
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send_json({"error": "请求不是合法的 JSON。"}, status=400)
                return
            # 请求内容必须是 JSON 对象（{"message": "..."}）。
            # 数组、数字、字符串、null 等都会让下面的 payload.get() 报错，
            # 所以先在这里拦住，给前端一个清楚的 400，而不是让服务异常。
            if not isinstance(payload, dict):
                self._send_json(
                    {"error": '请求内容必须是 JSON 对象，例如 {"message": "你好"}。'},
                    status=400,
                )
                return
            prompt = str(payload.get("message") or "").strip()
            if not prompt:
                self._send_json({"error": "消息不能为空。"}, status=400)
                return
            try:
                reply = state.ask(prompt)
            except RuntimeError as exc:
                # 服务端日志保留完整异常（含服务商错误详情），方便排查；
                # 前端只回通用提示，不把原始异常（服务商错误详情或内部
                # 请求信息）暴露出去。状态码仍是 502。
                traceback.print_exc()
                self._send_json({"error": "调用失败，请稍后再试。"}, status=502)
                return
            self._send_json(reply)

    return ChatHandler


def _is_loopback_host(host):
    """判断监听地址是不是本机回环地址（127.0.0.1、::1、localhost 等）。

    127.0.0.0/8 整个段都是回环地址（127.0.0.2 也算），::1 是 IPv6 回环。
    主机名只有 "localhost" 算回环；其他主机名或写错的地址一律按非回环处理，
    宁可严一点，不让它悄悄开放出去。
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_server(config=None, budget_tracker=None, authenticator=None, memory_store=None, summary_store=None, tool_gateway=None, task_store=None, search_service=None, transcript_store=None, conversation_store=None):
    """建一个网页服务（不启动），方便测试用临时端口和临时预算文件。

    config 是 ServerConfig；不传时用环境变量/默认值（ServerConfig.from_env()）。
    authenticator 是身份验证钩子（见 make_handler），默认不校验。
    memory_store 是 mem0 长期记忆库（Mem0Store），不传时不带记忆；传了时，
    每轮提问前先语义检索相关记忆带给模型，回答成功后自动存本轮对话。
    summary_store 是对话摘要库（ConversationSummaryStore），不传时不记摘要；
    传了时，每轮后历史超上限就总结压缩、记一笔最近对话，开新对话时
    总结保存，新对话开始时读回最新摘要当上下文。
    tool_gateway / task_store / search_service 是工具循环用的网关、
    任务存储、搜索服务，不传时第一次用才建；测试时可传假的进来。
    transcript_store 是对话全文记录库（TranscriptStore），不传时第一次
    用才建；测试时可传假的进来。
    测试时可传一个假 store（有 search/add_turn/get_all 方法即可），不碰真实 mem0。

    安全保护：监听地址不是本机回环地址（比如 0.0.0.0 或局域网地址），
    却没有配置身份验证函数时，拒绝启动（抛 ValueError），防止一不小心
    开放了无身份验证的局域网访问。默认 127.0.0.1 不受影响。
    如需开放局域网，请先接上 authenticator 做身份验证，再改 host。
    """
    if config is None:
        config = ServerConfig.from_env()
    if not _is_loopback_host(config.host) and authenticator is None:
        raise ValueError(
            f"监听地址 {config.host} 不是本机回环地址，但没有配置身份验证函数；"
            "为防止无身份验证的局域网访问，拒绝启动。"
            "如需开放局域网，请先接上 authenticator 做身份验证。"
        )
    state = ChatState(
        budget_tracker=budget_tracker,
        memory_store=memory_store,
        summary_store=summary_store,
        tool_gateway=tool_gateway,
        task_store=task_store,
        search_service=search_service,
        transcript_store=transcript_store,
        conversation_store=conversation_store,
    )
    handler = make_handler(state, authenticator=authenticator)
    return ThreadingHTTPServer((config.host, config.port), handler), state


def start_channels(state, environ=None, pairing_path=None,
                   qq_http=None, qq_transport_factory=None):
    """渠道层接线（2026-12-04）：按总开关把 ChannelService 组装好、
    挂到 state.channel_service 上并启动，返回 ChannelService 或 None。

    - 总开关 SHIER_CHANNELS_ENABLED 缺省关：关着时返回 None、
      state 不动，服务行为和没有渠道层时一模一样——这是部署
      安全垫：先部署、开关关着，等 用户 建好 QQ 机器人号再开。
    - 开了但某扇门没配凭据：那扇门以 not_configured 占位缺席
      （channels/service.py 的 build_doors），服务照常启动，
      /api/status 的 channels 里如实标注，不崩、不刷错误日志。
    - handler 走 ChatState.ask：它内部就是 run_question 那条路
      （预算、历史、记忆、工具循环都是同一套），渠道层不另起
      对话入口。ask 出异常时在这一层兜住：记日志、回一句答不上来，
      不让一扇门的收发线程被一轮失败带死。
    - 组装/启动出任何异常只记日志、返回 None，绝不拦服务启动。
    environ / pairing_path / qq_* 是测试注入点，生产不传。
    """
    from channels.service import (
        ChannelService,
        build_handler,
        channels_enabled,
    )

    env = os.environ if environ is None else environ
    if not channels_enabled(env):
        return None
    try:
        import inspect

        # 老签名 ask(text) 的打桩（测试里有）不收会话键：组装时看一次
        # 签名，收不了身份时就按老路只传文本，不硬塞。
        try:
            _ask_params = inspect.signature(state.ask).parameters
        except (TypeError, ValueError):
            _ask_params = {}
        _ask_accepts_identity = "conversation_key" in _ask_params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in _ask_params.values()
        )

        # A3（2026-12-06）：渠道确认出口的挂起表——conversation_key
        # -> needs_approval。ask 停在确认卡上时记在这里，用户下一
        # 条消息先在这里对表：确认/取消走 resolve_approval 恢复，
        # 其他内容清挂起、按新消息走。按会话键存，A 的卡只能被
        # A 的应答处理，跨会话批不到。只存内存：服务重启后挂起
        # 消失，任务本身还在任务存储里（网页端仍可处理），渠道侧
        # 重新发一遍即可，不误批、不丢任务。
        _pending_approvals = {}
        try:
            _resolve_params = inspect.signature(
                state.resolve_approval
            ).parameters
        except (TypeError, ValueError, AttributeError):
            _resolve_params = {}
        _resolve_accepts_key = "conversation_key" in _resolve_params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in _resolve_params.values()
        )

        def _resolve_pending(key, pending, decision):
            """把用户对挂起卡的决定送进 resolve_approval 并翻成人话。

            返回要发给用户的文本；恢复后又停在下一张卡上时，返回
            dict（新卡的确认提示 + 新挂起），由门框取 text 发送。
            """
            from channels.approval import format_approval_prompt

            kwargs = {}
            if _resolve_accepts_key:
                kwargs["conversation_key"] = key
            result = state.resolve_approval(
                pending.get("task_id"),
                pending.get("approval_id"),
                decision,
                **kwargs,
            )
            if not result.get("ok"):
                return f"这张确认卡没处理成：{result.get('reason') or '未知原因'}"
            next_card = result.get("needs_approval")
            if next_card:
                # 又停在下一张卡上：接着挂起、接着问，不许沉默。
                _pending_approvals[key] = next_card
                return {
                    "text": format_approval_prompt(next_card),
                    "needs_approval": next_card,
                }
            return result.get("reply") or ""

        def _ask(text, inbound=None):
            from channels.approval import (
                classify_approval_reply,
                format_approval_prompt,
            )

            key = None
            if inbound is not None and _ask_accepts_identity:
                key = key_for_inbound(inbound)
            try:
                if key is not None and key in _pending_approvals:
                    verdict = classify_approval_reply(text)
                    if verdict is not None:
                        pending = _pending_approvals.pop(key)
                        return _resolve_pending(key, pending, verdict)
                    # 不是应答：挂起作废，这条按新消息处理（卡本身
                    # 还留在任务存储里，不会真执行掉）。
                    _pending_approvals.pop(key, None)
                if key is not None:
                    # A1：渠道身份一路传下去——会话按渠道/人分键，
                    # 不许在这里退化成全局一条历史。
                    outcome = state.ask(
                        text,
                        conversation_key=key,
                        inbound=inbound,
                    )
                else:
                    outcome = state.ask(text)
            except Exception:
                logger.warning("渠道消息问主服务失败。", exc_info=True)
                return "十二这会儿答不上来，稍后再试。"
            if not isinstance(outcome, dict):
                return outcome or ""
            needs = outcome.get("needs_approval")
            if needs:
                # A3：停在确认卡上——不再把空 reply 吞成沉默，
                # 按会话键挂起，并把确认提示发给用户。
                if key is not None:
                    _pending_approvals[key] = needs
                return {
                    "text": format_approval_prompt(needs),
                    "needs_approval": needs,
                }
            return outcome.get("reply") or ""

        kwargs = {
            "environ": env,
            "qq_http": qq_http,
            "qq_transport_factory": qq_transport_factory,
        }
        if pairing_path is not None:
            kwargs["pairing_path"] = pairing_path
        service, _pairing = ChannelService.from_env(
            build_handler(_ask), **kwargs
        )
        state.channel_service = service
        service.start()
        logger.info("渠道层已启动：%s", list(service.health()))
        return service
    except Exception:
        logger.warning("渠道层启动失败：本次不带渠道层运行。", exc_info=True)
        state.channel_service = None
        return None


def _default_network_probe():
    """轻量连通性探针（错过补跑用）：能连上任一常用 HTTPS 端点
    就算有网。只判连通、不发业务请求；全失败才算离线。判官的
    主力端点排第一（它通了判官基本就能跑），再加一个通用端点
    兜底（判官换供应商时也不至于误判离线）。"""
    import socket

    for host, port in (("api.deepseek.com", 443), ("www.baidu.com", 443)):
        try:
            with socket.create_connection((host, port), timeout=5):
                return True
        except OSError:
            continue
    return False


class MemoryMaintenanceScheduler:
    """记忆维护调度（R-5，2026-11-24）：衰减清扫每天一次、记忆自检
    每周一次（缺点清单第 4 条加密，2026-11-24），进程内轻量守护
    线程，不加新依赖。

    背景：sweep_decay / run_self_check 以前没有任何生产调用方——
    函数都在，服务跑起来也永远不会执行，记忆不会沉底、自检不出
    报告（P1 重查 R-5）。这里把它们挂上真正的节奏：
    - 上次运行时间存一个小 JSON 文件（state_path），重启不重复
      跑、到期才跑；启动时已到期（或从没跑过）就补跑一次；
    - 每个任务独立 try/except：调度出任何异常只记日志，绝不把
      服务带崩；任务本身失败时也记下本次时间，下个间隔再试，
      不会每个 tick 重试刷屏/烧钱；
    - 间隔可调（构造参数；main 里从环境变量读）：
      SHIER_DECAY_SWEEP_INTERVAL_HOURS（默认 24）、
      SHIER_SELF_CHECK_INTERVAL_DAYS（默认 7）、
      SHIER_MAINTENANCE_TICK_SECONDS（默认 3600，内部检查节奏）。
    - 错过补跑（2026-11-24，用户 补定）：关机错过的靠上面的
      “启动时到期就补跑”；断网错过的靠探网待跑——自检到期时
      没网，本地部分照常跑、判官部分挂成待跑（不记已跑、不推
      满周期），进程内每 15 分钟探一次网（SHIER_MAINTENANCE_
      PROBE_SECONDS 可调），网络一恢复立刻补跑完整自检。
    自检走 store.run_self_check（SQLite 后端内部已接整理路由判官，
    R-6）；衰减走 store.sweep_decay。store 没这方法就跳过该任务。
    - 影子观察窗（G4 生产接线，2026-11-27）：shadow_runner 注入
      时多一项每日任务——调 memory/curator_shadow_runner 在真
      服务里跑当天那批影子观察（只观察、execution_allowed 恒
      False）；窗口台账与口径作废校验（G3-U4）都在跑批器里，
      这里只管节奏（默认 24 小时一批）与状态键。没注入就没有
      这项任务，run_due 返回值也不多出 shadow 键。
    - 技能生成接线（2026-12-03）：autogen_runner 注入时多一项
      每日任务——调 skills/autogen_wiring 跑一批技能生成（读
      任务记录聚簇经历信号→提炼草稿→考题→待转正队列，绝不
      自动转正）；批跑器自己管指纹去重与草稿区，这里只管节奏
      （默认 24 小时一批）与状态键。没注入就没有这项任务，
      run_due 返回值也不多出 autogen 键。考题执行器由
      start_memory_maintenance 注入模型考官（skills/
      exam_executor，2026-12-03 接线）：草稿真考、存量待考
      草稿补考；考官不可用时保持待考、不降级放行。
    """

    def __init__(self, store, state_path, decay_interval_seconds=24 * 3600,
                 self_check_interval_seconds=7 * 24 * 3600,
                 tick_seconds=3600, now_fn=None, network_probe=None,
                 probe_interval_seconds=900, backup_runner=None,
                 backup_hour=3, backup_minute=51, on_network_recovered=None,
                 shadow_runner=None, shadow_interval_seconds=24 * 3600,
                 autogen_runner=None, autogen_interval_seconds=24 * 3600):
        self._store = store
        self._state_path = Path(state_path)
        self._decay_interval = float(decay_interval_seconds)
        self._self_check_interval = float(self_check_interval_seconds)
        self._tick = max(1.0, float(tick_seconds))
        self._now_fn = now_fn or time.time
        self._stop = threading.Event()
        self._thread = None
        # 错过补跑（2026-11-24，用户 补定）：network_probe 是无参
        # 连通性探针（返回 True/False）；不传（None）时自检走
        # R-5 原有语义。probe_interval_seconds 是待跑期间的探网
        # 节奏（默认 15 分钟）。
        self._network_probe = network_probe
        self._probe_interval = max(1.0, float(probe_interval_seconds))
        self._pending_known = False
        # 备份任务（2026-11-24，十二自己备份自己）：backup_runner 由
        # start_memory_maintenance 注入（内部走 memory/drive_backup），
        # 没注入就是没这项任务——旧的构造方式不受影响，run_due 的
        # 返回值也不会多出 backup 键（旧测试按原样断言）。
        self._backup_runner = backup_runner
        self._backup_hour = int(backup_hour)
        self._backup_minute = int(backup_minute)
        # 全身体检并入（2026-11-24）：判官自检断网挂起后、网络恢复
        # 补跑完成时通知一声；None = 不通知（原行为）。
        self._on_network_recovered = on_network_recovered
        # 影子观察窗（G4 生产接线）：shadow_runner 由
        # start_memory_maintenance 注入（内部走
        # memory/curator_shadow_runner），没注入就是没这项任务
        # ——与 backup_runner 同一套路，run_due 返回值不多出
        # shadow 键（旧测试按原样断言）。
        self._shadow_runner = shadow_runner
        self._shadow_interval = float(shadow_interval_seconds)
        # 技能生成接线（2026-12-03）：autogen_runner 由
        # start_memory_maintenance 注入（内部走
        # skills/autogen_wiring），没注入就是没这项任务——与
        # shadow_runner 同一套路，run_due 返回值不多出
        # autogen 键（旧测试按原样断言）。
        self._autogen_runner = autogen_runner
        self._autogen_interval = float(autogen_interval_seconds)

    def _load_state(self):
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_state(self, state):
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            self._state_path.write_text(
                json.dumps(state, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except Exception:
            logger.warning(
                "维护调度状态写不进去：下次启动可能重复跑一次。",
                exc_info=True,
            )

    def run_due(self, now=None):
        """到期才跑到期的任务；返回 {"decay": 有没有跑, "self_check": ...}。

        任何单个任务的异常都在这里吞掉记日志——调用方（调度线程、
        测试）永远不会因为维护任务失败而出错。
        """
        now = float(now if now is not None else self._now_fn())
        state = self._load_state()
        ran = {"decay": False, "self_check": False}
        if self._backup_runner is not None:
            ran["backup"] = False
        if self._shadow_runner is not None:
            ran["shadow"] = False
        if self._autogen_runner is not None:
            ran["autogen"] = False
        self._run_decay_due(state, now, ran)
        self._run_self_check_due(state, now, ran)
        self._run_backup_due(state, now, ran)
        self._run_shadow_due(state, now, ran)
        self._run_autogen_due(state, now, ran)
        self._pending_known = bool(state.get("self_check_pending")) or bool(
            state.get("backup_pending")
        )
        self._save_state(state)
        return ran

    def _run_decay_due(self, state, now, ran):
        """衰减：纯本地活，断网也照常跑。到期才跑、异常只记日志、
        记下本次时间下个间隔再试（R-5 原有语义，一字未改）。"""
        key = "decay_last_run"
        last = state.get(key)
        if isinstance(last, (int, float)) and now - float(last) < self._decay_interval:
            return
        fn = getattr(self._store, "sweep_decay", None)
        if fn is None:
            state[key] = now
            return
        try:
            result = fn()
            logger.info("记忆维护：衰减清扫已跑，结果 %s。", result)
        except Exception:
            logger.warning(
                "记忆维护：decay 跑失败，下个间隔再试。", exc_info=True
            )
        state[key] = now
        ran["decay"] = True

    def _run_self_check_local(self, fn):
        """离线时只跑自检的本地部分：store 的 run_self_check 支持
        include_model_judge 参数才调（判官项跳过、报告里标
        deferred）；不支持就不跑（整个自检挂待跑）。返回有没有
        跑成；跑失败只记日志、返回 False（仍挂待跑）。"""
        try:
            import inspect

            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "include_model_judge" not in params:
            return False
        try:
            fn(include_model_judge=False)
        except Exception:
            logger.warning("记忆维护：自检本地部分跑失败。", exc_info=True)
            return False
        return True

    def _run_self_check_due(self, state, now, ran):
        """自检：本地项不依赖网络，判官项（第 9/10 项）要联网。

        - 没配探针：R-5 原有语义（到期就跑、失败记本次时间）。
        - 配了探针（错过补跑，2026-11-24，用户 补定）：到期时先
          探网——离线就只跑本地部分，判官部分挂成待跑
          （state.self_check_pending），不写 self_check_last_run
          （不许记成已尝试、更不许把下次时间推满一个周期）；
          待跑期间每 probe_interval 秒探一次网，网络一恢复立刻
          补跑完整自检，跑完才记 last_run、清待跑标记。
        """
        key = "self_check_last_run"
        fn = getattr(self._store, "run_self_check", None)
        pending = bool(state.get("self_check_pending"))
        last = state.get(key)
        due = not (
            isinstance(last, (int, float))
            and now - float(last) < self._self_check_interval
        )
        if not pending and not due:
            return
        if self._network_probe is None:
            if fn is None:
                state[key] = now
                return
            try:
                fn()
                logger.info("记忆维护：定期自检已跑完（报告见自检日志）。")
            except Exception:
                logger.warning(
                    "记忆维护：self_check 跑失败，下个间隔再试。",
                    exc_info=True,
                )
            state[key] = now
            ran["self_check"] = True
            return
        if fn is None:
            state[key] = now
            state.pop("self_check_pending", None)
            state.pop("self_check_pending_since", None)
            return
        last_probe = state.get("self_check_last_probe")
        if (
            pending
            and isinstance(last_probe, (int, float))
            and now - float(last_probe) < self._probe_interval
        ):
            return  # 待跑中，还没到下次探网时间
        try:
            online = bool(self._network_probe())
        except Exception:
            online = False  # 探针自己出错按离线算，宁可晚跑也不误报已跑
        state["self_check_last_probe"] = now
        if not online:
            if not pending:
                if self._run_self_check_local(fn):
                    ran["self_check_local"] = True
                state["self_check_pending"] = True
                state.setdefault("self_check_pending_since", now)
                logger.info(
                    "记忆维护：自检到期但离线——本地部分已跑，"
                    "判官部分挂待跑，等网络恢复补跑。"
                )
            return
        try:
            fn()
            logger.info("记忆维护：定期自检已跑完（报告见自检日志）。")
        except Exception:
            logger.warning(
                "记忆维护：self_check 跑失败，下个间隔再试。", exc_info=True
            )
            if not pending:
                state[key] = now
                ran["self_check"] = True
            # 待跑补跑失败：继续挂着，下次探网再试，不记已跑。
            return
        state[key] = now
        state.pop("self_check_pending", None)
        state.pop("self_check_pending_since", None)
        ran["self_check"] = True
        if pending and self._on_network_recovered is not None:
            try:
                self._on_network_recovered()
            except Exception:
                logger.warning("网络恢复回调失败。", exc_info=True)

    def start(self):
        """起守护线程：先补跑到期的，再按 tick 节奏巡回。重复调不重复起。"""
        if self._thread is not None:
            return self._thread

        def _loop():
            while not self._stop.is_set():
                try:
                    self.run_due()
                except Exception:
                    logger.warning("记忆维护调度一圈失败。", exc_info=True)
                wait = self._tick
                if getattr(self, "_pending_known", False):
                    # 有判官部分挂着待跑：按探网节奏醒来看网络
                    # 恢复了没有，别等满一个 tick（默认 1 小时）。
                    wait = min(wait, self._probe_interval)
                self._stop.wait(wait)

        self._thread = threading.Thread(
            target=_loop, daemon=True, name="memory-maintenance"
        )
        self._thread.start()
        return self._thread

    def _run_backup_due(self, state, now, ran):
        """备份（十二自己备份自己，2026-11-24）：每天 03:51（上海）
        一次，到期判定走 memory/drive_backup.is_backup_due（上次成功
        早于最近一个每日时点就是到期）——服务启动后第一圈 run_due
        就会把错过的那次补上，开机补跑和衰减/自检同一套路。

        断网半条照自检的模式：到期但没网时先只打包（runner
        upload=False，打包不需要网），state.backup_pending 挂账、
        不写 backup_last_success；之后每 probe_interval 探一次网，
        网络一恢复立刻补传。runner 自己保证不抛（打包/上传/验真
        失败都落在返回值里），这里再兜一层：备份出任何岔子只记
        日志，绝不许拖垮调度线程和服务主进程。
        """
        runner = self._backup_runner
        if runner is None:
            return
        pending = bool(state.get("backup_pending"))
        try:
            from memory import drive_backup

            if not drive_backup.is_backup_enabled(self._state_path.parent):
                # 备份总开关关着（用户 2026-11-24 定，缺省为关，开关
                # 是 backup_state.json 的 backup_enabled）：整项跳过
                # ——不打包、不上传、不挂 pending，只在维护状态里记
                # 一笔跳过原因，下个 tick 再查开关。
                state["backup_skip_reason"] = "disabled"
                return
            backup_state = drive_backup.load_backup_state(
                self._state_path.parent
            )
            due = drive_backup.is_backup_due(
                state, backup_state, now,
                self._backup_hour, self._backup_minute,
            )
        except Exception:
            logger.warning("备份到期判定失败，下个周期再试。", exc_info=True)
            return
        state.pop("backup_skip_reason", None)
        if not pending and not due:
            return
        if self._network_probe is None:
            self._apply_backup_result(state, now, ran, runner)
            return
        last_probe = state.get("backup_last_probe")
        if (
            pending
            and isinstance(last_probe, (int, float))
            and now - float(last_probe) < self._probe_interval
        ):
            return  # 探网节流：还没到下次探网时间
        try:
            online = bool(self._network_probe())
        except Exception:
            online = False  # 探针自己出错就当没网，宁可晚传不可误传
        state["backup_last_probe"] = now
        if not online:
            if not pending:
                try:
                    runner(upload=False)
                except Exception:
                    logger.warning("备份离线打包失败。", exc_info=True)
                state["backup_pending"] = True
                state.setdefault("backup_pending_since", now)
                ran["backup"] = True
            return
        self._apply_backup_result(state, now, ran, runner)

    def _apply_backup_result(self, state, now, ran, runner):
        """在线时跑完整备份（打包+上传+验真），按结果落状态：
        成功写 backup_last_run / backup_last_success 并清挂账；
        没成功（没密钥、上传失败、验真不过）只挂 pending，不写
        成功时间，等网络/密钥条件好了再补跑。"""
        try:
            result = runner(upload=True) or {}
        except Exception:
            logger.warning("备份 runner 抛错，记为待补跑。", exc_info=True)
            result = {}
        ran["backup"] = True
        if result.get("status") == "success":
            state["backup_last_run"] = now
            state["backup_last_success"] = now
            state.pop("backup_pending", None)
            state.pop("backup_pending_since", None)
        else:
            state["backup_pending"] = True
            state.setdefault("backup_pending_since", now)

    def _run_shadow_due(self, state, now, ran):
        """影子观察窗（G4 生产接线，2026-11-27）：每日一批，只
        观察不动手——runner（memory/curator_shadow_runner）自己
        管窗口台账、批次号与口径作废校验，这里照 decay 的套路
        只管节奏：到期才跑、跑没跑成都记本次时间下个间隔再试、
        异常只记日志绝不拖垮调度。runner 的摘要（status /
        batch_id）顺手记进维护状态，窗口细账在它自己的台账里。
        """
        runner = self._shadow_runner
        if runner is None:
            return
        key = "shadow_last_run"
        last = state.get(key)
        if isinstance(last, (int, float)) and now - float(last) < self._shadow_interval:
            return
        try:
            result = runner() or {}
            if isinstance(result, dict):
                state["shadow_last_status"] = result.get("status")
                if result.get("batch_id"):
                    state["shadow_last_batch"] = result["batch_id"]
            logger.info("记忆维护：影子观察批次已跑，结果 %s。", result)
        except Exception:
            logger.warning(
                "记忆维护：影子观察批次跑失败，下个间隔再试。",
                exc_info=True,
            )
            state["shadow_last_status"] = "error"
        state[key] = now
        ran["shadow"] = True

    def _run_autogen_due(self, state, now, ran):
        """技能生成接线（2026-12-03）：每日一批，把任务记录里
        反复干成的成套做法提炼成技能草稿（过考题的进待转正
        队列，绝不自动转正）——runner（skills/autogen_wiring）
        自己管信号聚簇、指纹去重与草稿区，这里照 shadow 的套路
        只管节奏：到期才跑、跑没跑成都记本次时间下个间隔再试、
        异常只记日志绝不拖垮调度。runner 的摘要（status 与
        计数）顺手记进维护状态，草稿细账在草稿区自己的队列
        文件里（manage.py skills 查得到）。考官不可用（没 Key/
        断线）时草稿保持待考，摘要里的 draft 数会含这部分，
        不是故障。
        """
        runner = self._autogen_runner
        if runner is None:
            return
        key = "autogen_last_run"
        last = state.get(key)
        if isinstance(last, (int, float)) and now - float(last) < self._autogen_interval:
            return
        try:
            result = runner() or {}
            if isinstance(result, dict):
                state["autogen_last_status"] = result.get("status")
                state["autogen_last_summary"] = {
                    field: result.get(field)
                    for field in (
                        "records", "signals", "generated", "examined",
                        "pending_approval", "draft", "exam_failed",
                        "rejected", "skipped_unchanged",
                    )
                }
            logger.info("记忆维护：技能生成批次已跑，结果 %s。", result)
        except Exception:
            logger.warning(
                "记忆维护：技能生成批次跑失败，下个间隔再试。", exc_info=True
            )
            state["autogen_last_status"] = "error"
        state[key] = now
        ran["autogen"] = True

    def stop(self):
        self._stop.set()


def _maintenance_interval_value(env_name, default):
    """读间隔环境变量（个数值，单位由调用方定）：没设/写错/非正数都用默认。"""
    raw = os.environ.get(env_name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    return value if value > 0 else float(default)



class _HealthcheckWakeup:
    """全身体检的服务内唤醒器（2026-11-24 并入体检时只有断网恢复
    一个触发点；同日晚补进程内定时唤醒，用户 定）。

    背景：体检跑不跑由 healthcheck.weekly() 的间隔门决定（生产
    30 天），但得有人去「问」它到期没。原来只有维护调度在断网
    挂起补跑完成时问一次——干净开机、长期不断网就永远没人问，
    月度体检等于不会自己跑。补一个进程内定时器：服务启动先问
    一次（错过补跑语义），之后每隔几小时再问一次。触发必须在
    十二自己进程里（用户 自主性规矩），不用外部计划任务。

    两个触发点（断网恢复回调、定时器）共用同一把锁：同一时刻
    最多一份体检在跑，后到的触发直接跳过。体检在后台线程跑，
    绝不阻塞聊天请求和维护调度。
    """

    def __init__(self, store, memory_dir, archive, base_url,
                 run_weekly=None, timer_interval_seconds=6 * 3600):
        self._store = store
        self._memory_dir = memory_dir
        self._archive = archive
        self._base_url = base_url
        self._run_weekly_override = run_weekly
        self._timer_interval = max(1.0, float(timer_interval_seconds))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._timer_thread = None

    def _run_weekly(self):
        if self._run_weekly_override is not None:
            self._run_weekly_override()
            return
        try:
            from healthcheck_integration import build_healthcheck

            healthcheck, _adapter = build_healthcheck(
                Path(__file__).resolve().parent.parent,
                self._archive,
                store=self._store,
                memory_dir=self._memory_dir,
                server_base_url=self._base_url,
                budget_tracker=BudgetTracker(),
            )
            result = healthcheck.weekly()
            logger.info("全身体检（服务内唤醒）：ran=%s", result.get("ran"))
        except Exception:
            logger.warning("全身体检服务内唤醒失败。", exc_info=True)

    def trigger(self, source=""):
        """非阻塞触发一次：已有体检在跑就跳过（防重入）。"""

        def _work():
            if not self._lock.acquire(blocking=False):
                logger.info(
                    "全身体检已在运行，跳过本次触发（%s）。", source)
                return
            try:
                self._run_weekly()
            finally:
                self._lock.release()

        threading.Thread(
            target=_work, daemon=True, name="healthcheck-weekly"
        ).start()

    def on_network_recovered(self):
        self.trigger("network-recovered")

    def start_timer(self):
        """启动定时唤醒线程：先查一次，之后每隔设定间隔再查一次。"""
        if self._timer_thread is not None:
            return self._timer_thread

        def _loop():
            self.trigger("startup")
            while not self._stop.wait(self._timer_interval):
                self.trigger("timer")

        self._timer_thread = threading.Thread(
            target=_loop, daemon=True, name="healthcheck-timer")
        self._timer_thread.start()
        logger.info(
            "全身体检定时唤醒已启动：每 %.0f 秒检查一次是否到期。",
            self._timer_interval)
        return self._timer_thread

    def stop_timer(self):
        self._stop.set()


def _healthcheck_wakeup(store, memory_dir, run_weekly=None,
                        timer_interval_seconds=None):
    """按 SHIER_HEALTHCHECK_CONFIG 装配全身体检唤醒器。

    环境变量内容是 JSON：{"archive": "<存档目录>", "base_url":
    "<服务地址>"}。未设置/解析失败 → 返回 None，维护调度行为与
    之前完全一致、定时器也不启动。run_weekly 与
    timer_interval_seconds 只供测试注入，生产不传。
    """
    raw = os.environ.get("SHIER_HEALTHCHECK_CONFIG")
    if not raw:
        return None
    try:
        cfg = json.loads(raw)
        archive = cfg["archive"]
        base_url = cfg.get("base_url")
    except Exception:
        logger.warning(
            "SHIER_HEALTHCHECK_CONFIG 解析失败，全身体检未启用。",
            exc_info=True,
        )
        return None
    if timer_interval_seconds is None:
        timer_interval_seconds = _maintenance_interval_value(
            "SHIER_HEALTHCHECK_TIMER_SECONDS", 6 * 3600
        )
    return _HealthcheckWakeup(
        store,
        memory_dir,
        archive,
        base_url,
        run_weekly=run_weekly,
        timer_interval_seconds=timer_interval_seconds,
    )


def _healthcheck_recovery_callback(store, memory_dir):
    """兼容旧入口：只取断网恢复回调，不启动定时器。

    正式接线走 start_memory_maintenance 里的 _healthcheck_wakeup
    （回调与定时器共用同一个唤醒器、同一把锁）。"""
    wakeup = _healthcheck_wakeup(store, memory_dir)
    return wakeup.on_network_recovered if wakeup is not None else None


def start_memory_maintenance(store):
    """给服务挂记忆维护调度（R-5）：状态文件放记忆库旁边——SQLite
    后端是账本同目录，其他后端放仓库的 memory 目录。返回调度器。"""
    ledger_path = getattr(store, "ledger_path", None)
    if ledger_path:
        state_path = Path(ledger_path).parent / "maintenance_state.json"
    else:
        state_path = (
            Path(__file__).resolve().parent.parent
            / "memory" / "maintenance_state.json"
        )
    memory_dir = state_path.parent

    def _backup_runner(upload=True):
        from memory import drive_backup

        return drive_backup.run_backup(memory_dir, allow_upload=upload)

    def _shadow_runner():
        from memory import curator_shadow_runner

        return curator_shadow_runner.run_daily_shadow_batch(
            store, memory_dir)

    # 技能生成接线（2026-12-03）：批跑器构造要碰草稿区目录，
    # 构造失败只记日志、这项任务不挂——绝不拦维护调度启动
    # （与工具层服务的挂载口径一致）。考题执行器同日接线：
    # 模型考官走 store 的整理路由（与判官共用月度账，见
    # skills/exam_executor 文件头）；考官构造失败只降级成
    # 「没配考官」（草稿落区待考），不拦批跑器挂载。
    autogen_runner = None
    try:
        from skills import autogen_wiring

        exam_executor = None
        try:
            from skills import exam_executor as _exam_executor_mod

            _organizing_router = None
            _organizing_factory = getattr(store, "organizing_router", None)
            if callable(_organizing_factory):
                _organizing_router = _organizing_factory()
            exam_executor = _exam_executor_mod.build_exam_executor(
                router=_organizing_router
            )
        except Exception:
            logger.warning(
                "技能考题执行器构造失败：草稿只落区待考。", exc_info=True
            )
        autogen_runner = autogen_wiring.make_maintenance_runner(
            exam_executor=exam_executor
        )
    except Exception:
        logger.warning(
            "技能生成接线构造失败：技能生成批次暂不挂载。", exc_info=True
        )

    healthcheck_wakeup = _healthcheck_wakeup(store, memory_dir)
    scheduler = MemoryMaintenanceScheduler(
        store,
        state_path,
        decay_interval_seconds=_maintenance_interval_value(
            "SHIER_DECAY_SWEEP_INTERVAL_HOURS", 24
        ) * 3600,
        self_check_interval_seconds=_maintenance_interval_value(
            "SHIER_SELF_CHECK_INTERVAL_DAYS", 7
        ) * 24 * 3600,
        tick_seconds=_maintenance_interval_value(
            "SHIER_MAINTENANCE_TICK_SECONDS", 3600
        ),
        network_probe=_default_network_probe,
        probe_interval_seconds=_maintenance_interval_value(
            "SHIER_MAINTENANCE_PROBE_SECONDS", 900
        ),
        backup_runner=_backup_runner,
        shadow_runner=_shadow_runner,
        shadow_interval_seconds=_maintenance_interval_value(
            "SHIER_SHADOW_INTERVAL_HOURS", 24
        ) * 3600,
        autogen_runner=autogen_runner,
        autogen_interval_seconds=_maintenance_interval_value(
            "SHIER_AUTOGEN_INTERVAL_HOURS", 24
        ) * 3600,
        on_network_recovered=(
            healthcheck_wakeup.on_network_recovered
            if healthcheck_wakeup is not None
            else None
        ),
        backup_hour=int(_maintenance_interval_value("SHIER_BACKUP_HOUR", 3)),
        backup_minute=int(
            _maintenance_interval_value("SHIER_BACKUP_MINUTE", 51)
        ),
    )
    scheduler.start()
    if healthcheck_wakeup is not None:
        healthcheck_wakeup.start_timer()
    return scheduler


def start_tool_services(store):
    """给服务挂工具层服务（工具层＋MCP 块，2026-12-01）：
    通用定时器（TimerService，状态文件放记忆库旁边，和维护调度
    同一个目录口径）＋ MCP 接入（MCPManager 读仓库根 mcp.json、
    登记外部工具、起配置热盯线程）。返回 (timer_service,
    mcp_manager)；哪件挂不上只记日志返回 None，绝不拦服务启动。"""
    if store is not None and getattr(store, "ledger_path", None):
        state_dir = Path(store.ledger_path).parent
    else:
        state_dir = Path(__file__).resolve().parent.parent / "memory"
    timer_service = None
    try:
        from tools.memory_tool import bound_memory_store
        from tools.timers import TimerService, set_timer_service

        timer_service = set_timer_service(
            TimerService(
                state_dir / "timers_state.json",
                # 定时器触发跑在守护线程里（空上下文），读不到请求
                # 线程用 ContextVar 绑的记忆库——search_memories
                # 这类 tool 载荷在定时器里恒报“记忆库没启用”
                # （letter36 评审 F7）。触发时由服务进这个上下文，
                # 把本进程的记忆库绑回触发线程。
                context_factory=lambda: bound_memory_store(store),
            )
        )
    except Exception:
        logger.warning("定时器服务启动失败：定时器工具暂不可用。", exc_info=True)
    mcp_manager = None
    try:
        from tools.mcp.bridge import MCPManager, set_mcp_manager

        mcp_manager = MCPManager()
        mcp_manager.load()
        mcp_manager.start_watcher()
        set_mcp_manager(mcp_manager)
        for name, info in mcp_manager.status().items():
            print(f"MCP 服务器 {name}：{info.get('state')}（{info.get('detail')}）", flush=True)
    except Exception:
        logger.warning("MCP 接入启动失败：外部 MCP 工具暂不可用。", exc_info=True)
    return timer_service, mcp_manager


def main(argv=None):
    """命令行入口：解析端口参数，启动服务，按 Ctrl+C 停止。"""
    parser = argparse.ArgumentParser(description="个人多模型 Agent 本地网页入口")
    parser.add_argument("--host", default=None, help="监听地址，默认只监听本机 127.0.0.1；不传时看环境变量 AGENT_WEB_HOST")
    parser.add_argument("--port", type=int, default=None, help="监听端口，默认 8000；不传时看环境变量 AGENT_WEB_PORT")
    args = parser.parse_args(argv)
    # 优先级：命令行参数 > 环境变量 > 默认值。
    env_config = ServerConfig.from_env()
    config = ServerConfig(
        host=args.host or env_config.host,
        port=args.port if args.port is not None else env_config.port,
    )
    # 先做监听地址检查：非回环地址又没配身份验证时拒绝启动。
    # 这一步放在建 mem0 之前——建 mem0 要加载 embedding 模型（约 25 秒），
    # 启动注定失败时没必要先付这个代价；检查逻辑和 create_server 里的
    # 同一条（main 里 authenticator 恒为 None），create_server 里还会再查一次。
    if not _is_loopback_host(config.host):
        print(
            f"启动失败：监听地址 {config.host} 不是本机回环地址，但没有配置身份验证函数；"
            "为防止无身份验证的局域网访问，拒绝启动。"
            "如需开放局域网，请先接上 authenticator 做身份验证。",
            file=sys.stderr, flush=True,
        )
        return 1
    # 长期记忆：常驻服务启动时建一个记忆库（只建一次），每轮提问前
    # 语义检索、回答后自动存。建不好（没 Key、记忆库坏了）时返回 None：
    # 只警告一句，服务照常启动、不带记忆运行——记忆库出问题不能把
    # 服务搞崩。建失败的具体原因，create_store 已记进日志。
    tracker = BudgetTracker()
    # 按事确认（只顶一轮，2026-12-06 用户 追加拍板）：服务重启后
    # 不许残留上一轮的事项批准——启动时把批准文件清干净。清失败
    # 只警告、不拦启动（残留记录的作用域绑着旧 task_id，新一轮
    # 对不上，不会被误用）。
    try:
        from tools.matter_approval import MatterApprovalStore, default_store_path

        cleared = MatterApprovalStore(default_store_path()).clear_all()
        if cleared:
            print(f"事项批准：清掉上一轮残留 {cleared} 条。", flush=True)
    except Exception:
        logger.warning("清事项批准残留失败：本次跳过，不拦启动。", exc_info=True)
    # 记忆库只走 memory/store_factory → memory/sqlite_store.py
    # （JSONL 账本是真相源，SQLite WAL 只做投影；mem0 后端已于
    # 2026-11-24 Step 2 彻底删除）。命令行（main.py 的“记住……”）
    # 和网页共用这一个入口。
    from memory.store_factory import create_store

    memory_store = create_store(tracker)
    if memory_store is None:
        print("⚠️ 记忆未启用，本次不带记忆运行。（原因见日志）", file=sys.stderr, flush=True)
    else:
        # Plan C + 17 号：把十二的名字、SOUL.md 和 用户 的电脑配置
        # 以“已确认”种进长期记忆（只加没有的，不覆盖已有的；失败只记日志、不拦启动）。
        try:
            seeded = memory_store.ensure_identity_memories()
            added = [
                key
                for key, outcome in (seeded or {}).items()
                if (outcome or {}).get("status") == "added"
            ]
            if added:
                print(f"长期记忆已确认：{', '.join(added)}。", flush=True)
        except Exception:
            logger.warning("种身份记忆失败：本次不带名字/SOUL 记忆启动。", exc_info=True)
        # 第一步（2026-11-10）：给时间戳功能上线之前存的老记忆补时间戳
        # （只补缺的，标记为后补，来源/可信度原样不动；失败只记日志、
        # 不拦启动；补过的下次不再补）。
        try:
            backfilled = memory_store.backfill_timestamps()
            if backfilled and backfilled > 0:
                print(f"长期记忆：给 {backfilled} 条老记忆补了时间戳。", flush=True)
        except Exception:
            logger.warning("补记忆时间戳失败：本次不补。", exc_info=True)
        # 闲置提交 + 启动恢复（2026-11-20 待定提交问题）：服务器启动时就建并
        # 启动 outbox，捞回盘上没存完的轮次——别等第一次聊天才懒建，否则
        # 重启后没人接话，落盘的轮次就没人消费、待定区也没人提交。
        try:
            memory_store.ensure_outbox_started()
        except Exception:
            logger.warning("启动后台 outbox 失败：重启后待存的轮次要等第一次聊天才恢复。", exc_info=True)
        # 嵌入模型预热（A+B 第 5 包·杂项 2）：后台线程提前加载
        # bge 模型，免得冷启动首轮检索等 21–25 秒；加载完之前
        # 查询走原懒加载、不阻塞启动，失败只记日志。
        try:
            memory_store.start_embedder_warmup()
        except Exception:
            logger.warning("嵌入模型预热没启动起来：首轮检索走懒加载。", exc_info=True)
    # 对话摘要：常驻服务启动时建一个 ConversationSummaryStore（只建一次），
    # 每轮后历史超上限就总结压缩、记一笔最近对话，开新对话/停服务时总结保存。
    # 建不好时不带摘要运行，服务照常启动。
    summary_store = None
    try:
        summary_store = ConversationSummaryStore(
            summarizer=make_deepseek_summarizer(budget_tracker=tracker)
        )
    except Exception:
        logger.warning("对话摘要未启用：建摘要库失败。", exc_info=True)
    # 会话持久化（A1，2026-12-06）：对话历史按会话键落盘
    # （memory/conversations.sqlite3），重启不丢已完成轮次；
    # 建不好时不带落盘运行（纯内存老行为），服务照常启动。
    conversation_store = None
    try:
        conversation_store = ConversationStore()
    except Exception:
        logger.warning("会话持久化未启用：建会话存储失败。", exc_info=True)
    try:
        server, _state = create_server(
            config=config,
            budget_tracker=tracker,
            memory_store=memory_store,
            summary_store=summary_store,
            conversation_store=conversation_store,
        )
    except ValueError as exc:
        # 非回环地址又没配身份验证时，create_server 会拒绝启动；
        # 这里只打印一句清楚的原因就退出，不甩一堆堆栈给用户看。
        print(f"启动失败：{exc}", file=sys.stderr, flush=True)
        return 1
    # 12 号：启动时核对一遍盘上的任务——还在 RUNNING 的改成 UNKNOWN
    # （结果未知，不悄悄重执行），过期的确认卡改成 EXPIRED；
    # 有没交代的任务时打印一句，页面上“恢复卡住的任务”入口里也能看到。
    try:
        reconciled = _state.reconcile_tasks_on_startup()
        for item in reconciled:
            print(
                f"任务没交代：{item.get('goal') or item.get('task_id')}（"
                f"{item.get('old_status')} → {item.get('new_status')}），"
                "页面上可以续跑或作废。",
                flush=True,
            )
    except Exception:
        logger.warning("启动时核对任务状态失败。", exc_info=True)
    # 38 号：启动时按保留期流转对话全文——满 30 天变摘要、满 1 年再精简。
    try:
        pruned = _state.prune_transcripts()
        for item in pruned:
            action = "全文变摘要" if item.get("action") == "full_to_summary" else "摘要再精简"
            print(
                f"对话保留期流转：{item.get('title') or item.get('conv_id')}（{action}）。",
                flush=True,
            )
    except Exception:
        logger.warning("启动时流转对话全文失败。", exc_info=True)
    # 分寸第一期 T1（自审补接线）：启动时按 30 天保留期清理过期透视单。
    try:
        pruned_traces = _state.prune_turn_traces()
        if pruned_traces:
            print(f"透视单过期清理：已删除 {pruned_traces} 条超过 30 天的记录。", flush=True)
    except Exception:
        logger.warning("启动时清理透视单失败。", exc_info=True)
    # R-5（2026-11-24）：记忆维护调度——衰减清扫每天一次、每月自检
    # 每月一次（到期才跑，上次运行时间落盘，启动时到期就补跑）。
    # 以前这两个函数没有任何调用方，记忆永远不会沉底、自检永远
    # 不出报告。调度挂不上只记日志，绝不拦服务启动。
    if memory_store is not None:
        try:
            start_memory_maintenance(memory_store)
            print("记忆维护调度已启动：衰减每天一次、自检每月一次（到期才跑）。", flush=True)
        except Exception:
            logger.warning("记忆维护调度启动失败：衰减/自检暂不自动跑。", exc_info=True)
    # 工具层＋MCP 块（2026-12-01）：通用定时器 + MCP 接入。
    # 挂不上只记日志，不拦启动；关机时在下面停掉。
    timer_service, mcp_manager = start_tool_services(memory_store)
    if timer_service is not None:
        print("定时器服务已启动。", flush=True)
    # 渠道层（2026-12-04）：总开关 SHIER_CHANNELS_ENABLED 缺省关——
    # 关着时 start_channels 返回 None、什么都不发生；开了才组装门
    # 并启动，缺凭据的门以 not_configured 缺席（见 start_channels）。
    channel_service = start_channels(_state)
    if channel_service is not None:
        print("渠道层已启动（总开关 SHIER_CHANNELS_ENABLED 已开）。", flush=True)
    print(f"本地网页入口已启动：http://{config.host}:{config.port}", flush=True)
    print("在浏览器打开上面的地址就能对话，按 Ctrl+C 停止服务。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
    # 12 号：干净关机时把还在跑的任务标成 PAUSED（和崩溃的 UNKNOWN
    # 区分开），下次启动能续跑。
    try:
        paused = _state.pause_running_tasks_on_shutdown()
        for item in paused:
            print(
                f"任务已暂停：{item.get('goal') or item.get('task_id')}，下次启动能续跑。",
                flush=True,
            )
    except Exception:
        logger.warning("关机时暂停任务失败。", exc_info=True)
    # Plan C：服务停之前把待定区里最后一轮提交——否则最后一轮
    # 永远待在内存里。撤回过的那轮在撤回时已经丢掉，不会捞回来。
    if memory_store is not None:
        try:
            memory_store.flush_pending()
        except Exception:
            logger.warning("停服务时提交待定记忆失败。", exc_info=True)
    # 对话摘要：服务停之前把当前对话总结保存，不然这段对话的尾巴就丢了。
    try:
        _state.flush_summary()
    except Exception:
        logger.warning("停服务时总结对话失败。", exc_info=True)
    # 工具层服务关机：停定时器线程、断开 MCP 连接并注销外部工具。
    if timer_service is not None:
        try:
            timer_service.stop()
        except Exception:
            logger.warning("停定时器服务失败。", exc_info=True)
    if mcp_manager is not None:
        try:
            mcp_manager.shutdown()
        except Exception:
            logger.warning("停 MCP 接入失败。", exc_info=True)
    # 渠道层关机：停掉各扇门（断连接、收线程）；没接线时跳过。
    if channel_service is not None:
        try:
            channel_service.stop()
        except Exception:
            logger.warning("停渠道层失败。", exc_info=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
