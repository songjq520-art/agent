# channels/qq/adapter.py（QQ 门：官方 QQ Bot API 适配器）
# 职责（门只干这三件事，规矩在门框层 channels/frame.py）：
#   1. 连平台：拿 access_token → 问网关地址 → WebSocket 连接 →
#      Identify 鉴权 → 按 Hello 给的间隔发心跳；
#   2. 收：网关 Dispatch 的 C2C_MESSAGE_CREATE / GROUP_AT_MESSAGE_CREATE
#      翻成内部 InboundMessage，交给门框（on_message 回调）；
#   3. 发：OutboundMessage 按 REST 接口发回去（私聊 /v2/users/{openid}/
#      messages，群聊 /v2/groups/{group_openid}/messages），被动回复
#      带上原消息 id（msg_id）。
# 断线重连：连接断了或收到 op 7 / op 9 时抛 ReconnectNeeded，
# run() 按退避（1→2→4→…→60 秒封顶）重连；有 session 时优先
# Resume（op 6）续会话，续不上再重新 Identify。
# HTTP 和传输层都可注入：测试用假 HTTP + MockTransport 离线跑全链路。

import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone

from channels.contract import Door
from channels.message import InboundMessage
from channels.qq.config import TOKEN_URL
from channels.qq.transport import TransportClosed, WebSocketTransport

logger = logging.getLogger("channels.qq")

# 网关 opcode（官方协议）：
OP_DISPATCH = 0
OP_HEARTBEAT = 1
OP_IDENTIFY = 2
OP_RESUME = 6
OP_RECONNECT = 7
OP_INVALID_SESSION = 9
OP_HELLO = 10
OP_HEARTBEAT_ACK = 11

# intent：群聊 + 私聊事件（GROUP_AND_C2C_EVENT，第 25 位）。
INTENT_GROUP_AND_C2C = 1 << 25

EVENT_C2C = "C2C_MESSAGE_CREATE"
EVENT_GROUP = "GROUP_AT_MESSAGE_CREATE"
EVENT_READY = "READY"

# 群聊正文里 @机器人 的标记（<@!xxxxx>），翻成内部消息时去掉。
_MENTION_RE = re.compile(r"<@!?\w+>")

# 分条阈值（A6c，2026-12-06）：一条 QQ 消息最多发这么多字，超了
# 分条顺序发。QQ 官方文本消息的硬上限远大于此（数千字量级），
# 1000 字是聊天机器人业界常用的分条量级——手机上一屏能读完、
# 不刷屏，也给围栏补全（关/开各一行）留了余量。
QQ_SPLIT_LIMIT_CHARS = 1000

_SENTENCE_ENDS = "。！？；"


def _fence_state_after(text, in_fence, opener):
    """扫一遍 text 里的围栏行，返回扫完后的 (in_fence, opener)。"""
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_fence:
                in_fence, opener = False, None
            else:
                in_fence, opener = True, stripped
    return in_fence, opener


def split_qq_message(text, limit=QQ_SPLIT_LIMIT_CHARS):
    """把长文本切成 ≤limit 的若干条（A6c）。

    切点优先级：段落/换行 > 句末 > 硬切。代码围栏不能切坏：切点
    落在围栏里时，前一条末尾补一行 ``` 闭合、后一条开头重开
    围栏（带原语言标记）。短文本原样一条返回。
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    text = text or ""
    if len(text) <= limit:
        return [text]
    parts = []
    rest = text
    in_fence = False
    opener = None
    close_suffix = "\n```"
    while len(rest) > limit:
        window = rest[:limit]
        # 候选切点：(content_end, resume_start)。换行候选取窗口里
        # 最后一个换行符所在的整段连续换行（段落分隔 \n\n 也在
        # 里面），整段被切点吞掉、分条之间不再补分隔符。
        nl_cand = None
        nl = window.rfind("\n")
        if nl > 0:
            start = nl
            while start > 0 and window[start - 1] == "\n":
                start -= 1
            end = nl + 1
            while end < len(window) and window[end] == "\n":
                end += 1
            if start > 0:
                nl_cand = (start, end)
        sent = max(window.rfind(c) for c in _SENTENCE_ENDS)
        sent_cand = (sent + 1, sent + 1) if sent > 0 else None
        # 优先级：段落/换行切点够长（≥半条）时优先用它——分隔符
        # 被切点整段吞掉，分条按原分隔符拼回去与原文等价；不够
        # 长时才用句末切点（句末后的半句留在下一条里、顺序不乱）。
        if nl_cand is not None and nl_cand[0] >= limit // 2:
            content_end, resume = nl_cand
        elif sent_cand is not None:
            content_end, resume = sent_cand
        elif nl_cand is not None:
            content_end, resume = nl_cand
        else:
            content_end, resume = limit, limit
        part = rest[:content_end]
        now_in_fence, now_opener = _fence_state_after(part, in_fence, opener)
        if now_in_fence:
            candidate_next_rest = now_opener + "\n" + rest[resume:]
            trailing_empty_fence = (
                now_opener is not None
                and part.split("\n")[-1].strip() == now_opener
            )
            # 若本片末尾刚好落在一个刚打开但无正文的围栏头行上，且前面有普通文本，
            # 退回到该围栏头行之前切开，避免发出空代码块。
            handled_trailing = False
            if trailing_empty_fence and part.strip() != now_opener:
                prev_nl = part.rfind("\n")
                if prev_nl > 0:
                    cut_end = prev_nl
                    while cut_end > 0 and part[cut_end - 1] == "\n":
                        cut_end -= 1
                    if cut_end > 0:
                        part = rest[:cut_end]
                        next_rest = rest[prev_nl + 1:]
                        next_in_fence, next_opener = _fence_state_after(
                            part, in_fence, opener
                        )
                        if next_in_fence:
                            part = part + close_suffix
                            next_rest = next_opener + "\n" + next_rest
                            next_in_fence, next_opener = False, None
                        handled_trailing = True
            if not handled_trailing:
                if (
                    len(candidate_next_rest) >= len(rest)
                    or part.strip() == now_opener
                ):
                    # P0-1：切点仅落到围栏头行或重开后 rest 未缩短时，强制硬切进正文
                    first_nl = rest.find("\n")
                    opener_prefix_end = (
                        first_nl + 1
                        if (
                            first_nl != -1
                            and rest[:first_nl].strip() == now_opener
                        )
                        else 0
                    )
                    min_hard_end = (
                        opener_prefix_end + 1
                        if opener_prefix_end > 0
                        else len(now_opener) + 2
                    )
                    if limit >= min_hard_end:
                        hard_end = max(min_hard_end, limit - len(close_suffix))
                        hard_end = min(hard_end, len(rest) - 1)
                        hard_part = rest[:hard_end]
                        hard_in_fence, hard_opener = _fence_state_after(
                            hard_part, in_fence, opener
                        )
                        if hard_in_fence:
                            part = hard_part + close_suffix
                            next_rest = hard_opener + "\n" + rest[hard_end:]
                            next_in_fence, next_opener = False, None
                        else:
                            part = hard_part
                            next_rest = rest[hard_end:]
                            next_in_fence, next_opener = (
                                hard_in_fence,
                                hard_opener,
                            )
                    else:
                        # 极小 limit 连围栏头+1 字都装不下：放弃自动重开，直接硬切推进
                        part = rest[:limit]
                        next_rest = rest[limit:]
                        next_in_fence, next_opener = False, None
                else:
                    # 切点在围栏里：本条补闭合，下一条重开围栏。
                    part = part + close_suffix
                    next_rest = candidate_next_rest
                    next_in_fence, next_opener = False, None
        else:
            next_rest = rest[resume:]
            next_in_fence, next_opener = now_in_fence, now_opener

        # 单调递减兜底：从数学上保证每轮 rest 严格缩短，杜绝死循环
        if len(next_rest) >= len(rest):
            part = rest[:limit]
            next_rest = rest[limit:]
            next_in_fence, next_opener = False, None

        parts.append(part)
        rest = next_rest
        in_fence, opener = next_in_fence, next_opener
    if rest:
        parts.append(rest)
    return parts


class ReconnectNeeded(Exception):
    """当前连接不能用了，需要重连（run() 捕获后按退避重连）。"""


class QQDoor(Door):
    """QQ 门：万能适配器契约（channels/contract.py）的第一个实现。"""

    name = "qq"
    # 本轮只支持文本；QQ 官方有文件/图片上传接口，媒体二期再接，
    # 接之前 capabilities 如实写 False（契约规矩）。
    capabilities = {"text": True, "media": False}

    def __init__(self, config, http=None, transport_factory=None,
                 clock=None, on_message=None):
        super().__init__()
        self._config = config
        self._http = http  # None 时延迟导入 requests
        self._transport_factory = transport_factory or WebSocketTransport
        self._clock = clock or time.monotonic
        if on_message is not None:
            self.on_message = on_message  # 回调：门框的 receive(door, inbound)
        self._stop_event = None
        self._thread = None
        self._transport = None
        self._access_token = None
        self._token_expires_at = 0.0
        self._session_id = None
        self._last_seq = None
        self._heartbeat_interval = 45.0
        self._last_heartbeat_at = 0.0

    # ---------- HTTP ----------

    def _requests(self):
        if self._http is None:
            import requests

            self._http = requests
        return self._http

    def _auth_headers(self):
        return {
            "Authorization": f"QQBot {self.fetch_access_token()}",
            "Content-Type": "application/json",
        }

    def fetch_access_token(self):
        """拿 access_token（缓存到过期前；官方接口 bots.qq.com）。"""
        now = time.time()
        if self._access_token and now < self._token_expires_at - 60:
            return self._access_token
        self._config.require_credentials()
        resp = self._requests().post(
            TOKEN_URL,
            json={
                "appId": self._config.app_id,
                "clientSecret": self._config.app_secret,
            },
            timeout=15,
        )
        data = resp.json()
        token = data.get("access_token")
        if not token:
            raise RuntimeError(f"QQ 门拿 access_token 失败：{data}")
        self._access_token = token
        self._token_expires_at = now + int(data.get("expires_in", 7200))
        return token

    def fetch_gateway_url(self):
        resp = self._requests().get(
            f"{self._config.api_base}/gateway",
            headers=self._auth_headers(),
            timeout=15,
        )
        data = resp.json()
        url = data.get("url")
        if not url:
            raise RuntimeError(f"QQ 门拿网关地址失败：{data}")
        return url

    # ---------- 连接与协议 ----------

    def connect(self):
        """连上网关（真正的鉴权在收到 Hello 后由 process_one 完成）。"""
        url = self.fetch_gateway_url()
        self._transport = self._transport_factory()
        self._transport.connect(url)
        logger.info("QQ 门已连接网关：%s", url)

    def _send_identify(self):
        self._transport.send_json({
            "op": OP_IDENTIFY,
            "d": {
                "token": f"QQBot {self.fetch_access_token()}",
                "intents": INTENT_GROUP_AND_C2C,
                "shard": [0, 1],
                "properties": {"$os": "linux", "$device": "shier"},
            },
        })

    def _send_resume(self):
        self._transport.send_json({
            "op": OP_RESUME,
            "d": {
                "token": f"QQBot {self.fetch_access_token()}",
                "session_id": self._session_id,
                "seq": self._last_seq,
            },
        })

    def maybe_heartbeat(self):
        """到点了就发心跳（run 循环里反复调；测试可直接调）。"""
        if self._transport is None:
            return
        now = self._clock()
        if now - self._last_heartbeat_at >= self._heartbeat_interval:
            self._transport.send_json({"op": OP_HEARTBEAT, "d": self._last_seq})
            self._last_heartbeat_at = now

    def process_one(self):
        """读一帧并处理。返回 True 表示读到了帧；连接断开抛
        TransportClosed，服务端要求重连抛 ReconnectNeeded。"""
        payload = self._transport.recv_json()
        op = payload.get("op")
        if op == OP_HELLO:
            interval_ms = payload.get("d", {}).get("heartbeat_interval", 45000)
            self._heartbeat_interval = interval_ms / 1000.0
            self._last_heartbeat_at = self._clock()
            if self._session_id:
                self._send_resume()
            else:
                self._send_identify()
        elif op == OP_DISPATCH:
            self._last_seq = payload.get("s", self._last_seq)
            self._handle_dispatch(payload.get("t", ""), payload.get("d", {}))
        elif op == OP_HEARTBEAT:
            self._last_heartbeat_at = 0.0  # 服务端催心跳：下次 maybe 立刻发
            self.maybe_heartbeat()
        elif op == OP_HEARTBEAT_ACK:
            pass
        elif op == OP_RECONNECT:
            raise ReconnectNeeded("服务端要求重连（op 7）")
        elif op == OP_INVALID_SESSION:
            self._session_id = None
            self._last_seq = None
            raise ReconnectNeeded("会话失效（op 9），重连后重新 Identify")
        return True

    def _handle_dispatch(self, event_type, d):
        if event_type == EVENT_READY:
            self._session_id = d.get("session_id")
            logger.info("QQ 门会话已建立：%s", self._session_id)
            return
        if event_type not in (EVENT_C2C, EVENT_GROUP):
            return
        inbound = self._to_inbound(event_type, d)
        if inbound is not None:
            self._emit(inbound)

    def _to_inbound(self, event_type, d):
        author = d.get("author", {}) or {}
        text = _MENTION_RE.sub("", d.get("content", "") or "").strip()
        msg_time = d.get("timestamp") or datetime.now(timezone.utc).isoformat()
        if event_type == EVENT_C2C:
            sender = author.get("user_openid", "")
            return InboundMessage(
                id=uuid.uuid4().hex,
                source="qq/c2c",
                type="shier.message.received",
                time=msg_time,
                channel=self.name,
                chat_type="c2c",
                sender_id=sender,
                target_id=sender,
                text=text,
                platform_msg_id=d.get("id", ""),
                raw=d,
            )
        sender = author.get("member_openid", "")
        group_openid = d.get("group_openid", "")
        return InboundMessage(
            id=uuid.uuid4().hex,
            source="qq/group",
            type="shier.message.received",
            time=msg_time,
            channel=self.name,
            chat_type="group",
            sender_id=sender,
            target_id=group_openid,
            text=text,
            platform_msg_id=d.get("id", ""),
            raw=d,
        )

    # ---------- 发消息（REST） ----------

    def send(self, outbound):
        """把 OutboundMessage 按 QQ 的 REST 接口发出去。

        长文本先分条（split_qq_message，A6c）再顺序发：被动回复
        的 msg_id 每条都带同一个（现行实现就是同一 msg_id 可多次
        被动回复，不改成主动消息——主动消息有条数限制）。
        返回最后一条的响应数据。
        """
        if outbound.chat_type == "group":
            url = (
                f"{self._config.api_base}/v2/groups/"
                f"{outbound.target_id}/messages"
            )
        else:
            url = (
                f"{self._config.api_base}/v2/users/"
                f"{outbound.target_id}/messages"
            )
        data = {}
        for part in split_qq_message(outbound.text):
            body = {"content": part, "msg_type": 0}
            if outbound.reply_to_msg_id:
                body["msg_id"] = outbound.reply_to_msg_id
            resp = self._requests().post(
                url, json=body, headers=self._auth_headers(), timeout=15
            )
            data = resp.json() if resp.content else {}
            if getattr(resp, "status_code", 200) >= 300:
                raise RuntimeError(
                    f"QQ 门发消息失败（{resp.status_code}）：{data}"
                )
        return data

    # ---------- 契约：start / stop / health ----------

    def start(self):
        """非阻塞启动：自己起线程跑 run()（断线重连在 run 里）。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self.run,
            kwargs={"stop_event": self._stop_event},
            name="channel-qq",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._close_transport()

    def health(self):
        connected = self._transport is not None
        session = self._session_id is not None
        running = self._thread is not None and self._thread.is_alive()
        if session:
            detail = "已连接且会话已建立"
        elif connected:
            detail = "已连接网关，等待会话建立"
        elif running:
            detail = "未连接（重连中或启动中）"
        else:
            detail = "未启动"
        return {
            "door": self.name,
            "ok": session,
            "connected": connected,
            "session": session,
            "detail": detail,
        }

    # ---------- 主循环（断线重连） ----------

    def run(self, stop_event=None, max_backoff=60.0):
        """常驻循环：连接 → 收帧/心跳 → 断了按退避重连，直到 stop_event。

        如实说明（A+B 第 5 包对齐，2026-12-06）：legacy 的
        WebSocketTransport.recv() 是无超时的阻塞调用——没有短超时
        轮询这回事，一帧没到就一直等到帧来或连接断开（断开抛
        TransportClosed 才走下面的重连）。心跳靠每帧处理完顺带
        检查（maybe_heartbeat），所以长时间没帧时心跳发送和
        stop_event 的响应都会等到下一帧或断线，别按「轮询」理解。
        """
        backoff = 1.0
        while stop_event is None or not stop_event.is_set():
            try:
                if self._transport is None:
                    self.connect()
                self.process_one()
                self.maybe_heartbeat()
                backoff = 1.0
            except TransportClosed:
                logger.warning("QQ 门连接断开，%.0f 秒后重连", backoff)
                self._close_transport()
                if not self._sleep(backoff, stop_event):
                    break
                backoff = min(backoff * 2, max_backoff)
            except ReconnectNeeded as exc:
                logger.warning("QQ 门重连：%s", exc)
                self._close_transport()
                if not self._sleep(backoff, stop_event):
                    break
                backoff = min(backoff * 2, max_backoff)

    def _close_transport(self):
        if self._transport is not None:
            try:
                self._transport.close()
            finally:
                self._transport = None

    @staticmethod
    def _sleep(seconds, stop_event):
        if stop_event is None:
            time.sleep(seconds)
            return True
        return not stop_event.wait(seconds)
