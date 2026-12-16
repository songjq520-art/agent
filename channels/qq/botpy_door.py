# channels/qq/botpy_door.py（QQ 门·botpy 传输实现，B 包 2026-12-06）
# 背景：legacy QQDoor 的传输层（channels/qq/transport.py）recv 没传
# timeout 会无限阻塞，单线程下心跳发不出去，腾讯约 128 秒关一次
# 连接（深度体检大问题 ①）。本门把网关传输换成成熟 SDK
# qq-botpy-sdk==2.4.0（PyPI 社区 fork，导入名 botpy；与官方 botpy
# 同导入名、不可共存，官方包已停更不用）：SDK 里心跳是独立
# asyncio.Task、有 ACK 超时检测、Resume 与 SessionStore 落盘，
# 正是处方要的形状。legacy QQDoor 保留不删（回退路径）。
#
# 契约与 legacy 完全一致（Door：start/stop/health/send/on_message），
# health() 的键名口径不许变（door/ok/connected/session/detail）。
# 白名单/配对不在门里：SDK 收到的消息翻成与 legacy
# QQDoor._to_inbound 完全同构的 InboundMessage，走同一个 on_message
# 回调进门框（channels/frame.py），一字不绕。
#
# 线程/队列设计（为什么这么绕）：
#   - SDK 事件循环跑在专用线程（_loop_thread）里，Client 只活在
#     那个线程/循环里（botpy.Client 在构造时绑定事件循环）。
#   - SDK 的 on_message 回调只做「翻译 + 入队」（queue.Queue），
#     立刻返回——绝不在事件循环里直接调门框 on_message：门框处理
#     一条消息要调主服务（大模型，可能几十秒），堵住事件循环就
#     等于把心跳任务饿死，正是 legacy 的病根。独立消费线程
#     （_consumer_thread）从队列取消息再调门框，堵也只堵它自己。
#   - send() 从任意线程调：用 run_coroutine_threadsafe 把 SDK 的
#     api 协程投回事件循环执行并等结果。

import asyncio
import logging
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import botpy
from botpy.flags import Intents
from botpy.storage import JsonFileKVStore, KVSessionStore

from channels.contract import Door
from channels.message import InboundMessage
from channels.qq.adapter import _MENTION_RE, split_qq_message

logger = logging.getLogger("channels.qq.botpy")

# Session 落盘目录缺省值：仓库 data/ 下（不进 git 的运行数据区），
# 可用环境变量 SHIER_QQ_BOTPY_SESSION_DIR 覆盖，或构造时传 session_dir。
DEFAULT_SESSION_DIR = Path("data/qq_botpy_session")
SESSION_DIR_ENV = "SHIER_QQ_BOTPY_SESSION_DIR"

_SEND_TIMEOUT_SECONDS = 30.0


def _session_dir_from_env(environ=None):
    env = os.environ if environ is None else environ
    raw = env.get(SESSION_DIR_ENV, "").strip()
    return Path(raw) if raw else DEFAULT_SESSION_DIR


def botpy_message_to_inbound(msg):
    """把 SDK 的消息对象翻成内部 InboundMessage。

    与 legacy QQDoor._to_inbound 逐字段同构（source / chat_type /
    sender_id / target_id / text 去 @ 标记 / platform_msg_id /
    time 优先平台时间）。支持两种 SDK 消息形状：
      - fork 的统一消息（Client.on_message 收到的
        botpy.protocol.InboundMessage，带 reply_target）——生产路径；
      - botpy.message.C2CMessage / GroupMessage（带 author /
        group_openid 属性）——兜底形状。
    认不出的场景（频道消息等本门没开的 intent）返回 None。
    """
    raw = {}
    timestamp = None
    if hasattr(msg, "reply_target"):
        scope = msg.reply_target.scope
        if scope not in ("c2c", "group"):
            return None
        raw = dict(msg.raw or {})
        sender = msg.author_id or ""
        target = (msg.reply_target.target_id or "") if scope == "group" else sender
        text = _MENTION_RE.sub("", msg.content or "").strip()
        platform_msg_id = msg.id or ""
        timestamp = msg.timestamp
    elif hasattr(msg, "author"):
        author = msg.author
        raw = {
            "id": getattr(msg, "id", ""),
            "content": getattr(msg, "content", ""),
            "timestamp": getattr(msg, "timestamp", ""),
        }
        text = _MENTION_RE.sub("", msg.content or "").strip()
        platform_msg_id = msg.id or ""
        timestamp = msg.timestamp
        if getattr(msg, "group_openid", None):
            scope = "group"
            sender = getattr(author, "member_openid", "") or ""
            target = msg.group_openid or ""
        else:
            scope = "c2c"
            sender = getattr(author, "user_openid", "") or ""
            target = sender
    else:
        return None
    msg_time = timestamp or datetime.now(timezone.utc).isoformat()
    return InboundMessage(
        id=uuid.uuid4().hex,
        source=f"qq/{scope}",
        type="shier.message.received",
        time=msg_time,
        channel="qq",
        chat_type=scope,
        sender_id=sender,
        target_id=target,
        text=text,
        platform_msg_id=platform_msg_id,
        raw=raw,
    )


class BotpyDoor(Door):
    """QQ 门（botpy 传输）：与 QQDoor 同契约的并行实现。"""

    name = "qq"
    capabilities = {"text": True, "media": False}

    def __init__(self, config, on_message=None, session_dir=None,
                 client_factory=None):
        super().__init__()
        self._config = config
        if on_message is not None:
            self.on_message = on_message
        self._session_dir = (
            Path(session_dir) if session_dir else _session_dir_from_env()
        )
        # client_factory(door) -> botpy.Client 形状的对象（测试注入点）。
        self._client_factory = client_factory or self._default_client_factory
        self._client = None
        self._loop = None
        self._loop_thread = None
        self._consumer_thread = None
        self._inbound_queue = queue.Queue()
        self._stop_event = threading.Event()
        self._ready = False
        self._last_error = None

    # ---------- SDK 侧回调（在 SDK 事件循环线程里跑，只投递） ----------

    def _enqueue_sdk_message(self, sdk_msg):
        """SDK on_message 的落点：翻译 + 入队，立刻返回，不跑业务。"""
        try:
            inbound = botpy_message_to_inbound(sdk_msg)
        except Exception:
            logger.exception("botpy 门翻译 SDK 消息失败，丢弃该条")
            return
        if inbound is not None:
            self._inbound_queue.put(inbound)

    def _note_ready(self):
        self._ready = True

    def _consume_loop(self):
        """消费线程：从队列取消息交给门框（堵在这里不影响心跳）。"""
        while not self._stop_event.is_set():
            try:
                inbound = self._inbound_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._emit(inbound)
            except Exception:
                logger.exception("botpy 门投递消息给门框失败")

    # ---------- Client 构造 ----------

    def _default_client_factory(self, door):
        door_ref = door

        class _DoorClient(botpy.Client):
            async def on_message(self, message):
                door_ref._enqueue_sdk_message(message)

            async def on_ready(self):
                door_ref._note_ready()

            async def on_resumed(self):
                door_ref._note_ready()

        self._session_dir.mkdir(parents=True, exist_ok=True)
        session_store = KVSessionStore(
            JsonFileKVStore(str(self._session_dir))
        )
        return _DoorClient(
            intents=Intents(public_messages=True),
            is_sandbox=self._config.sandbox,
            bot_log=False,
            ext_handlers=False,
            session_store=session_store,
        )

    # ---------- 事件循环线程（监督重连） ----------

    def _run_loop(self):
        """监督循环：Client 退出而门没停，就按退避重建 Client。

        为什么门要自己监督：qq-botpy-sdk 2.4.0 的内部重连只在
        「接收循环里异常/on_closed 内联排队」一条路上可靠——回环
        实测（tests/test_channel_qq_botpy_loopback_20261206.py）：
        网关干净地发 close 帧时，它的接收循环查到连接已关闭就
        直接 break、不调 on_closed，start() 随即返回、Client
        自关；ACK 超时路径也有竞态（心跳任务排的重连要睡 1 秒，
        接收循环先退出、multi_run 见队列空就收工）。TCP 硬断
        （异常路径）则重连+Resume 完全正常。所以门按契约「断线
        重连是门自己的责任」兜底：start() 退出 ≠ 门停，重建
        Client 再来；session 落盘在 KV store 里，新 Client 启动
        时 SDK 自己加载并 Resume，会话不丢。
        """
        backoff = 1.0
        while not self._stop_event.is_set():
            client = None
            try:
                client = self._client_factory(self)
                self._client = client
                self._loop = client.loop
                client.loop.run_until_complete(
                    client.start(
                        self._config.app_id, self._config.app_secret
                    )
                )
                if not self._stop_event.is_set():
                    logger.warning(
                        "botpy Client 已退出（SDK 内部重连未兜住），"
                        "%.0f 秒后由门重建", backoff,
                    )
            except Exception as exc:  # 起不来不许拖垮渠道层：health 如实报
                self._last_error = exc
                logger.exception("botpy 门事件循环异常退出：%s", exc)
            finally:
                self._ready = False
                if client is not None:
                    self._close_client_quietly(client)
            if self._stop_event.wait(backoff):
                break
            backoff = min(backoff * 2, 30.0)

    @staticmethod
    def _close_client_quietly(client):
        try:
            if not client.is_closed():
                client.loop.run_until_complete(client.close())
        except Exception:
            logger.debug("botpy 门重建前关闭旧 Client 失败", exc_info=True)

    # ---------- 契约：start / stop / health ----------

    def start(self):
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._config.require_credentials()
        self._stop_event.clear()
        self._consumer_thread = threading.Thread(
            target=self._consume_loop, name="channel-qq-botpy-consumer",
            daemon=True,
        )
        self._consumer_thread.start()
        self._loop_thread = threading.Thread(
            target=self._run_loop, name="channel-qq-botpy-loop", daemon=True
        )
        self._loop_thread.start()

    def stop(self):
        self._stop_event.set()
        client, loop = self._client, self._loop
        if client is not None and loop is not None and loop.is_running():
            try:
                fut = asyncio.run_coroutine_threadsafe(client.close(), loop)
                fut.result(timeout=5)
            except Exception:
                logger.warning("botpy 门关闭 Client 超时/失败，强制停循环",
                               exc_info=True)
                loop.call_soon_threadsafe(loop.stop)
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=5)
            self._loop_thread = None
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=5)
            self._consumer_thread = None
        self._client = None
        self._loop = None
        self._ready = False

    def health(self):
        running = self._loop_thread is not None and self._loop_thread.is_alive()
        client = self._client
        connected = False
        session = False
        if running and client is not None:
            try:
                connected = not client.is_closed()
            except Exception:
                connected = False
            conn = getattr(client, "_connection", None)
            if conn is not None:
                try:
                    session = bool(conn.is_ready)
                except Exception:
                    session = False
            else:
                session = bool(self._ready)
        if session:
            detail = "已连接且会话已建立（botpy）"
        elif connected:
            detail = "已连接网关，等待会话建立（botpy）"
        elif running:
            detail = "未连接（重连中或启动中）（botpy）"
        elif self._last_error is not None:
            detail = f"事件循环已退出：{self._last_error}"
        else:
            detail = "未启动（botpy）"
        return {
            "door": self.name,
            "ok": session,
            "connected": connected,
            "session": session,
            "detail": detail,
        }

    # ---------- 发消息（SDK api，投回事件循环执行） ----------

    def send(self, outbound):
        client, loop = self._client, self._loop
        if client is None or loop is None or not loop.is_running():
            raise RuntimeError("botpy 门未启动，无法发消息")
        data = {}
        seq = 1
        for part in split_qq_message(outbound.text):
            if outbound.chat_type == "group":
                coro = client.api.post_group_message(
                    group_openid=outbound.target_id,
                    content=part,
                    msg_id=outbound.reply_to_msg_id or None,
                    msg_seq=seq,
                )
            else:
                coro = client.api.post_c2c_message(
                    openid=outbound.target_id,
                    content=part,
                    msg_id=outbound.reply_to_msg_id or None,
                    msg_seq=seq,
                )
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            data = fut.result(timeout=_SEND_TIMEOUT_SECONDS)
            seq += 1
        return data
