# memory/conversation_store.py（按会话分键的对话持久化：A+B 根治第 1 包 A1）
# 作用：把对话历史从「进程内全局单列表」改成「按会话键落盘的
# SQLite 存储」，服务重启、进程被杀都不丢已完成的轮次；不同渠道、
# 不同人、群与私聊各聊各的，历史互不可见。
# 设计（2026-12-06，借鉴 CowAgent 的会话模型，两表）：
#   sessions(conversation_key PK, channel, chat_type, chat_id,
#            sender_id, summary, summary_upto_seq, last_active,
#            msg_count, created_at)
#   messages(id, conversation_key, seq, role, content_json, ts,
#            UNIQUE(conversation_key, seq))
# 会话键（per-channel-peer）：
#   私聊 f"{channel}:dm:{sender_id}"、群聊 f"{channel}:group:{chat_id}"、
#   网页 f"web:conv:{conversation_id}"（还没有 id 时 "web:dm:local"）。
# 摘要只记梗概：原文永远留在 messages 表里不删，summary_upto_seq
# 标记「摘要已经覆盖到哪一条」，恢复上下文时给「摘要 + 它之后的
# 最近 N 轮」。
# DB 默认放 memory/conversations.sqlite3——.gitignore 的
# memory/*.sqlite3* 已覆盖，不会进 git。测试用 db_path 指临时目录。
# 线程：内部一把锁串行化（调用方 ChatState 本来也有锁，这里再兜一层，
# 后台线程/渠道线程同时写也不会打架）。

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("agent")

# 恢复上下文时带回的最近轮数（一轮 = 一问一答 2 条）：摘要之后的消息
# 全带回容易把上下文撑爆，只带最近 10 轮，更早的靠摘要兜底。
DEFAULT_RECENT_ROUNDS = 10

WEB_DEFAULT_KEY = "web:dm:local"


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def conversation_key(channel, chat_type, sender_id=None, chat_id=None,
                     target_id=None):
    """按渠道/场景拼会话键：群聊按群分、私聊按人分。"""
    if chat_type == "group":
        ident = chat_id or target_id or ""
        return f"{channel}:group:{ident}"
    return f"{channel}:dm:{sender_id or ''}"


def web_conversation_key(conv_id):
    """网页的现有 conversation 标识映射成同格式键。"""
    if conv_id:
        return f"web:conv:{conv_id}"
    return WEB_DEFAULT_KEY


def key_for_inbound(inbound):
    """从渠道统一消息（channels/message.py 的 InboundMessage）算会话键。

    群聊的 chat_id 取 target_id（群 openid）；私聊按 sender_id 分人。
    """
    return conversation_key(
        inbound.channel,
        inbound.chat_type,
        sender_id=inbound.sender_id,
        chat_id=inbound.target_id if inbound.chat_type == "group" else None,
        target_id=inbound.target_id,
    )


def session_meta_for_inbound(inbound):
    """从 InboundMessage 抽会话元数据（写进 sessions 表用）。"""
    return {
        "channel": inbound.channel,
        "chat_type": inbound.chat_type,
        "chat_id": inbound.target_id if inbound.chat_type == "group" else "",
        "sender_id": inbound.sender_id,
    }


class ConversationStore:
    """会话 + 消息两表的 SQLite 存储（见文件头）。"""

    def __init__(self, db_path=None, recent_rounds=DEFAULT_RECENT_ROUNDS):
        if db_path is None:
            db_path = os.environ.get("AGENT_CONVERSATION_DB")
        self.db_path = (
            Path(db_path)
            if db_path
            else Path(__file__).resolve().parent / "conversations.sqlite3"
        )
        self.recent_rounds = recent_rounds
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._tx() as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    conversation_key TEXT PRIMARY KEY,
                    channel TEXT NOT NULL DEFAULT '',
                    chat_type TEXT NOT NULL DEFAULT '',
                    chat_id TEXT NOT NULL DEFAULT '',
                    sender_id TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    summary_upto_seq INTEGER NOT NULL DEFAULT 0,
                    last_active TEXT NOT NULL DEFAULT '',
                    msg_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_key TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL DEFAULT '',
                    content_json TEXT NOT NULL DEFAULT '{}',
                    ts TEXT NOT NULL DEFAULT '',
                    UNIQUE(conversation_key, seq)
                )
                """
            )

    @contextmanager
    def _tx(self):
        """持锁执行事务：正常退出提交，任何异常自动回滚（P0-5）。"""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                try:
                    if self._conn is not None and self._conn.in_transaction:
                        self._conn.rollback()
                except Exception:
                    pass
                raise

    def close(self):
        """幂等关闭数据库连接，释放 Windows WAL 文件句柄（P0-5）。"""
        with self._lock:
            conn = getattr(self, "_conn", None)
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except Exception:
                    pass
                try:
                    conn.close()
                finally:
                    self._conn = None

    # ---------- 会话 ----------

    def ensure_session(self, key, meta=None):
        """保证 sessions 里有这条会话（没有就建，元数据只补空缺）。"""
        meta = meta or {}
        now = _now_iso()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions (conversation_key, channel, chat_type,
                                      chat_id, sender_id, created_at,
                                      last_active)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_key) DO UPDATE SET
                    channel = CASE WHEN sessions.channel = ''
                                   THEN excluded.channel ELSE sessions.channel END,
                    chat_type = CASE WHEN sessions.chat_type = ''
                                     THEN excluded.chat_type ELSE sessions.chat_type END,
                    chat_id = CASE WHEN sessions.chat_id = ''
                                   THEN excluded.chat_id ELSE sessions.chat_id END,
                    sender_id = CASE WHEN sessions.sender_id = ''
                                     THEN excluded.sender_id ELSE sessions.sender_id END
                """,
                (
                    key,
                    meta.get("channel") or "",
                    meta.get("chat_type") or "",
                    meta.get("chat_id") or "",
                    meta.get("sender_id") or "",
                    now,
                    now,
                ),
            )

    def get_session(self, key):
        """取一条会话记录（dict），没有时返回 None。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE conversation_key = ?", (key,)
            ).fetchone()
        return dict(row) if row is not None else None

    def rename_session(self, old_key, new_key):
        """把一条会话改名（网页会话拿到正式 conversation id 时用）。

        新键还不存在时直接改名；已存在时把旧会话的消息接在新会话
        后面（seq 顺延）、旧会话行删掉，摘要以新会话的为准。
        """
        if not old_key or not new_key or old_key == new_key:
            return False
        with self._tx() as conn:
            old = conn.execute(
                "SELECT 1 FROM sessions WHERE conversation_key = ?", (old_key,)
            ).fetchone()
            if old is None:
                return False
            new = conn.execute(
                "SELECT 1 FROM sessions WHERE conversation_key = ?", (new_key,)
            ).fetchone()
            if new is None:
                conn.execute(
                    "UPDATE sessions SET conversation_key = ? "
                    "WHERE conversation_key = ?",
                    (new_key, old_key),
                )
                conn.execute(
                    "UPDATE messages SET conversation_key = ? "
                    "WHERE conversation_key = ?",
                    (new_key, old_key),
                )
            else:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS m FROM messages "
                    "WHERE conversation_key = ?",
                    (new_key,),
                ).fetchone()
                offset = row["m"]
                conn.execute(
                    "UPDATE messages SET conversation_key = ?, seq = seq + ? "
                    "WHERE conversation_key = ?",
                    (new_key, offset, old_key),
                )
                conn.execute(
                    "UPDATE sessions SET msg_count = (SELECT COUNT(*) FROM "
                    "messages WHERE conversation_key = ?) "
                    "WHERE conversation_key = ?",
                    (new_key, new_key),
                )
                conn.execute(
                    "DELETE FROM sessions WHERE conversation_key = ?", (old_key,)
                )
        return True

    # ---------- 消息 ----------

    def append_messages(self, key, messages, meta=None):
        """把一批消息按序落盘，返回分配到的 seq 列表。

        一次调用一个事务：进程被杀在调用中间，这批要么全进要么全不进，
        已完成轮次（调用方在回答完成后整轮调用）不会丢一半。
        """
        messages = list(messages or [])
        if not messages:
            return []
        self.ensure_session(key, meta=meta)
        now = _now_iso()
        seqs = []
        with self._tx() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM messages "
                "WHERE conversation_key = ?",
                (key,),
            ).fetchone()
            seq = row["m"]
            for msg in messages:
                seq += 1
                conn.execute(
                    "INSERT INTO messages (conversation_key, seq, role, "
                    "content_json, ts) VALUES (?, ?, ?, ?, ?)",
                    (
                        key,
                        seq,
                        (msg or {}).get("role") or "",
                        json.dumps(msg or {}, ensure_ascii=False),
                        now,
                    ),
                )
                seqs.append(seq)
            conn.execute(
                "UPDATE sessions SET last_active = ?, "
                "msg_count = msg_count + ? WHERE conversation_key = ?",
                (now, len(messages), key),
            )
        return seqs

    def history_with_seqs(self, key, after_seq=0):
        """某会话的全部原文（seq > after_seq），按 seq 升序。

        返回 [(seq, message_dict), ...]；原文永远在这里，摘要不删它。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq, content_json FROM messages "
                "WHERE conversation_key = ? AND seq > ? ORDER BY seq ASC",
                (key, after_seq),
            ).fetchall()
        out = []
        for row in rows:
            try:
                msg = json.loads(row["content_json"])
            except ValueError:
                continue
            if isinstance(msg, dict):
                out.append((row["seq"], msg))
        return out

    def history(self, key, after_seq=0):
        """某会话的全部原文（只要消息 dict，不要 seq）。"""
        return [msg for _seq, msg in self.history_with_seqs(key, after_seq)]

    def restore_context(self, key, recent_rounds=None):
        """恢复一段会话的上下文：摘要 + 摘要之后最近 N 轮原文。

        返回 {"summary", "summary_upto_seq", "messages", "seqs"}；
        会话不存在时 summary 为空、messages 为空列表。
        """
        if recent_rounds is None:
            recent_rounds = self.recent_rounds
        session = self.get_session(key)
        if session is None:
            return {"summary": "", "summary_upto_seq": 0,
                    "messages": [], "seqs": []}
        upto = session["summary_upto_seq"] or 0
        pairs = self.history_with_seqs(key, after_seq=upto)
        keep = max(0, recent_rounds) * 2
        if keep and len(pairs) > keep:
            pairs = pairs[-keep:]
        return {
            "summary": session["summary"] or "",
            "summary_upto_seq": upto,
            "messages": [msg for _seq, msg in pairs],
            "seqs": [seq for seq, _msg in pairs],
        }

    # ---------- 摘要 ----------

    def update_summary(self, key, summary, upto_seq):
        """写回摘要并推进 summary_upto_seq（只许往前推，不许倒退）。

        summarizer 返回空时调用方根本不该调这里；这里再兜一层：
        空摘要直接拒绝，upto_seq 比现有的小也拒绝改动。
        """
        if not (summary or "").strip():
            return False
        self.ensure_session(key)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT summary_upto_seq FROM sessions "
                "WHERE conversation_key = ?",
                (key,),
            ).fetchone()
            current = row["summary_upto_seq"] if row is not None else 0
            if upto_seq < current:
                return False
            conn.execute(
                "UPDATE sessions SET summary = ?, summary_upto_seq = ? "
                "WHERE conversation_key = ?",
                (summary.strip(), upto_seq, key),
            )
        return True
