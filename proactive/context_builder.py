# proactive/context_builder.py
# 判断层上下文只读组装器（严格只读，绝不写、不改记忆系统或对话存储）。
# 组装固定 5 块信息：
#   1. 当前时间与作息相位（显式附注：相位仅代表时间区间，不代表已确认 BOOS 醒来）
#   2. 最近对话摘要、距上次 BOOS 发言分钟数、BOOS 是否已明确表示自己醒了
#   3. 悬而未决事项 / 已授权事项进展（TaskStore + PendingQuestions 只读适配器）
#   4. 偏好文件（已热加载的 ProactivePreferences）
#   5. 上次主动消息、当日发送计数、话题冷却表与上次延后记录（来自 state.json）

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

from proactive.config_store import (
    ProactiveConfig,
    ProactiveConfigStore,
    ProactivePreferences,
    to_local_dt,
)

PHASE_DISCLAIMER = "相位仅代表时间区间，不代表已确认 BOOS 醒来"


def _hm_to_minutes(hm: str) -> int:
    parts = str(hm).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"非法时间格式：{hm!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"非法时分：{hm!r}")
    return hour * 60 + minute


def is_time_in_range(local_dt: datetime, start_hm: str, end_hm: str) -> bool:
    """判断 local_dt 是否落在 [start_hm, end_hm) 内，支持跨零点区间（如 22:00-08:00）。"""
    cur = local_dt.hour * 60 + local_dt.minute
    start = _hm_to_minutes(start_hm)
    end = _hm_to_minutes(end_hm)
    if start == end:
        return True
    if start < end:
        return start <= cur < end
    return cur >= start or cur < end


def is_in_preferred_windows(local_dt: datetime, windows: list[dict[str, str]]) -> bool:
    for win in windows:
        try:
            if is_time_in_range(local_dt, win["start"], win["end"]):
                return True
        except Exception:
            continue
    return False


def resolve_schedule_phase(local_dt: datetime, phases: dict[str, list[str]]) -> str:
    for name, bounds in phases.items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            try:
                if is_time_in_range(local_dt, bounds[0], bounds[1]):
                    return name
            except Exception:
                continue
    return "unknown"


def next_preferred_window_start(local_dt: datetime, windows: list[dict[str, str]]) -> str | None:
    """计算下一个偏好时段开始时间（ISO 字符串），用于 defer_until。"""
    candidates: list[datetime] = []
    for win in windows:
        try:
            start_min = _hm_to_minutes(win["start"])
        except Exception:
            continue
        h, m = divmod(start_min, 60)
        cand = local_dt.replace(hour=h, minute=m, second=0, microsecond=0)
        if cand <= local_dt:
            cand = cand + timedelta(days=1)
        candidates.append(cand)
    if not candidates:
        return None
    return min(candidates).isoformat(timespec="seconds")


def parse_iso_dt(value: Any, tz_name: str = "Asia/Shanghai") -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return to_local_dt(value, tz_name)
    try:
        raw = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
        return to_local_dt(dt, tz_name)
    except ValueError:
        return None


@dataclass
class ProactiveContext:
    now: datetime
    now_iso: str
    weekday: str
    schedule_phase: str
    phase_note: str
    in_preferred_window: bool
    in_evening_wake_window: bool
    recent_chat_summary: str
    recent_messages: list[dict[str, Any]]
    last_user_message_at: str | None
    minutes_since_last_user_msg: float | None
    user_explicitly_said_awake: bool
    pending_matters: list[dict[str, Any]]
    preferences: ProactivePreferences
    last_proactive_message: dict[str, Any] | None
    daily_send_count: int
    topic_last_sent: dict[str, str]
    last_defer: dict[str, Any] | None
    trigger_source: str = ""
    event_payload: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def has_completed_authorized_matter(self) -> bool:
        for item in self.pending_matters:
            if item.get("authorized") and str(item.get("status", "")).upper() == "COMPLETED":
                return True
        return False


class ProactiveContextBuilder:
    """只读组装 5 类上下文，数据源均可注入（生产读真实只读适配器，测试注 mock）。"""

    _WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

    def __init__(
        self,
        config_store: ProactiveConfigStore,
        *,
        clock: Callable[[], datetime] | None = None,
        recent_chat_reader: Callable[[], dict[str, Any] | None] | None = None,
        pending_matters_reader: Callable[[], list[dict[str, Any]] | None] | None = None,
    ):
        self._config_store = config_store
        self._clock = clock
        self._recent_chat_reader = recent_chat_reader
        self._pending_matters_reader = pending_matters_reader

    def _read_recent_chat(self) -> dict[str, Any]:
        if self._recent_chat_reader is not None:
            try:
                data = self._recent_chat_reader()
                if isinstance(data, dict):
                    return data
            except Exception:
                return {}
        return {}

    def _read_pending_matters(self) -> list[dict[str, Any]]:
        if self._pending_matters_reader is not None:
            try:
                items = self._pending_matters_reader()
                if isinstance(items, list):
                    return [dict(x) for x in items if isinstance(x, dict)]
            except Exception:
                return []
        return []

    def build(
        self,
        *,
        config: ProactiveConfig,
        preferences: ProactivePreferences,
        state: dict[str, Any],
        trigger_source: str,
        event_payload: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ProactiveContext:
        raw_now = now if now is not None else (self._clock() if self._clock is not None else None)
        local_now = to_local_dt(raw_now, config.timezone)
        phase = resolve_schedule_phase(local_now, config.schedule_phases)
        in_pref = is_in_preferred_windows(local_now, preferences.preferred_windows)
        evening_bounds = config.schedule_phases.get("evening_wake_window")
        in_evening = (
            is_time_in_range(local_now, evening_bounds[0], evening_bounds[1])
            if isinstance(evening_bounds, list) and len(evening_bounds) == 2
            else False
        )

        recent = self._read_recent_chat()
        last_user_at_raw = recent.get("last_user_message_at")
        last_user_dt = parse_iso_dt(last_user_at_raw, config.timezone)
        mins_since: float | None = None
        if last_user_dt is not None:
            diff_min = (local_now - last_user_dt).total_seconds() / 60.0
            if diff_min >= 0:
                mins_since = round(diff_min, 1)

        return ProactiveContext(
            now=local_now,
            now_iso=local_now.isoformat(timespec="seconds"),
            weekday=self._WEEKDAYS[local_now.weekday()],
            schedule_phase=phase,
            phase_note=PHASE_DISCLAIMER,
            in_preferred_window=in_pref,
            in_evening_wake_window=in_evening,
            recent_chat_summary=str(recent.get("summary") or "").strip(),
            recent_messages=list(recent.get("recent_messages") or []),
            last_user_message_at=last_user_dt.isoformat(timespec="seconds") if last_user_dt else None,
            minutes_since_last_user_msg=mins_since,
            user_explicitly_said_awake=bool(recent.get("user_explicitly_said_awake", False)),
            pending_matters=self._read_pending_matters(),
            preferences=preferences,
            last_proactive_message=state.get("last_proactive_message"),
            daily_send_count=int(state.get("daily_send_count") or 0),
            topic_last_sent=dict(state.get("topic_last_sent") or {}),
            last_defer=state.get("last_defer"),
            trigger_source=trigger_source,
            event_payload=dict(event_payload) if event_payload else None,
        )


def make_conversation_reader(conversation_store: Any, session_key: str) -> Callable[[], dict[str, Any]]:
    """构造十二现有 ConversationStore 的只读适配器（只查不写）。"""

    def _read() -> dict[str, Any]:
        if conversation_store is None:
            return {}
        session = conversation_store.get_session(session_key)
        if not session:
            return {}
        ctx = conversation_store.restore_context(session_key, recent_rounds=3)
        messages = list(ctx.get("messages") or [])
        if not messages and hasattr(conversation_store, "history"):
            messages = list(conversation_store.history(session_key) or [])[-6:]
        last_user_at = session.get("last_active") or None
        said_awake = False
        for msg in reversed(messages):
            if (msg or {}).get("role") == "user":
                text = str((msg or {}).get("content") or "")
                if any(k in text for k in ("刚醒", "睡醒", "刚起", "起床了", "醒了")):
                    said_awake = True
                break
        return {
            "summary": str(ctx.get("summary") or "").strip(),
            "recent_messages": messages[-6:],
            "last_user_message_at": last_user_at,
            "user_explicitly_said_awake": said_awake,
        }

    return _read


def make_pending_matters_reader(
    task_store: Any = None,
    pending_questions: Any = None,
) -> Callable[[], list[dict[str, Any]]]:
    """构造十二现有 TaskStore / PendingQuestions 的只读适配器（只查不写）。"""

    def _read() -> list[dict[str, Any]]:
        matters: list[dict[str, Any]] = []
        if task_store is not None:
            for status in ("COMPLETED", "RUNNING", "PAUSED", "WAITING_APPROVAL"):
                fn = getattr(task_store, "list_by_status", None)
                if callable(fn):
                    for task in fn(status) or []:
                        if isinstance(task, dict):
                            matters.append(
                                {
                                    "source": "task_store",
                                    "title": str(task.get("goal") or task.get("task_id") or ""),
                                    "status": str(task.get("status") or status),
                                    "authorized": True,
                                    "result": str(task.get("result") or "")[:120],
                                }
                            )
        if pending_questions is not None:
            list_fn = getattr(pending_questions, "list_pending", None) or getattr(pending_questions, "pending", None)
            if callable(list_fn):
                for q in list_fn() or []:
                    if isinstance(q, dict):
                        matters.append(
                            {
                                "source": "pending_questions",
                                "title": str(q.get("question") or q.get("text") or ""),
                                "status": str(q.get("status") or "pending"),
                                "authorized": True,
                                "result": "",
                            }
                        )
        return matters

    return _read

