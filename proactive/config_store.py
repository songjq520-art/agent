# proactive/config_store.py
# 配置（config.yaml）、BOOS 偏好（preferences.yaml 热加载）与运行态状态（state.json 原子写）。
# 安全原则：
#   - 全局开关缺省为 False；影子模式一期缺省为 True；
#   - 配置文件损坏时 fail-closed（enabled=False, shadow_mode=True）；
#   - 偏好文件热加载，损坏时抛 PreferenceLoadError，由判断层安全降级为 silent；
#   - 程序只写 state.json（临时文件 + flush + os.replace），绝不回写覆盖 BOOS 手写的 preferences.yaml。

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable
import yaml

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

FIXED_PURPOSE_LABEL = "主动消息判断"
HARD_MONTHLY_BUDGET_CAP_USD = 3.0

DEFAULT_SCHEDULE_SLOTS = [
    {"name": "evening_wake_check", "time": "17:30"},
    {"name": "preferred_slot_1", "time": "19:30"},
    {"name": "preferred_slot_2", "time": "21:15"},
]

DEFAULT_SCHEDULE_PHASES = {
    "day_sleep": ["08:00", "17:00"],
    "evening_wake_window": ["17:00", "19:00"],
    "preferred_evening": ["19:00", "22:00"],
    "night_shift": ["22:00", "08:00"],
}

DEFAULT_PREFERRED_WINDOWS = [{"start": "19:00", "end": "22:00"}]

DEFAULT_PREFERRED_TOPICS = [
    "已授权事项的进度与结果",
    "简短的日常关心或天气/作息提醒",
    "之前未说完的待办跟进",
]

DEFAULT_FORBIDDEN_TOPICS = [
    "未核实或未授权的外部事务",
    "催促作息或说教式提醒",
]

DEFAULT_STYLE_RULES = {
    "language": "zh-CN",
    "tone": "温暖、自然、简短",
    "never_assume_awake": True,
    "no_templates": True,
}


class PreferenceLoadError(RuntimeError):
    """偏好文件损坏或字段非法，判断层据此安全降级为 silent。"""


def get_tz(tz_name: str = "Asia/Shanghai"):
    if ZoneInfo is not None:
        try:
            return ZoneInfo(tz_name)
        except Exception:
            pass
    return timezone(timedelta(hours=8), name="Asia/Shanghai")


def to_local_dt(dt: datetime | None, tz_name: str = "Asia/Shanghai") -> datetime:
    tz = get_tz(tz_name)
    if dt is None:
        return datetime.now(tz)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


@dataclass
class ProactiveConfig:
    enabled: bool = False
    shadow_mode: bool = True
    timezone: str = "Asia/Shanghai"
    daily_trigger_limit: int = 4
    schedule_slots: list[dict[str, str]] = field(
        default_factory=lambda: [dict(item) for item in DEFAULT_SCHEDULE_SLOTS]
    )
    schedule_phases: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_SCHEDULE_PHASES.items()}
    )
    daily_send_limit: int = 2
    recent_chat_quiet_minutes: int = 45
    topic_cooldown_hours: int = 24
    purpose_label: str = FIXED_PURPOSE_LABEL
    monthly_budget_usd: float = HARD_MONTHLY_BUDGET_CAP_USD
    prescreen_enabled: bool = False
    prescreen_model: str = "deepseek-flash"
    main_model: str = "deepseek-v4-pro"
    channel: str = "qq"
    allowed_recipient_id: str = ""
    retry_on_failure: int = 1


@dataclass
class ProactivePreferences:
    paused: bool = False
    daily_max_sends: int = 2
    preferred_windows: list[dict[str, str]] = field(
        default_factory=lambda: [dict(item) for item in DEFAULT_PREFERRED_WINDOWS]
    )
    preferred_topics: list[str] = field(default_factory=lambda: list(DEFAULT_PREFERRED_TOPICS))
    forbidden_topics: list[str] = field(default_factory=lambda: list(DEFAULT_FORBIDDEN_TOPICS))
    style_rules: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STYLE_RULES))
    lessons: list[str] = field(default_factory=list)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


class ProactiveConfigStore:
    """管理数据区下的 config.yaml / preferences.yaml / state.json。"""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ):
        if data_dir is None:
            env_dir = os.environ.get("SHIER_PROACTIVE_DATA_DIR", "").strip()
            if env_dir:
                self.data_dir = Path(env_dir)
            else:
                self.data_dir = Path(__file__).resolve().parent.parent / "data" / "proactive"
        else:
            self.data_dir = Path(data_dir)
        self._clock = clock
        self.config_path = self.data_dir / "config.yaml"
        self.preferences_path = self.data_dir / "preferences.yaml"
        self.state_path = self.data_dir / "state.json"

    def _now(self, tz_name: str = "Asia/Shanghai") -> datetime:
        raw = self._clock() if self._clock is not None else None
        return to_local_dt(raw, tz_name)

    def load_config(self) -> ProactiveConfig:
        """读取系统配置。缺失返回安全缺省；损坏则 fail-closed（enabled=False, shadow_mode=True）。"""
        if not self.config_path.exists():
            return ProactiveConfig()
        try:
            raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            return ProactiveConfig(enabled=False, shadow_mode=True)
        if not isinstance(raw, dict):
            return ProactiveConfig(enabled=False, shadow_mode=True)

        triggers = raw.get("triggers") if isinstance(raw.get("triggers"), dict) else {}
        anti = raw.get("anti_disturb") if isinstance(raw.get("anti_disturb"), dict) else {}
        models = raw.get("models") if isinstance(raw.get("models"), dict) else {}
        prescreen = models.get("prescreen") if isinstance(models.get("prescreen"), dict) else {}
        main_cfg = models.get("main") if isinstance(models.get("main"), dict) else {}
        delivery = raw.get("delivery") if isinstance(raw.get("delivery"), dict) else {}

        raw_budget = models.get("monthly_budget_usd", HARD_MONTHLY_BUDGET_CAP_USD)
        try:
            budget = float(raw_budget)
            if not math.isfinite(budget) or budget <= 0:
                budget = HARD_MONTHLY_BUDGET_CAP_USD
        except (TypeError, ValueError):
            budget = HARD_MONTHLY_BUDGET_CAP_USD
        # 硬线封顶：配置不得放宽超过 3.0 美元
        budget = min(budget, HARD_MONTHLY_BUDGET_CAP_USD)

        slots = triggers.get("schedule_slots")
        valid_slots = (
            [
                {"name": str(s["name"]), "time": str(s["time"])}
                for s in slots
                if isinstance(s, dict) and s.get("name") and s.get("time")
            ]
            if isinstance(slots, list)
            else [dict(item) for item in DEFAULT_SCHEDULE_SLOTS]
        )

        phases = raw.get("schedule_phases")
        valid_phases = (
            {str(k): [str(v[0]), str(v[1])] for k, v in phases.items() if isinstance(v, list) and len(v) == 2}
            if isinstance(phases, dict)
            else {k: list(v) for k, v in DEFAULT_SCHEDULE_PHASES.items()}
        )

        retry_val = _positive_int(delivery.get("retry_on_failure", 1), 1)
        retry_val = min(retry_val, 1)  # 硬线：最多重试 1 次

        return ProactiveConfig(
            enabled=bool(raw.get("enabled", False)) if isinstance(raw.get("enabled", False), bool) else False,
            shadow_mode=bool(raw.get("shadow_mode", True)) if isinstance(raw.get("shadow_mode", True), bool) else True,
            timezone=str(raw.get("timezone") or "Asia/Shanghai"),
            daily_trigger_limit=_positive_int(triggers.get("daily_trigger_limit", 4), 4),
            schedule_slots=valid_slots,
            schedule_phases=valid_phases,
            daily_send_limit=_positive_int(anti.get("daily_send_limit", 2), 2),
            recent_chat_quiet_minutes=_positive_int(anti.get("recent_chat_quiet_minutes", 45), 45),
            topic_cooldown_hours=_positive_int(anti.get("topic_cooldown_hours", 24), 24),
            # 硬线：用途固定写死「主动消息判断」
            purpose_label=FIXED_PURPOSE_LABEL,
            monthly_budget_usd=budget,
            prescreen_enabled=bool(prescreen.get("enabled", False)),
            prescreen_model=str(prescreen.get("model") or "deepseek-flash"),
            main_model=str(main_cfg.get("model") or "deepseek-v4-pro"),
            channel="qq",
            allowed_recipient_id=str(delivery.get("allowed_recipient_id") or "").strip(),
            retry_on_failure=retry_val,
        )

    def load_preferences(self) -> ProactivePreferences:
        """实时热加载偏好文件。不存在返回默认值；存在但损坏/非法抛 PreferenceLoadError。"""
        if not self.preferences_path.exists():
            return ProactivePreferences()
        try:
            text = self.preferences_path.read_text(encoding="utf-8")
            raw = yaml.safe_load(text)
        except Exception as exc:
            raise PreferenceLoadError(f"偏好文件解析失败：{exc}") from exc
        if not isinstance(raw, dict):
            raise PreferenceLoadError("偏好文件内容不是合法的映射对象")

        paused = raw.get("paused", False)
        if not isinstance(paused, bool):
            raise PreferenceLoadError(f"paused 必须是布尔值，实际为 {paused!r}")

        daily_max = raw.get("daily_max_sends", 2)
        if isinstance(daily_max, bool) or not isinstance(daily_max, int) or daily_max < 0:
            raise PreferenceLoadError(f"daily_max_sends 必须是非负整数，实际为 {daily_max!r}")

        windows = raw.get("preferred_windows", DEFAULT_PREFERRED_WINDOWS)
        if not isinstance(windows, list) or any(
            not isinstance(w, dict) or not w.get("start") or not w.get("end") for w in windows
        ):
            raise PreferenceLoadError("preferred_windows 格式非法")

        preferred_topics = raw.get("preferred_topics", DEFAULT_PREFERRED_TOPICS)
        forbidden_topics = raw.get("forbidden_topics", DEFAULT_FORBIDDEN_TOPICS)
        if not isinstance(preferred_topics, list) or not isinstance(forbidden_topics, list):
            raise PreferenceLoadError("preferred_topics / forbidden_topics 必须是列表")

        style_rules = raw.get("style_rules", DEFAULT_STYLE_RULES)
        if not isinstance(style_rules, dict):
            raise PreferenceLoadError("style_rules 必须是映射对象")

        lessons = raw.get("lessons", [])
        if not isinstance(lessons, list):
            raise PreferenceLoadError("lessons 必须是列表")

        merged_style = dict(DEFAULT_STYLE_RULES)
        merged_style.update(style_rules)

        return ProactivePreferences(
            paused=paused,
            daily_max_sends=daily_max,
            preferred_windows=[{"start": str(w["start"]), "end": str(w["end"])} for w in windows],
            preferred_topics=[str(t) for t in preferred_topics if str(t).strip()],
            forbidden_topics=[str(t) for t in forbidden_topics if str(t).strip()],
            style_rules=merged_style,
            lessons=[str(x) for x in lessons if str(x).strip()],
        )

    def _default_state(self, date_str: str) -> dict[str, Any]:
        return {
            "chat_paused": False,
            "chat_paused_at": None,
            "chat_paused_trigger_text": None,
            "date": date_str,
            "daily_trigger_count": 0,
            "daily_send_count": 0,
            "triggered_slots_today": [],
            "topic_last_sent": {},
            "last_proactive_message": None,
            "last_defer": None,
            "reported_completed_task_ids": [],
        }

    def load_state(self, tz_name: str = "Asia/Shanghai") -> dict[str, Any]:
        """加载运行态状态，按配置时区自然日自动重置当日计数（保留暂停标记与话题冷却记录）。"""
        today = self._now(tz_name).strftime("%Y-%m-%d")
        state = self._default_state(today)
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except Exception:
                return state
        if state.get("date") != today:
            state["date"] = today
            state["daily_trigger_count"] = 0
            state["daily_send_count"] = 0
            state["triggered_slots_today"] = []
        if not isinstance(state.get("triggered_slots_today"), list):
            state["triggered_slots_today"] = []
        if not isinstance(state.get("topic_last_sent"), dict):
            state["topic_last_sent"] = {}
        if not isinstance(state.get("reported_completed_task_ids"), list):
            state["reported_completed_task_ids"] = []
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        """原子写 state.json，绝不覆盖 preferences.yaml。"""
        payload = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
        _atomic_write_text(self.state_path, payload)
