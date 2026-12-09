# proactive/trigger_scheduler.py
# 定时触发层（一期：只叫醒，不发消息）：
#   - 严禁 import sender 或 channels（结构上彻底杜绝触发直达发送）；
#   - 刻意不读取全局开关与暂停状态：关闭/暂停时触发层照常产出 WakeRequest，
#     交给编排器 → 判断层第 0 步硬短路并写判断日志；
#   - 按配置的 schedule_slots 与 daily_trigger_limit（默认 4 次/日）产出唤醒请求；
#   - 挂入十二现有 MemoryMaintenanceScheduler 调度循环，不另起定时器。

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Callable

from proactive.config_store import ProactiveConfigStore, to_local_dt
from proactive.models import WakeRequest

WakeHandler = Callable[[WakeRequest], Any]


def _parse_slot_dt(local_now: datetime, hhmm: str) -> datetime | None:
    parts = str(hhmm).strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)


class ProactiveTriggerScheduler:
    """定时触发检查器，由十二现有调度器按 tick 调用 check_due()。"""

    def __init__(
        self,
        config_store: ProactiveConfigStore,
        wake_handler: WakeHandler,
        *,
        clock: Callable[[], datetime] | None = None,
        slot_catchup_minutes: int = 90,
    ):
        self._config_store = config_store
        self._wake_handler = wake_handler
        self._clock = clock
        self._slot_catchup_minutes = max(1, int(slot_catchup_minutes))

    def check_due(self, now: datetime | float | None = None) -> list[WakeRequest]:
        """检查当前时刻有哪些配置触发点到期；产出 WakeRequest 并交 wake_handler 处理。"""
        cfg = self._config_store.load_config()
        if isinstance(now, (int, float)):
            raw_now: datetime | None = datetime.fromtimestamp(float(now))
        elif isinstance(now, datetime):
            raw_now = now
        else:
            raw_now = self._clock() if self._clock is not None else None
        local_now = to_local_dt(raw_now, cfg.timezone)

        state = self._config_store.load_state(cfg.timezone)
        triggered_slots = list(state.get("triggered_slots_today") or [])
        daily_count = int(state.get("daily_trigger_count") or 0)
        fired: list[WakeRequest] = []

        for slot in cfg.schedule_slots:
            if daily_count >= cfg.daily_trigger_limit:
                break
            name = str(slot.get("name") or "").strip()
            time_str = str(slot.get("time") or "").strip()
            if not name or not time_str or name in triggered_slots:
                continue
            slot_dt = _parse_slot_dt(local_now, time_str)
            if slot_dt is None:
                continue
            delta = local_now - slot_dt
            if timedelta(0) <= delta <= timedelta(minutes=self._slot_catchup_minutes):
                daily_count += 1
                triggered_slots.append(name)
                state["daily_trigger_count"] = daily_count
                state["triggered_slots_today"] = triggered_slots
                self._config_store.save_state(state)

                wake = WakeRequest.create(
                    source=f"schedule:{name}",
                    triggered_at=local_now,
                )
                self._wake_handler(wake)
                fired.append(wake)

        return fired
