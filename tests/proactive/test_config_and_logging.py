# tests/proactive/test_config_and_logging.py
# 测试：配置缺省关闭与影子模式、状态原子写与跨日重置、偏好热加载与损坏降级、JSONL 审计日志。

import json
from datetime import datetime, timedelta, timezone

import pytest

from proactive.audit_logger import ProactiveAuditLogger
from proactive.config_store import (
    PreferenceLoadError,
    ProactiveConfigStore,
)
from tests.proactive.helpers import (
    FakeClock,
    SHANGHAI_TZ,
    _block_real_network_and_qq,
    proactive_dir,
)


def test_default_config_is_disabled_and_shadow_mode(proactive_dir):
    store = ProactiveConfigStore(proactive_dir)
    cfg = store.load_config()
    assert cfg.enabled is False
    assert cfg.shadow_mode is True
    assert cfg.monthly_budget_usd == 3.0
    assert cfg.daily_trigger_limit == 4
    assert cfg.daily_send_limit == 2
    assert cfg.purpose_label == "主动消息判断"
    assert cfg.retry_on_failure == 1


def test_corrupted_config_fails_closed(proactive_dir):
    (proactive_dir / "config.yaml").write_text(":::invalid: [yaml", encoding="utf-8")
    store = ProactiveConfigStore(proactive_dir)
    cfg = store.load_config()
    assert cfg.enabled is False
    assert cfg.shadow_mode is True


def test_preferences_hot_reload_and_corruption(proactive_dir):
    pref_file = proactive_dir / "preferences.yaml"
    pref_file.write_text(
        "paused: false\ndaily_max_sends: 2\npreferred_topics:\n  - 天气\n",
        encoding="utf-8",
    )
    store = ProactiveConfigStore(proactive_dir)
    pref1 = store.load_preferences()
    assert pref1.paused is False
    assert pref1.daily_max_sends == 2
    assert "天气" in pref1.preferred_topics

    # BOOS 手改文件后无需重建实例立即生效
    pref_file.write_text(
        "paused: true\ndaily_max_sends: 1\nforbidden_topics:\n  - 催睡\n",
        encoding="utf-8",
    )
    pref2 = store.load_preferences()
    assert pref2.paused is True
    assert pref2.daily_max_sends == 1
    assert "催睡" in pref2.forbidden_topics

    # 损坏内容应抛出 PreferenceLoadError 供判断层安全降级为 silent
    pref_file.write_text("paused: [unclosed", encoding="utf-8")
    with pytest.raises(PreferenceLoadError):
        store.load_preferences()


def test_state_atomic_write_and_date_rollover(proactive_dir):
    clock = FakeClock(datetime(2026, 12, 9, 20, 0, tzinfo=SHANGHAI_TZ))
    store = ProactiveConfigStore(proactive_dir, clock=clock.now)
    state = store.load_state()
    state["daily_trigger_count"] = 3
    state["daily_send_count"] = 2
    state["triggered_slots_today"] = ["evening_wake_check", "preferred_slot_1"]
    state["chat_paused"] = True
    store.save_state(state)

    # 同一天读回保持不变
    same_day = store.load_state()
    assert same_day["daily_trigger_count"] == 3
    assert same_day["daily_send_count"] == 2
    assert same_day["chat_paused"] is True

    # 跨零点（上海时间次日）后，日计数重置，但 chat_paused 与 topic_last_sent 保留
    clock.advance(hours=5)  # 次日 01:00
    next_day = store.load_state()
    assert next_day["date"] == "2026-12-10"
    assert next_day["daily_trigger_count"] == 0
    assert next_day["daily_send_count"] == 0
    assert next_day["triggered_slots_today"] == []
    assert next_day["chat_paused"] is True


def test_audit_logger_writes_decision_and_send_jsonl(proactive_dir):
    clock = FakeClock()
    audit = ProactiveAuditLogger(proactive_dir, clock=clock.now)
    audit.log_decision(
        {
            "wake_id": "w1",
            "decision_id": "d1",
            "trigger_source": "schedule:preferred_slot_1",
            "action": "silent",
            "reason": "no_worthy_topic",
            "model_called": True,
        }
    )
    audit.log_send(
        {
            "wake_id": "w2",
            "decision_id": "d2",
            "trigger_source": "schedule:preferred_slot_2",
            "action": "send",
            "content": "今晚风大，出门记得加件外套。",
            "delivered": True,
            "attempts": 1,
        }
    )

    decisions = audit.read_decisions()
    sends = audit.read_sends()
    assert len(decisions) == 1
    assert decisions[0]["wake_id"] == "w1"
    assert decisions[0]["action"] == "silent"
    assert "ts" in decisions[0]
    assert len(sends) == 1
    assert sends[0]["content"] == "今晚风大，出门记得加件外套。"
    assert sends[0]["delivered"] is True
