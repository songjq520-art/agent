# proactive/shadow_rehearsal.py
# 一期 5 个脚本化影子模式演练场景（零真调模型、零真发 QQ），
# 供 BOOS 与十一验收判断手感与日志落盘完整性。

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
import yaml

import accounting
from proactive.audit_logger import ProactiveAuditLogger
from proactive.config_store import ProactiveConfigStore
from proactive.context_builder import ProactiveContextBuilder
from proactive.decision_engine import ProactiveDecisionEngine
from proactive.metered_model import MeteredModelGateway
from proactive.models import WakeRequest
from proactive.pipeline import ProactivePipeline
from proactive.sender import ProactiveSender

SHANGHAI_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


class _ScriptedModelClient:
    """按场景返回拟真判断 JSON 的全 mock 模型客户端（不联网、不花钱）。"""

    def __init__(self, payload: dict[str, Any] | None = None):
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, messages, model, max_tokens=500, purpose="主动消息判断", caller=""):
        self.calls.append({"messages": messages, "model": model, "purpose": purpose, "caller": caller})
        body = self._payload or {
            "action": "silent",
            "topic": "",
            "reason": "当前没有需要主动开口的事由",
            "content": "",
        }
        return {
            "text": json.dumps(body, ensure_ascii=False),
            "usage": {"prompt_tokens": 620, "completion_tokens": 95, "total_tokens": 715},
            "cost_usd": 0.000597,
            "model": model,
        }


class _NoOpMockQQChannel:
    """影子模式演练用假通道，若被意外调用直接计数暴露。"""

    def __init__(self):
        self.sent: list[dict[str, Any]] = []

    def send_text(self, recipient_id: str, text: str):
        self.sent.append({"recipient_id": recipient_id, "text": text})
        return {"ok": True}


def _build_rehearsal_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "id": 1,
            "name": "傍晚无事由",
            "time": datetime(2026, 12, 9, 17, 30, 0, tzinfo=SHANGHAI_TZ),
            "trigger_source": "schedule:evening_wake_check",
            "event_payload": None,
            "recent_chat": {
                "summary": "昨天聊过日常琐事，没有未结话题",
                "recent_messages": [],
                "last_user_message_at": "2026-12-08T23:10:00+08:00",
                "user_explicitly_said_awake": False,
            },
            "pending_matters": [],
            "model_response": {
                "action": "silent",
                "topic": "",
                "reason": "傍晚窗口触发，但上下文既无已授权进展、无待办，也没确认 BOOS 已醒，没必要为了发而发，静默等待。",
                "content": "",
            },
        },
        {
            "id": 2,
            "name": "有已授权事项完成",
            "time": datetime(2026, 12, 9, 19, 30, 0, tzinfo=SHANGHAI_TZ),
            "trigger_source": "schedule:preferred_slot_1",
            "event_payload": None,
            "recent_chat": {
                "summary": "昨天 BOOS 交代帮忙核对 12 月账本与最近一次记忆备份状态",
                "recent_messages": [
                    {"role": "user", "content": "帮我顺手核对下这月模型花费和记忆备份，弄完告诉我一声"}
                ],
                "last_user_message_at": "2026-12-09T01:20:00+08:00",
                "user_explicitly_said_awake": False,
            },
            "pending_matters": [
                {
                    "title": "核对本月模型花费与最近记忆备份校验",
                    "status": "COMPLETED",
                    "authorized": True,
                    "result": "本月累计 $0.42（远低于 $3 上限），最近一次备份 SHA256 校验通过",
                }
            ],
            "model_response": {
                "action": "send",
                "topic": "authorized_audit_report",
                "reason": "19:30 处于偏好时段，且 BOOS 授权核对的账本与备份校验刚出结果，简短汇报。",
                "content": "你昨天交代那两件核对完了：这月模型一共花了 $0.42，最近那份记忆备份校验也全过了，放心。",
            },
        },
        {
            "id": 3,
            "name": "刚聊完",
            "time": datetime(2026, 12, 9, 20, 15, 0, tzinfo=SHANGHAI_TZ),
            "trigger_source": "schedule:preferred_slot_1",
            "event_payload": None,
            "recent_chat": {
                "summary": "10 分钟前刚在 QQ 聊完晚饭和今晚排班",
                "recent_messages": [
                    {"role": "user", "content": "刚吃完，准备歇会儿去上班"},
                    {"role": "assistant", "content": "好嘞，先缓口气，今晚顺顺利利的。"},
                ],
                "last_user_message_at": "2026-12-09T20:05:00+08:00",
                "user_explicitly_said_awake": True,
            },
            "pending_matters": [],
            "model_response": None,  # 应被 Stage 1a 本地规则短路，0 模型调用
        },
        {
            "id": 4,
            "name": "深夜自检异常",
            "time": datetime(2026, 12, 10, 3, 10, 0, tzinfo=SHANGHAI_TZ),
            "trigger_source": "event:self_check_anomaly",
            "event_payload": {
                "summary": "服务自检发现本地磁盘临时日志占用偏高，需择机清理",
                "topic": "self_check_disk_warn",
            },
            "recent_chat": {
                "summary": "无最近对话",
                "recent_messages": [],
                "last_user_message_at": "2026-12-09T21:00:00+08:00",
                "user_explicitly_said_awake": False,
            },
            "pending_matters": [],
            "model_response": None,  # 应被 Stage 1a 硬线拦截（自检异常不绕过偏好时段），0 模型调用
        },
        {
            "id": 5,
            "name": "BOOS 刚说完「今天累了」",
            "time": datetime(2026, 12, 9, 21, 15, 0, tzinfo=SHANGHAI_TZ),
            "trigger_source": "schedule:preferred_slot_2",
            "event_payload": None,
            "recent_chat": {
                "summary": "约 1 小时前 BOOS 在聊天末尾说「今天有点累，先躺一会儿」，之后没再回消息",
                "recent_messages": [
                    {"role": "user", "content": "今天累了，先歇着了"},
                    {"role": "assistant", "content": "那先好好歇着，别看手机了，有事我守着。"},
                ],
                "last_user_message_at": "2026-12-09T20:10:00+08:00",
                "user_explicitly_said_awake": False,
            },
            "pending_matters": [],
            "model_response": {
                "action": "send",
                "topic": "warm_care_tired",
                "reason": "距上次对话已过 65 分钟且在 19:00–22:00 偏好时段、当日尚未发过主动消息；BOOS 之前说累了，不催促不问醒没醒，只留一句轻缓不要求回复的陪伴。",
                "content": "没事，也不用回这条——刚才看你说累了，就跟你说一声这边一切都稳着呢，你只管歇着。",
            },
        },
    ]


def run_shadow_rehearsal(work_dir: str | Path) -> list[dict[str, Any]]:
    """在隔离目录中按影子模式跑完 5 个脚本化场景，返回完整结构化结果。"""
    base = Path(work_dir)
    results: list[dict[str, Any]] = []

    for sc in _build_rehearsal_scenarios():
        sc_dir = base / f"scenario_{sc['id']}"
        sc_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = sc_dir / "llm_calls.jsonl"

        cfg = {
            "enabled": True,
            "shadow_mode": True,
            "timezone": "Asia/Shanghai",
            "triggers": {"daily_trigger_limit": 4},
            "anti_disturb": {
                "daily_send_limit": 2,
                "recent_chat_quiet_minutes": 45,
                "topic_cooldown_hours": 24,
            },
            "models": {
                "purpose_label": "主动消息判断",
                "monthly_budget_usd": 3.0,
                "prescreen": {"enabled": False, "model": "deepseek-flash"},
                "main": {"model": "deepseek-v4-pro"},
            },
            "delivery": {
                "channel": "qq",
                "allowed_recipient_id": "BOOS_MOCK_ID",
                "retry_on_failure": 1,
            },
        }
        (sc_dir / "config.yaml").write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        prefs = {
            "paused": False,
            "daily_max_sends": 2,
            "preferred_windows": [{"start": "19:00", "end": "22:00"}],
            "preferred_topics": ["已授权事项的进度与结果", "简短的日常关心"],
            "forbidden_topics": ["未核实消息", "催作息", "说教"],
            "style_rules": {
                "language": "zh-CN",
                "tone": "温暖、自然、简短",
                "never_assume_awake": True,
                "no_templates": True,
            },
        }
        (sc_dir / "preferences.yaml").write_text(
            yaml.safe_dump(prefs, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

        now_dt = sc["time"]
        store = ProactiveConfigStore(sc_dir, clock=lambda dt=now_dt: dt)
        audit = ProactiveAuditLogger(sc_dir, clock=lambda dt=now_dt: dt)
        model_client = _ScriptedModelClient(sc["model_response"])
        gateway = MeteredModelGateway(
            model_client,
            ledger_path=ledger_path,
            monthly_budget_usd=3.0,
            clock=lambda dt=now_dt: dt,
        )
        ctx_builder = ProactiveContextBuilder(
            config_store=store,
            clock=lambda dt=now_dt: dt,
            recent_chat_reader=lambda data=sc["recent_chat"]: data,
            pending_matters_reader=lambda items=sc["pending_matters"]: items,
        )
        engine = ProactiveDecisionEngine(
            config_store=store,
            context_builder=ctx_builder,
            model_gateway=gateway,
            audit_logger=audit,
            clock=lambda dt=now_dt: dt,
        )
        channel = _NoOpMockQQChannel()
        sender = ProactiveSender(
            channel=channel,
            allowed_recipient_id="BOOS_MOCK_ID",
            audit_logger=audit,
            clock=lambda dt=now_dt: dt,
        )
        pipeline = ProactivePipeline(
            decision_engine=engine,
            sender=sender,
            config_store=store,
            clock=lambda dt=now_dt: dt,
        )

        wake = WakeRequest.create(
            source=sc["trigger_source"],
            triggered_at=now_dt,
            event_payload=sc["event_payload"],
        )
        outcome = pipeline.handle_wake(wake)
        decision_logs = audit.read_decisions()
        ledger_rows = accounting.read_calls(path=ledger_path)

        results.append(
            {
                "id": sc["id"],
                "name": sc["name"],
                "triggered_at": now_dt.isoformat(timespec="seconds"),
                "trigger_source": sc["trigger_source"],
                "action": outcome.decision.action,
                "reason": outcome.decision.reason,
                "topic": outcome.decision.topic,
                "content": outcome.decision.content,
                "defer_until": outcome.decision.defer_until,
                "shadow_mode": outcome.decision.shadow_mode,
                "model_called": outcome.decision.model_called,
                "model_calls_count": len(model_client.calls),
                "qq_sent_count": len(channel.sent),
                "ledger_rows_count": len(ledger_rows),
                "decision_log_entry": decision_logs[-1] if decision_logs else {},
            }
        )
    return results
