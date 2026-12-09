# proactive/wiring.py
# 供十二现有调度器（web/server.py MemoryMaintenanceScheduler）挂接的轻量装配入口。
# 一期形态：缺省关闭（enabled=False）＋ 缺省影子模式（shadow_mode=True）＋ 不接真 QQ 发送通道。

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from proactive.audit_logger import ProactiveAuditLogger
from proactive.config_store import ProactiveConfigStore
from proactive.context_builder import ProactiveContextBuilder
from proactive.decision_engine import ProactiveDecisionEngine
from proactive.metered_model import MeteredModelGateway
from proactive.pipeline import ProactivePipeline
from proactive.trigger_scheduler import ProactiveTriggerScheduler


class _DisabledPhase1ModelClient:
    """一期无模型注入时的安全兜底客户端（不发起任何外部请求）。"""

    def complete(self, *, messages, model, max_tokens=500, purpose="主动消息判断", caller=""):
        return {
            "text": '{"action": "silent", "topic": "", "reason": "一期装配未注入模型客户端，安全静默"}',
            "usage": None,
            "cost_usd": None,
            "model": model,
        }


def make_proactive_maintenance_runner(
    data_dir: str | Path,
    *,
    model_client: Any = None,
    ledger_path: str | Path | None = None,
    recent_chat_reader=None,
    pending_matters_reader=None,
):
    """构造可挂入 MemoryMaintenanceScheduler 的无异常定时触发 runner。"""
    store = ProactiveConfigStore(data_dir)
    audit = ProactiveAuditLogger(data_dir)
    cfg = store.load_config()
    gateway = MeteredModelGateway(
        model_client or _DisabledPhase1ModelClient(),
        ledger_path=ledger_path,
        monthly_budget_usd=cfg.monthly_budget_usd,
    )
    ctx_builder = ProactiveContextBuilder(
        config_store=store,
        recent_chat_reader=recent_chat_reader,
        pending_matters_reader=pending_matters_reader,
    )
    engine = ProactiveDecisionEngine(
        config_store=store,
        context_builder=ctx_builder,
        model_gateway=gateway,
        audit_logger=audit,
    )
    # 一期不接真 QQ 通道（sender=None，默认关闭 + 影子模式，绝不真发）
    pipeline = ProactivePipeline(
        decision_engine=engine,
        sender=None,
        config_store=store,
    )
    trigger = ProactiveTriggerScheduler(
        config_store=store,
        wake_handler=pipeline.handle_wake,
    )

    def _runner(now=None):
        moment = datetime.fromtimestamp(float(now)) if isinstance(now, (int, float)) else now
        fired = trigger.check_due(now=moment)
        return {"triggered": len(fired), "wake_ids": [w.wake_id for w in fired]}

    return _runner
