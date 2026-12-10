# proactive/pipeline.py
# 唯一串联入口：WakeRequest -> DecisionEngine -> (仅非影子且 send 时) Sender -> 更新状态。

from __future__ import annotations

from datetime import datetime
from typing import Callable

from proactive.config_store import ProactiveConfigStore, to_local_dt
from proactive.decision_engine import ProactiveDecisionEngine
from proactive.models import PipelineOutcome, SendReceipt, WakeRequest
from proactive.sender import ProactiveSender


class ProactivePipeline:
    """主动消息唯一编排器。触发层只调用 handle_wake()，永远不接触 sender。"""

    def __init__(
        self,
        decision_engine: ProactiveDecisionEngine,
        sender: ProactiveSender | None,
        config_store: ProactiveConfigStore,
        *,
        clock: Callable[[], datetime] | None = None,
    ):
        self._decision_engine = decision_engine
        self._sender = sender
        self._config_store = config_store
        self._clock = clock

    def handle_wake(self, wake: WakeRequest) -> PipelineOutcome:
        decision = self._decision_engine.evaluate(wake)
        receipt: SendReceipt | None = None

        if (
            decision.action == "send"
            and not decision.shadow_mode
            and decision.approved_message is not None
        ):
            if self._sender is None:
                raise RuntimeError("非影子模式下未配置发送层")
            receipt = self._sender.deliver(decision.approved_message)
            if receipt.delivered:
                self._record_sent_state(
                    decision.topic,
                    decision.content,
                    completed_task_ids=decision.completed_task_ids,
                )

        return PipelineOutcome(
            wake_request=wake,
            decision=decision,
            send_receipt=receipt,
        )

    def _record_sent_state(
        self,
        topic: str,
        content: str,
        completed_task_ids: list[str] | None = None,
    ) -> None:
        cfg = self._config_store.load_config()
        raw_now = self._clock() if self._clock is not None else None
        now_iso = to_local_dt(raw_now, cfg.timezone).isoformat(timespec="seconds")
        state = self._config_store.load_state(cfg.timezone)
        state["daily_send_count"] = int(state.get("daily_send_count") or 0) + 1
        if topic:
            state.setdefault("topic_last_sent", {})[topic] = now_iso
        state["last_proactive_message"] = {
            "sent_at": now_iso,
            "topic": topic,
            "content": content,
            "summary": content[:40],
        }
        if completed_task_ids:
            reported = list(state.get("reported_completed_task_ids") or [])
            seen = set(reported)
            for tid in completed_task_ids:
                tid_str = str(tid or "").strip()
                if tid_str and tid_str not in seen:
                    reported.append(tid_str)
                    seen.add(tid_str)
            state["reported_completed_task_ids"] = reported[-200:]
        self._config_store.save_state(state)
