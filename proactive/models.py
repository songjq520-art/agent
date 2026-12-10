# proactive/models.py
# 核心不可变数据契约与发送凭证能力守卫（Capability Guard）。
# 设计要点：ApprovedProactiveMessage 只能通过包内受限签发函数 _issue_approved_message
# （持有私有模块令牌 _APPROVAL_TOKEN）构造，防止任何代码绕过判断层直调发送层。

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import uuid
from typing import Any

# 私有令牌：不加入 __all__，外部无法伪造。
_APPROVAL_TOKEN = object()


@dataclass(frozen=True)
class WakeRequest:
    """触发层产出的统一唤醒请求（不含任何消息正文）。"""

    wake_id: str
    source: str
    triggered_at: str
    event_payload: dict[str, Any] | None = None

    @classmethod
    def create(
        cls,
        source: str,
        triggered_at: datetime | str,
        event_payload: dict[str, Any] | None = None,
    ) -> "WakeRequest":
        ts = triggered_at.isoformat(timespec="seconds") if isinstance(triggered_at, datetime) else str(triggered_at)
        return cls(
            wake_id="wake_" + uuid.uuid4().hex[:12],
            source=source,
            triggered_at=ts,
            event_payload=dict(event_payload) if event_payload else None,
        )


@dataclass(frozen=True)
class ApprovedProactiveMessage:
    """判断层在 action=='send' 且通过全部后置校验后签发的发送凭证。"""

    wake_id: str
    decision_id: str
    trigger_source: str
    recipient_id: str
    topic: str
    content: str
    action: str = "send"
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._token is not _APPROVAL_TOKEN:
            raise PermissionError("禁止绕过判断层构造发送凭证（ApprovedProactiveMessage）")
        if self.action != "send":
            raise PermissionError(f"非 send 结论不得签发发送凭证：{self.action!r}")
        if not self.wake_id or not self.decision_id or not (self.content or "").strip():
            raise PermissionError("发送凭证缺少必要字段（wake_id / decision_id / content）")

    def _is_authentic(self) -> bool:
        return (
            self._token is _APPROVAL_TOKEN
            and self.action == "send"
            and bool(self.wake_id)
            and bool(self.decision_id)
            and bool((self.content or "").strip())
        )


def _issue_approved_message(
    *,
    wake_id: str,
    decision_id: str,
    trigger_source: str,
    recipient_id: str,
    topic: str,
    content: str,
) -> ApprovedProactiveMessage:
    """仅限判断层内部在校验全部通过后调用，签发不可变发送凭证。"""
    return ApprovedProactiveMessage(
        wake_id=wake_id,
        decision_id=decision_id,
        trigger_source=trigger_source,
        recipient_id=recipient_id,
        topic=topic,
        content=content,
        action="send",
        _token=_APPROVAL_TOKEN,
    )


@dataclass(frozen=True)
class DecisionResult:
    """判断层输出：action 必为 send / silent / defer 之一。"""

    decision_id: str
    wake_id: str
    action: str  # "send" | "silent" | "defer"
    reason: str
    topic: str = ""
    content: str = ""
    defer_until: str | None = None
    short_circuited: bool = False
    model_called: bool = False
    shadow_mode: bool = False
    stage: str = "rule"
    approved_message: ApprovedProactiveMessage | None = None
    completed_task_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SendReceipt:
    """发送层回执。"""

    wake_id: str
    decision_id: str
    delivered: bool
    attempts: int
    recipient_id: str
    error: str = ""


@dataclass(frozen=True)
class PipelineOutcome:
    """编排器全链路返回。"""

    wake_request: WakeRequest
    decision: DecisionResult
    send_receipt: SendReceipt | None = None
