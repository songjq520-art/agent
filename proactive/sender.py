# proactive/sender.py
# 发送层：
#   - 凭证能力守卫：只接受判断层签发的 ApprovedProactiveMessage，拒绝原始字符串或伪造对象；
#   - 白名单唯一收件人：代码层硬校验收件人必须严格等于 BOOS ID，否则拒绝并抛 PermissionError；
#   - 发送失败只重试 1 次（最多 2 次尝试，绝不死循环）；
#   - 每次发送尝试结果必落盘 send_log.jsonl（时间、触发源、结论、内容全文、送达结果）。

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

from proactive.audit_logger import ProactiveAuditLogger
from proactive.models import ApprovedProactiveMessage, SendReceipt


class ProactiveSender:
    """主动消息发送层（一期只接 mock 通道，二期经批准后再接真 QQ 通道）。"""

    def __init__(
        self,
        channel: Any,
        allowed_recipient_id: str,
        audit_logger: ProactiveAuditLogger,
        *,
        retry_on_failure: int = 1,
        clock: Callable[[], datetime] | None = None,
    ):
        self._channel = channel
        self._allowed_recipient_id = str(allowed_recipient_id or "").strip()
        self._audit_logger = audit_logger
        # 硬线：失败最多重试 1 次
        self._retry_on_failure = max(0, min(int(retry_on_failure), 1))
        self._clock = clock

    def deliver(self, approved_msg: ApprovedProactiveMessage) -> SendReceipt:
        """发送一条已获判断层签发凭证的主动消息。"""
        # 1. 凭证守卫（验收场景 #15）
        if not isinstance(approved_msg, ApprovedProactiveMessage) or not approved_msg._is_authentic():
            raise PermissionError("发送层只接受判断层签发的有效发送凭证，拒绝绕过发送")

        # 2. 白名单唯一收件人校验（验收场景 #12）
        if not self._allowed_recipient_id or approved_msg.recipient_id != self._allowed_recipient_id:
            raise PermissionError(
                f"收件人 {approved_msg.recipient_id!r} 不在 BOOS 白名单内，拒绝发送"
            )

        max_attempts = 1 + self._retry_on_failure
        attempts = 0
        delivered = False
        last_error = ""

        for _ in range(max_attempts):
            attempts += 1
            try:
                self._send_via_channel(approved_msg.recipient_id, approved_msg.content)
                delivered = True
                last_error = ""
                break
            except Exception as exc:
                last_error = str(exc)

        self._audit_logger.log_send(
            {
                "wake_id": approved_msg.wake_id,
                "decision_id": approved_msg.decision_id,
                "trigger_source": approved_msg.trigger_source,
                "action": approved_msg.action,
                "topic": approved_msg.topic,
                "recipient_id": approved_msg.recipient_id,
                "content": approved_msg.content,
                "delivered": delivered,
                "attempts": attempts,
                "error": last_error,
            }
        )

        return SendReceipt(
            wake_id=approved_msg.wake_id,
            decision_id=approved_msg.decision_id,
            delivered=delivered,
            attempts=attempts,
            recipient_id=approved_msg.recipient_id,
            error=last_error,
        )

    def _send_via_channel(self, recipient_id: str, text: str) -> Any:
        if hasattr(self._channel, "send_text"):
            return self._channel.send_text(recipient_id, text)
        if hasattr(self._channel, "send"):
            from channels.message import OutboundMessage

            return self._channel.send(
                OutboundMessage(
                    channel="qq",
                    chat_type="c2c",
                    target_id=recipient_id,
                    text=text,
                    reply_to_msg_id="",
                )
            )
        raise TypeError("发送通道缺少 send_text 或 send 方法")
