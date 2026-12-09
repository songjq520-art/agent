# tests/proactive/test_sender_and_guard.py
# 测试：结构防绕过（静态 AST 检查 + 凭证守卫）、BOOS 白名单唯一收件人、失败重试 1 次上限。

import ast
from pathlib import Path
import pytest

from proactive.audit_logger import ProactiveAuditLogger
from proactive.models import ApprovedProactiveMessage, _issue_approved_message
from proactive.sender import ProactiveSender
from tests.proactive.helpers import (
    FakeClock,
    MockQQChannel,
    _block_real_network_and_qq,
    proactive_dir,
)


def test_trigger_layer_never_imports_sender_or_channels():
    """静态检查：触发层模块绝不允许 import sender 或 channels。"""
    repo_root = Path(__file__).resolve().parents[2]
    trigger_file = repo_root / "proactive" / "trigger_scheduler.py"
    tree = ast.parse(trigger_file.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
    for mod in imported:
        assert "sender" not in mod, f"触发层禁止导入 sender：{mod}"
        assert not mod.startswith("channels"), f"触发层禁止导入 channels：{mod}"


def test_cannot_forge_approved_message_directly():
    """直接构造 ApprovedProactiveMessage（无内部签发令牌）必须被拒。"""
    with pytest.raises(PermissionError):
        ApprovedProactiveMessage(
            wake_id="w1",
            decision_id="d1",
            trigger_source="schedule:evening",
            recipient_id="BOOS_QQ",
            topic="care",
            content="伪造消息",
            action="send",
            _token=object(),
        )


def test_sender_rejects_raw_string_and_non_credential(proactive_dir):
    """验收场景 #15：绕过判断层直接调用发送层被凭证守卫拒绝，QQ 调用 0 次。"""
    channel = MockQQChannel()
    audit = ProactiveAuditLogger(proactive_dir, clock=FakeClock().now)
    sender = ProactiveSender(
        channel=channel,
        allowed_recipient_id="BOOS_QQ",
        audit_logger=audit,
    )
    with pytest.raises(PermissionError):
        sender.deliver("直接发一段字符串")  # type: ignore[arg-type]
    with pytest.raises(PermissionError):
        sender.deliver({"recipient_id": "BOOS_QQ", "content": "绕过"})  # type: ignore[arg-type]
    assert channel.attempts == 0
    assert len(channel.sent) == 0


def test_sender_rejects_non_boos_recipient(proactive_dir):
    """验收场景 #12：尝试发给非 BOOS 收件人被拒绝并抛错，QQ 通道调用 0 次。"""
    channel = MockQQChannel()
    audit = ProactiveAuditLogger(proactive_dir, clock=FakeClock().now)
    sender = ProactiveSender(
        channel=channel,
        allowed_recipient_id="BOOS_QQ",
        audit_logger=audit,
    )
    msg = _issue_approved_message(
        wake_id="w1",
        decision_id="d1",
        trigger_source="schedule:preferred_slot_1",
        recipient_id="OTHER_USER_QQ",
        topic="care",
        content="你好",
    )
    with pytest.raises(PermissionError):
        sender.deliver(msg)
    assert channel.attempts == 0
    assert len(channel.sent) == 0


def test_sender_retries_once_and_succeeds(proactive_dir):
    """第 1 次失败、第 2 次成功：共调 2 次，发送日志记重试与成功。"""
    channel = MockQQChannel(fail_times=1)
    audit = ProactiveAuditLogger(proactive_dir, clock=FakeClock().now)
    sender = ProactiveSender(
        channel=channel,
        allowed_recipient_id="BOOS_QQ",
        audit_logger=audit,
        retry_on_failure=1,
    )
    msg = _issue_approved_message(
        wake_id="w2",
        decision_id="d2",
        trigger_source="schedule:preferred_slot_1",
        recipient_id="BOOS_QQ",
        topic="task_done",
        content="你要查的那件事已经整理好了。",
    )
    receipt = sender.deliver(msg)
    assert receipt.delivered is True
    assert receipt.attempts == 2
    assert channel.attempts == 2
    assert len(channel.sent) == 1
    sends = audit.read_sends()
    assert len(sends) == 1
    assert sends[0]["delivered"] is True
    assert sends[0]["attempts"] == 2
    assert sends[0]["content"] == "你要查的那件事已经整理好了。"


def test_sender_retries_once_then_stops_on_double_failure(proactive_dir):
    """验收场景 #13：QQ 发送连续失败，只重试 1 次后停，日志记最终失败，不死循环。"""
    channel = MockQQChannel(fail_times=5, error_message="network down")
    audit = ProactiveAuditLogger(proactive_dir, clock=FakeClock().now)
    sender = ProactiveSender(
        channel=channel,
        allowed_recipient_id="BOOS_QQ",
        audit_logger=audit,
        retry_on_failure=1,
    )
    msg = _issue_approved_message(
        wake_id="w3",
        decision_id="d3",
        trigger_source="schedule:preferred_slot_1",
        recipient_id="BOOS_QQ",
        topic="care",
        content="降温了记得添衣。",
    )
    receipt = sender.deliver(msg)
    assert receipt.delivered is False
    assert receipt.attempts == 2
    assert "network down" in receipt.error
    assert channel.attempts == 2
    sends = audit.read_sends()
    assert len(sends) == 1
    assert sends[0]["delivered"] is False
    assert sends[0]["attempts"] == 2
    assert "network down" in sends[0]["error"]
