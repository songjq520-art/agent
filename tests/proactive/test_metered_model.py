# tests/proactive/test_metered_model.py
# 测试：记账网关强制用途「主动消息判断」、3 美元月度上限前置拦截、失败/畸形仍落账。

import json
import pytest

import accounting
from proactive.metered_model import (
    FIXED_PURPOSE,
    MeteredModelGateway,
    MonthlyBudgetExceededError,
)
from tests.proactive.helpers import (
    FakeClock,
    MockModelClient,
    _block_real_network_and_qq,
    ledger_path,
)


def test_metered_gateway_records_fixed_purpose_and_tokens(ledger_path):
    clock = FakeClock()
    client = MockModelClient(
        responses=[
            {
                "text": '{"action": "silent", "topic": "", "reason": "无事"}',
                "usage": {"prompt_tokens": 800, "completion_tokens": 120},
                "cost_usd": 0.0012,
                "model": "deepseek-v4-pro",
            }
        ]
    )
    gw = MeteredModelGateway(
        client,
        ledger_path=ledger_path,
        monthly_budget_usd=3.0,
        clock=clock.now,
    )
    resp = gw.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="deepseek-v4-pro",
        stage="main",
        wake_id="wake_1",
    )
    assert resp["model"] == "deepseek-v4-pro"
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["purpose"] == FIXED_PURPOSE == "主动消息判断"
    assert row["model"] == "deepseek-v4-pro"
    assert row["prompt_tokens"] == 800
    assert row["completion_tokens"] == 120
    assert row["cost_usd"] == pytest.approx(0.0012)
    assert row["trace_id"] == "wake_1"


def test_metered_gateway_blocks_at_3_usd_cap_with_zero_calls(ledger_path):
    clock = FakeClock()
    # 预先写入本月其他模块（日常）已消费 $3.00
    accounting.record_call(
        provider="deepseek",
        model="deepseek-v4-pro",
        cost_usd=3.00,
        purpose="日常",
        caller="chat",
        path=ledger_path,
    )
    client = MockModelClient()
    gw = MeteredModelGateway(
        client,
        ledger_path=ledger_path,
        monthly_budget_usd=3.0,
        clock=clock.now,
    )
    with pytest.raises(MonthlyBudgetExceededError):
        gw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-v4-pro",
            stage="main",
            wake_id="wake_cap",
        )
    assert len(client.calls) == 0


def test_metered_gateway_records_even_when_client_raises_after_call(ledger_path):
    clock = FakeClock()

    class _PartialFailError(RuntimeError):
        def __init__(self):
            super().__init__("stream interrupted")
            self.model_invoked = True
            self.usage = {"prompt_tokens": 300, "completion_tokens": 50}
            self.cost_usd = 0.0004

    client = MockModelClient(responses=[_PartialFailError()])
    gw = MeteredModelGateway(
        client,
        ledger_path=ledger_path,
        monthly_budget_usd=3.0,
        clock=clock.now,
    )
    with pytest.raises(_PartialFailError):
        gw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-v4-pro",
            stage="main",
            wake_id="wake_err",
        )
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1
    assert rows[0]["purpose"] == "主动消息判断"
    assert rows[0]["cost_usd"] == pytest.approx(0.0004)
    assert rows[0]["prompt_tokens"] == 300


def test_metered_gateway_records_unknown_cost_when_usage_missing(ledger_path):
    clock = FakeClock()
    client = MockModelClient(
        responses=[
            {
                "text": "not json at all",
                "usage": None,
                "cost_usd": None,
                "model": "deepseek-v4-pro",
            }
        ]
    )
    gw = MeteredModelGateway(
        client,
        ledger_path=ledger_path,
        monthly_budget_usd=3.0,
        clock=clock.now,
    )
    gw.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="deepseek-v4-pro",
        stage="main",
        wake_id="wake_nou",
    )
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1
    assert rows[0]["purpose"] == "主动消息判断"
    assert rows[0]["status"] == "unknown_cost"
    assert rows[0]["cost_usd"] is None
