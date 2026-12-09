# proactive/metered_model.py
# 主动消息判断专用记账网关：
#   - 强制用途固定写「主动消息判断」（不可关闭、不可篡改）；
#   - 调用前先查当月全系统累计消费（accounting.monthly_summary），>= 3.0 美元直接拦截（0 调用）；
#   - 调用后（含畸形文本返回与失败后携带 usage 的异常）必落账到十二现有 accounting 持久账本；
#   - 不直接 import requests 或直连 HTTP，彻底杜绝绕过记账的调用路径。

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import accounting
from proactive.config_store import (
    FIXED_PURPOSE_LABEL,
    HARD_MONTHLY_BUDGET_CAP_USD,
    to_local_dt,
)

FIXED_PURPOSE = FIXED_PURPOSE_LABEL


class MonthlyBudgetExceededError(RuntimeError):
    """当月全系统大模型累计消费已达 3 美元上限，拒绝发起主动消息判断调用。"""


class MeteredModelGateway:
    """包装底层模型客户端与 accounting 持久账本的唯一调用网关。"""

    def __init__(
        self,
        model_client: Any,
        *,
        ledger_path: str | Path | None = None,
        monthly_budget_usd: float = HARD_MONTHLY_BUDGET_CAP_USD,
        clock: Callable[[], datetime] | None = None,
        tz_name: str = "Asia/Shanghai",
        provider: str = "deepseek",
        budget_tracker: Any = None,
    ):
        self._model_client = model_client
        self._ledger_path = Path(ledger_path) if ledger_path is not None else None
        self._monthly_budget_usd = min(float(monthly_budget_usd), HARD_MONTHLY_BUDGET_CAP_USD)
        self._clock = clock
        self._tz_name = tz_name
        self._provider = provider
        self._budget_tracker = budget_tracker

    def _current_month(self) -> str:
        raw = self._clock() if self._clock is not None else None
        return to_local_dt(raw, self._tz_name).strftime("%Y-%m")

    def monthly_spent_usd(self) -> float:
        """查询当前自然月全系统累计消费（并入十二现有 accounting 账本）。"""
        month = self._current_month()
        summary = accounting.monthly_summary(month, path=self._ledger_path)
        total = float(summary.get("total_usd") or 0.0)
        if self._budget_tracker is not None and getattr(self._budget_tracker, "month", None) == month:
            total = max(total, float(getattr(self._budget_tracker, "total_cost_usd", 0.0) or 0.0))
        return total

    def is_monthly_budget_exceeded(self) -> bool:
        return self.monthly_spent_usd() >= self._monthly_budget_usd

    def _ledger_count(self) -> int:
        return len(accounting.read_calls(path=self._ledger_path))

    def complete(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        max_tokens: int = 500,
        stage: str = "main",
        wake_id: str = "",
    ) -> dict[str, Any]:
        """执行一次受月度预算门控和强制记账的模型调用。"""
        if self.is_monthly_budget_exceeded():
            raise MonthlyBudgetExceededError(
                f"当月全系统累计花费已达上限 ${self._monthly_budget_usd:.2f}，拒绝调用模型"
            )

        caller = f"proactive.{stage}"
        before_count = self._ledger_count()
        result: dict[str, Any] | None = None
        recorded = False
        invoked_error: Exception | None = None

        try:
            if hasattr(self._model_client, "complete"):
                result = self._model_client.complete(
                    messages=messages,
                    model=model,
                    max_tokens=max_tokens,
                    purpose=FIXED_PURPOSE,
                    caller=caller,
                )
            elif hasattr(self._model_client, "chat_messages"):
                # 兼容十二现有 DeepSeekProvider.chat_messages
                result = self._model_client.chat_messages(
                    messages,
                    ledger="chat",
                    trace_id=wake_id,
                    model=model,
                    max_tokens=max_tokens,
                    purpose=FIXED_PURPOSE,
                    caller=caller,
                )
            else:
                raise TypeError("model_client 缺少 complete 或 chat_messages 方法")
            return dict(result or {})
        except Exception as exc:
            invoked_error = exc
            raise
        finally:
            after_count = self._ledger_count()
            if after_count > before_count:
                recorded = True
            if not recorded:
                if result is not None:
                    usage = result.get("usage")
                    cost_usd = result.get("cost_usd")
                    actual_model = result.get("model") or model
                    status = "ok" if cost_usd is not None else "unknown_cost"
                    accounting.record_call(
                        provider=self._provider,
                        model=actual_model,
                        cost_usd=cost_usd,
                        usage=usage,
                        purpose=FIXED_PURPOSE,
                        caller=caller,
                        ledger_book="chat",
                        trace_id=wake_id,
                        status=status,
                        path=self._ledger_path,
                    )
                elif invoked_error is not None and (
                    getattr(invoked_error, "model_invoked", False)
                    or getattr(invoked_error, "usage", None) is not None
                    or getattr(invoked_error, "cost_usd", None) is not None
                ):
                    usage = getattr(invoked_error, "usage", None)
                    cost_usd = getattr(invoked_error, "cost_usd", None)
                    status = "ok" if cost_usd is not None else "unknown_cost"
                    accounting.record_call(
                        provider=self._provider,
                        model=model,
                        cost_usd=cost_usd,
                        usage=usage,
                        purpose=FIXED_PURPOSE,
                        caller=caller,
                        ledger_book="chat",
                        trace_id=wake_id,
                        status=status,
                        path=self._ledger_path,
                    )
