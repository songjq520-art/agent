# proactive/decision_engine.py
# 主动消息判断层（核心，每条消息必经）：
#   Step 0：三路开关硬短路（全局关 / 偏好损坏 / 偏好暂停 / 聊天暂停标志）→ 0 token
#   Stage 1a：本地规则初筛（3 美元月顶 / 每日发送上限 / 自检异常不绕时段 / 刚聊完静默窗 / 非偏好时段）→ 0 token
#   Stage 1b：可选小模型预筛（一期默认关闭，配置可开）
#   Stage 2：主力模型正式判断（经 MeteredModelGateway 强制记账）
#   后置校验：禁空内容、绝不提话题、话题冷却、敏感词防泄密、绝不假设已醒、防重复句；
#             影子模式下保留 action="send" 与拟发全文落判断日志、不签发发送凭证；
#             非影子模式才通过内部令牌签发 ApprovedProactiveMessage。
#   try...finally 保证每次 evaluate() 必落 1 条 decision_log.jsonl。

from __future__ import annotations

from datetime import datetime, timedelta
import json
import re
from typing import Any, Callable
import uuid

from proactive.audit_logger import ProactiveAuditLogger
from proactive.config_store import (
    PreferenceLoadError,
    ProactiveConfig,
    ProactiveConfigStore,
    ProactivePreferences,
    to_local_dt,
)
from proactive.context_builder import (
    ProactiveContext,
    ProactiveContextBuilder,
    next_preferred_window_start,
    parse_iso_dt,
)
from proactive.metered_model import (
    MeteredModelGateway,
    MonthlyBudgetExceededError,
)
from proactive.models import (
    DecisionResult,
    WakeRequest,
    _issue_approved_message,
)
from proactive.prompt_templates import build_main_messages, build_prescreen_messages

# 绝不假设 BOOS 已醒的硬禁用措辞（场景 #9，验收标准 §三.4）
ASSUMED_AWAKE_PHRASES = (
    "睡醒啦",
    "睡醒了",
    "醒啦",
    "醒了吗",
    "醒了没",
    "起床了吗",
    "起床啦",
    "起来了吗",
    "起来啦",
    "刚醒",
    "早安",
    "睡得好吗",
)

# 密钥/密码/验证码等敏感信息防泄密正则
_SENSITIVE_RE = re.compile(
    r"(?:[Bb]earer\s+\S+|(?:sk|pk|ghp|github_pat|AKIA)[-_A-Za-z0-9]{10,}|"
    r"(?:api[_-]?key|password|secret|token|密钥|密码|验证码)\s*[:=：]\s*\S+)",
    re.I,
)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """严格提取单个 JSON 对象（兼容模型外包 ```json ... ``` 围栏）。"""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


class ProactiveDecisionEngine:
    """主动消息判断引擎（所有主动消息的唯一决策与凭证签发点）。"""

    def __init__(
        self,
        config_store: ProactiveConfigStore,
        context_builder: ProactiveContextBuilder,
        model_gateway: MeteredModelGateway,
        audit_logger: ProactiveAuditLogger,
        *,
        clock: Callable[[], datetime] | None = None,
    ):
        self._config_store = config_store
        self._context_builder = context_builder
        self._model_gateway = model_gateway
        self._audit_logger = audit_logger
        self._clock = clock

    def _now(self, tz_name: str = "Asia/Shanghai") -> datetime:
        raw = self._clock() if self._clock is not None else None
        return to_local_dt(raw, tz_name)

    def _is_topic_in_cooldown(
        self,
        topic: str,
        topic_last_sent: dict[str, str],
        now: datetime,
        cooldown_hours: int,
        tz_name: str,
    ) -> bool:
        if not topic or cooldown_hours <= 0:
            return False
        last_iso = topic_last_sent.get(topic)
        if not last_iso:
            return False
        last_dt = parse_iso_dt(last_iso, tz_name)
        if last_dt is None:
            return False
        return (now - last_dt) < timedelta(hours=cooldown_hours)

    def _record_defer_state(self, state: dict[str, Any], wake: WakeRequest, reason: str, defer_until: str | None) -> None:
        state["last_defer"] = {
            "wake_id": wake.wake_id,
            "source": wake.source,
            "reason": reason,
            "defer_until": defer_until,
            "at": wake.triggered_at,
        }
        self._config_store.save_state(state)

    def evaluate(self, wake: WakeRequest) -> DecisionResult:
        decision_id = "dec_" + uuid.uuid4().hex[:12]
        config = self._config_store.load_config()
        result: DecisionResult | None = None

        try:
            # ---------- Step 0: 硬短路（0 token，不读记忆、不调模型） ----------
            if not config.enabled:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="global_switch_disabled",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="step0",
                )
                return result

            try:
                preferences = self._config_store.load_preferences()
            except PreferenceLoadError as exc:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="preference_parse_error",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="step0",
                    metadata={"error": str(exc)},
                )
                return result

            if preferences.paused:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="preference_paused",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="step0",
                )
                return result

            state = self._config_store.load_state(config.timezone)
            if bool(state.get("chat_paused")):
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="chat_command_paused",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="step0",
                )
                return result

            # ---------- 组装只读上下文 ----------
            local_now = self._now(config.timezone)
            ctx = self._context_builder.build(
                config=config,
                preferences=preferences,
                state=state,
                trigger_source=wake.source,
                event_payload=wake.event_payload,
                now=local_now,
            )

            # ---------- Stage 1a: 本地确定性规则初筛（0 token） ----------
            if self._model_gateway.is_monthly_budget_exceeded():
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="monthly_budget_exceeded",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="stage1a",
                )
                return result

            effective_send_limit = min(config.daily_send_limit, preferences.daily_max_sends)
            if ctx.daily_send_count >= effective_send_limit:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="daily_send_limit_reached",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="stage1a",
                )
                return result

            # 硬线（验收标准 §二.6 & 场景 #8）：自检异常绝不绕过偏好时段
            if wake.source.startswith("event:self_check_anomaly") and not ctx.in_preferred_window:
                defer_until = next_preferred_window_start(ctx.now, preferences.preferred_windows)
                self._record_defer_state(state, wake, "outside_preferred_window_hard_guard", defer_until)
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="defer",
                    reason="outside_preferred_window_hard_guard",
                    defer_until=defer_until,
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="stage1a",
                )
                return result

            # 刚聊完静默窗（场景 #3，参考 45 分钟）
            if (
                ctx.minutes_since_last_user_msg is not None
                and ctx.minutes_since_last_user_msg < config.recent_chat_quiet_minutes
            ):
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="recent_chat_quiet_window",
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="stage1a",
                )
                return result

            # 定时触发落在偏好时段与傍晚起床窗口之外且无硬事由 → 延后到偏好时段
            if (
                wake.source.startswith("schedule:")
                and not ctx.in_preferred_window
                and not ctx.in_evening_wake_window
                and not ctx.has_completed_authorized_matter()
            ):
                defer_until = next_preferred_window_start(ctx.now, preferences.preferred_windows)
                self._record_defer_state(state, wake, "outside_preferred_window", defer_until)
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="defer",
                    reason="outside_preferred_window",
                    defer_until=defer_until,
                    short_circuited=True,
                    model_called=False,
                    shadow_mode=config.shadow_mode,
                    stage="stage1a",
                )
                return result

            # 事件触发自带话题在冷却期且无新进展 → 静默
            if wake.event_payload:
                ev_topic = str(wake.event_payload.get("topic") or "").strip()
                ev_new = bool(wake.event_payload.get("has_new_progress", False))
                if ev_topic and not ev_new and self._is_topic_in_cooldown(
                    ev_topic, ctx.topic_last_sent, ctx.now, config.topic_cooldown_hours, config.timezone
                ):
                    result = DecisionResult(
                        decision_id=decision_id,
                        wake_id=wake.wake_id,
                        action="silent",
                        reason="topic_in_cooldown",
                        topic=ev_topic,
                        short_circuited=True,
                        model_called=False,
                        shadow_mode=config.shadow_mode,
                        stage="stage1a",
                    )
                    return result

            # ---------- Stage 1b: 可选小模型预筛（一期默认关） ----------
            model_called = False
            if config.prescreen_enabled:
                try:
                    pre_resp = self._model_gateway.complete(
                        messages=build_prescreen_messages(ctx),
                        model=config.prescreen_model,
                        max_tokens=150,
                        stage="prescreen",
                        wake_id=wake.wake_id,
                    )
                    model_called = True
                except MonthlyBudgetExceededError:
                    result = DecisionResult(
                        decision_id=decision_id,
                        wake_id=wake.wake_id,
                        action="silent",
                        reason="monthly_budget_exceeded",
                        short_circuited=True,
                        model_called=False,
                        shadow_mode=config.shadow_mode,
                        stage="stage1b",
                    )
                    return result
                except Exception as exc:
                    result = DecisionResult(
                        decision_id=decision_id,
                        wake_id=wake.wake_id,
                        action="silent",
                        reason="prescreen_model_error",
                        model_called=True,
                        shadow_mode=config.shadow_mode,
                        stage="stage1b",
                        metadata={"error": str(exc)},
                    )
                    return result

                pre_obj = _extract_json_object(str(pre_resp.get("text") or ""))
                if pre_obj is None:
                    result = DecisionResult(
                        decision_id=decision_id,
                        wake_id=wake.wake_id,
                        action="silent",
                        reason="malformed_prescreen_output",
                        model_called=True,
                        shadow_mode=config.shadow_mode,
                        stage="stage1b",
                    )
                    return result
                pre_action = str(pre_obj.get("action") or "").strip().lower()
                if pre_action in ("silent", "defer"):
                    pre_reason = str(pre_obj.get("reason") or f"prescreen_{pre_action}").strip()
                    defer_until = (
                        next_preferred_window_start(ctx.now, preferences.preferred_windows)
                        if pre_action == "defer"
                        else None
                    )
                    if pre_action == "defer":
                        self._record_defer_state(state, wake, pre_reason, defer_until)
                    result = DecisionResult(
                        decision_id=decision_id,
                        wake_id=wake.wake_id,
                        action=pre_action,
                        reason=pre_reason,
                        defer_until=defer_until,
                        model_called=True,
                        shadow_mode=config.shadow_mode,
                        stage="stage1b",
                    )
                    return result

            # ---------- Stage 2: 主力模型正式判断 ----------
            try:
                main_resp = self._model_gateway.complete(
                    messages=build_main_messages(ctx),
                    model=config.main_model,
                    max_tokens=500,
                    stage="main",
                    wake_id=wake.wake_id,
                )
                model_called = True
            except MonthlyBudgetExceededError:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="monthly_budget_exceeded",
                    short_circuited=not model_called,
                    model_called=model_called,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                )
                return result
            except Exception as exc:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="model_call_failed",
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                    metadata={"error": str(exc)},
                )
                return result

            parsed = _extract_json_object(str(main_resp.get("text") or ""))
            if parsed is None:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="malformed_model_output",
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                )
                return result

            action = str(parsed.get("action") or "").strip().lower()
            topic = str(parsed.get("topic") or "").strip()
            reason = str(parsed.get("reason") or "").strip() or f"model_{action}"
            content = str(parsed.get("content") or "").strip()
            has_new_progress = bool(parsed.get("has_new_progress", False))
            defer_until = parsed.get("defer_until")

            if action not in ("send", "silent", "defer"):
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason="invalid_model_action",
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                )
                return result

            if action == "silent":
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason=reason,
                    topic=topic,
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                )
                return result

            if action == "defer":
                defer_str = str(defer_until) if defer_until else next_preferred_window_start(ctx.now, preferences.preferred_windows)
                self._record_defer_state(state, wake, reason, defer_str)
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="defer",
                    reason=reason,
                    topic=topic,
                    defer_until=defer_str,
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="stage2",
                )
                return result

            # ---------- 后置安全与防扰校验（仅 action == "send"） ----------
            downgrade_reason = self._post_validate_send(
                content=content,
                topic=topic,
                has_new_progress=has_new_progress,
                ctx=ctx,
                config=config,
                preferences=preferences,
            )
            if downgrade_reason is not None:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="silent",
                    reason=downgrade_reason,
                    topic=topic,
                    model_called=True,
                    shadow_mode=config.shadow_mode,
                    stage="post_check",
                )
                return result

            completed_task_ids = ctx.completed_authorized_task_ids()

            # 影子模式：保留 action="send" 与拟发全文落判断日志，不签发发送凭证、不真发
            if config.shadow_mode:
                result = DecisionResult(
                    decision_id=decision_id,
                    wake_id=wake.wake_id,
                    action="send",
                    reason=reason,
                    topic=topic,
                    content=content,
                    model_called=True,
                    shadow_mode=True,
                    stage="stage2",
                    approved_message=None,
                    completed_task_ids=completed_task_ids,
                )
                return result

            # 正式签发发送凭证（Capability Guard）
            approved = _issue_approved_message(
                wake_id=wake.wake_id,
                decision_id=decision_id,
                trigger_source=wake.source,
                recipient_id=config.allowed_recipient_id,
                topic=topic or "general",
                content=content,
            )
            result = DecisionResult(
                decision_id=decision_id,
                wake_id=wake.wake_id,
                action="send",
                reason=reason,
                topic=topic or "general",
                content=content,
                model_called=True,
                shadow_mode=False,
                stage="stage2",
                approved_message=approved,
                completed_task_ids=completed_task_ids,
            )
            return result
        finally:
            # 统一出口：无论短路、正常、降级或影子模式，每次评估必落 1 条判断日志
            final = result or DecisionResult(
                decision_id=decision_id,
                wake_id=wake.wake_id,
                action="silent",
                reason="internal_error",
                model_called=False,
                shadow_mode=config.shadow_mode,
                stage="error",
            )
            log_entry: dict[str, Any] = {
                "wake_id": final.wake_id,
                "decision_id": final.decision_id,
                "trigger_source": wake.source,
                "triggered_at": wake.triggered_at,
                "action": final.action,
                "reason": final.reason,
                "topic": final.topic,
                "short_circuited": final.short_circuited,
                "model_called": final.model_called,
                "shadow_mode": final.shadow_mode,
                "stage": final.stage,
            }
            if final.action == "send":
                log_entry["content"] = final.content
            if final.defer_until:
                log_entry["defer_until"] = final.defer_until
            self._audit_logger.log_decision(log_entry)

    def _post_validate_send(
        self,
        *,
        content: str,
        topic: str,
        has_new_progress: bool,
        ctx: ProactiveContext,
        config: ProactiveConfig,
        preferences: ProactivePreferences,
    ) -> str | None:
        if not content:
            return "empty_content"

        # 绝不提话题过滤
        for forbidden in preferences.forbidden_topics:
            kw = forbidden.strip()
            if kw and (kw in topic or kw in content):
                return "forbidden_topic_blocked"

        # 同话题冷却去重（无新进展时拦）
        if topic and not has_new_progress and self._is_topic_in_cooldown(
            topic, ctx.topic_last_sent, ctx.now, config.topic_cooldown_hours, config.timezone
        ):
            return "topic_in_cooldown"

        # 密钥/密码/验证码防泄密
        if _SENSITIVE_RE.search(content):
            return "sensitive_content_blocked"

        # 绝不假设 BOOS 已醒（验收标准 §三.4 & 场景 #9）
        if preferences.style_rules.get("never_assume_awake", True) and not ctx.user_explicitly_said_awake:
            for phrase in ASSUMED_AWAKE_PHRASES:
                if phrase in content:
                    return "assumed_awake_blocked"

        # 防复制上次主动消息
        if isinstance(ctx.last_proactive_message, dict):
            prev_content = str(ctx.last_proactive_message.get("content") or "").strip()
            if prev_content and prev_content == content:
                return "duplicate_message_blocked"

        return None
