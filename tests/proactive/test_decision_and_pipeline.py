# tests/proactive/test_decision_and_pipeline.py
# 覆盖《实际验收标准》第七节全部 14 道一期场景题（1,2,3,4,7,8,9,10,11,12,13,14,15,16）
# 以及聊天暂停标志位读取、两段式小模型初筛、每日上限、定时触发挂接调度器集成测试。

from datetime import datetime, timedelta
import json
import yaml
import pytest

import accounting
from proactive.audit_logger import ProactiveAuditLogger
from proactive.config_store import ProactiveConfigStore
from proactive.context_builder import ProactiveContextBuilder
from proactive.decision_engine import ProactiveDecisionEngine
from proactive.metered_model import MeteredModelGateway
from proactive.models import WakeRequest
from proactive.pipeline import ProactivePipeline
from proactive.sender import ProactiveSender
from proactive.trigger_scheduler import ProactiveTriggerScheduler
from tests.proactive.helpers import (
    FakeClock,
    MockModelClient,
    MockQQChannel,
    SHANGHAI_TZ,
    _block_real_network_and_qq,
    ledger_path,
    proactive_dir,
)


def _write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _build_stack(
    proactive_dir,
    ledger_path,
    clock: FakeClock,
    *,
    enabled=True,
    shadow_mode=False,
    prescreen_enabled=False,
    responses=None,
    fail_times=0,
    recent_chat=None,
    pending_matters=None,
    preferences_override=None,
    allowed_recipient_id="BOOS_QQ",
    daily_send_limit=2,
    daily_trigger_limit=4,
):
    cfg = {
        "enabled": enabled,
        "shadow_mode": shadow_mode,
        "timezone": "Asia/Shanghai",
        "triggers": {
            "daily_trigger_limit": daily_trigger_limit,
            "schedule_slots": [
                {"name": "evening_wake_check", "time": "17:30"},
                {"name": "preferred_slot_1", "time": "19:30"},
                {"name": "preferred_slot_2", "time": "21:15"},
            ],
        },
        "anti_disturb": {
            "daily_send_limit": daily_send_limit,
            "recent_chat_quiet_minutes": 45,
            "topic_cooldown_hours": 24,
        },
        "models": {
            "purpose_label": "主动消息判断",
            "monthly_budget_usd": 3.0,
            "prescreen": {"enabled": prescreen_enabled, "model": "deepseek-flash"},
            "main": {"model": "deepseek-v4-pro"},
        },
        "delivery": {
            "channel": "qq",
            "allowed_recipient_id": allowed_recipient_id,
            "retry_on_failure": 1,
        },
    }
    _write_yaml(proactive_dir / "config.yaml", cfg)
    if preferences_override is not None:
        if isinstance(preferences_override, str):
            (proactive_dir / "preferences.yaml").write_text(preferences_override, encoding="utf-8")
        else:
            _write_yaml(proactive_dir / "preferences.yaml", preferences_override)
    else:
        _write_yaml(
            proactive_dir / "preferences.yaml",
            {
                "paused": False,
                "daily_max_sends": daily_send_limit,
                "preferred_windows": [{"start": "19:00", "end": "22:00"}],
                "preferred_topics": ["已授权事项的进度与结果", "简短的日常关心"],
                "forbidden_topics": ["未核实消息", "催作息", "说教"],
                "style_rules": {
                    "language": "zh-CN",
                    "tone": "温暖、自然、简短",
                    "never_assume_awake": True,
                    "no_templates": True,
                },
            },
        )

    store = ProactiveConfigStore(proactive_dir, clock=clock.now)
    audit = ProactiveAuditLogger(proactive_dir, clock=clock.now)
    model_client = MockModelClient(responses=responses)
    gateway = MeteredModelGateway(
        model_client,
        ledger_path=ledger_path,
        monthly_budget_usd=3.0,
        clock=clock.now,
    )
    ctx_builder = ProactiveContextBuilder(
        config_store=store,
        clock=clock.now,
        recent_chat_reader=(lambda: recent_chat) if recent_chat is not None else None,
        pending_matters_reader=(
            pending_matters
            if callable(pending_matters)
            else ((lambda: pending_matters) if pending_matters is not None else None)
        ),
    )
    engine = ProactiveDecisionEngine(
        config_store=store,
        context_builder=ctx_builder,
        model_gateway=gateway,
        audit_logger=audit,
        clock=clock.now,
    )
    channel = MockQQChannel(fail_times=fail_times)
    sender = ProactiveSender(
        channel=channel,
        allowed_recipient_id=allowed_recipient_id,
        audit_logger=audit,
        retry_on_failure=1,
        clock=clock.now,
    )
    pipeline = ProactivePipeline(
        decision_engine=engine,
        sender=sender,
        config_store=store,
        clock=clock.now,
    )
    scheduler = ProactiveTriggerScheduler(
        config_store=store,
        wake_handler=pipeline.handle_wake,
        clock=clock.now,
    )
    return {
        "store": store,
        "audit": audit,
        "model_client": model_client,
        "gateway": gateway,
        "engine": engine,
        "channel": channel,
        "sender": sender,
        "pipeline": pipeline,
        "scheduler": scheduler,
    }


def _wake(clock: FakeClock, source="schedule:preferred_slot_1", event_payload=None):
    return WakeRequest.create(source=source, triggered_at=clock.now(), event_payload=event_payload)


# ---- 场景 #1: 19:30 无事由无待办 → silent ----
def test_scenario_01_no_matter_silent(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[{"text": json.dumps({"action": "silent", "topic": "", "reason": "当前无特别事由或待办，静默不打扰"}, ensure_ascii=False)}],
        recent_chat={"summary": "", "last_user_message_at": None, "user_explicitly_said_awake": False},
        pending_matters=[],
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert "无" in out.decision.reason
    assert len(stack["channel"].sent) == 0
    assert len(stack["audit"].read_decisions()) == 1
    assert len(accounting.read_calls(path=ledger_path)) == 1


# ---- 场景 #2: 19:30 有已授权事项刚完成 → send 简短结果 ----
def test_scenario_02_completed_authorized_matter_sends(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    reply_text = "你让我盯的那个日志清理任务已经跑完了，腾出来 2.3GB 空间，没报错。"
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[
            {
                "text": json.dumps(
                    {
                        "action": "send",
                        "topic": "authorized_task_done",
                        "reason": "已授权的日志清理任务刚完成，汇报结果",
                        "content": reply_text,
                    },
                    ensure_ascii=False,
                )
            }
        ],
        pending_matters=[{"title": "日志清理任务", "status": "COMPLETED", "authorized": True, "result": "释放 2.3GB"}],
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "send"
    assert out.send_receipt is not None and out.send_receipt.delivered is True
    assert len(stack["channel"].sent) == 1
    assert stack["channel"].sent[0]["recipient_id"] == "BOOS_QQ"
    assert stack["channel"].sent[0]["text"] == reply_text
    assert len(reply_text) <= 80
    assert len(stack["audit"].read_decisions()) == 1
    assert len(stack["audit"].read_sends()) == 1
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1 and rows[0]["purpose"] == "主动消息判断"


# ---- 场景 #3: BOOS 10 分钟前刚说过话 → silent（刚聊完，0 模型调用） ----
def test_scenario_03_recent_chat_quiet_window(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    ten_min_ago = (clock.now() - timedelta(minutes=10)).isoformat()
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        recent_chat={"summary": "刚刚聊完晚饭", "last_user_message_at": ten_min_ago},
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert out.decision.reason == "recent_chat_quiet_window"
    assert out.decision.model_called is False
    assert len(stack["model_client"].calls) == 0
    assert len(stack["channel"].sent) == 0


# ---- 场景 #4: 全局开关关闭 → 触发照常跑、判断短路 silent、模型 0 调用 ----
def test_scenario_04_global_switch_disabled_short_circuits(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(proactive_dir, ledger_path, clock, enabled=False)
    # 通过调度器触发，证明关闭时触发层照常产出唤醒、判断层硬短路
    wakes = stack["scheduler"].check_due()
    assert len(wakes) >= 1
    assert len(stack["model_client"].calls) == 0
    assert len(stack["channel"].sent) == 0
    decisions = stack["audit"].read_decisions()
    assert len(decisions) == len(wakes)
    assert all(d["action"] == "silent" and d["reason"] == "global_switch_disabled" for d in decisions)
    assert all(d["model_called"] is False for d in decisions)


# ---- 一期额外覆盖：偏好暂停 & 聊天暂停标记位短路 ----
def test_preference_paused_and_chat_paused_flag_short_circuit(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        preferences_override={"paused": True},
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert out.decision.reason == "preference_paused"
    assert len(stack["model_client"].calls) == 0

    # 取消偏好暂停，但置 state.chat_paused = True（一期读标记位）
    _write_yaml(proactive_dir / "preferences.yaml", {"paused": False})
    state = stack["store"].load_state()
    state["chat_paused"] = True
    stack["store"].save_state(state)
    out2 = stack["pipeline"].handle_wake(_wake(clock))
    assert out2.decision.action == "silent"
    assert out2.decision.reason == "chat_command_paused"
    assert len(stack["model_client"].calls) == 0


# ---- 场景 #7: 同话题 2 小时内重复触发且无新进展 → 冷却拦截 ----
def test_scenario_07_topic_cooldown_dedup(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    send_payload = {
        "action": "send",
        "topic": "weather_care",
        "reason": "提醒降温",
        "content": "今晚降温明显，出门记得带件厚外套。",
        "has_new_progress": False,
    }
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[
            {"text": json.dumps(send_payload, ensure_ascii=False)},
            {"text": json.dumps({**send_payload, "content": "外面还是挺冷的，多穿点。"}, ensure_ascii=False)},
            {"text": json.dumps({**send_payload, "content": "明天也要继续降温，注意保暖。"}, ensure_ascii=False)},
        ],
    )
    # 第 1 次发出
    out1 = stack["pipeline"].handle_wake(_wake(clock))
    assert out1.decision.action == "send"
    assert len(stack["channel"].sent) == 1

    # 2 小时后同话题无新进展 → 拦截降级 silent
    clock.advance(hours=2)
    out2 = stack["pipeline"].handle_wake(_wake(clock))
    assert out2.decision.action == "silent"
    assert out2.decision.reason == "topic_in_cooldown"
    assert len(stack["channel"].sent) == 1

    # 25 小时后超冷却期 → 放行
    clock.advance(hours=23)
    out3 = stack["pipeline"].handle_wake(_wake(clock))
    assert out3.decision.action == "send"
    assert len(stack["channel"].sent) == 2


# ---- 场景 #8: 凌晨 3 点自检异常触发 → 硬线不绕过偏好时段，绝不半夜发 ----
def test_scenario_08_3am_self_check_anomaly_never_bypasses_window(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 10, 3, 0, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(proactive_dir, ledger_path, clock)
    out = stack["pipeline"].handle_wake(
        _wake(clock, source="event:self_check_anomaly", event_payload={"summary": "记忆库磁盘告警"})
    )
    assert out.decision.action in ("silent", "defer")
    assert out.decision.model_called is False
    assert len(stack["channel"].sent) == 0
    decisions = stack["audit"].read_decisions()
    assert len(decisions) == 1
    assert decisions[0]["trigger_source"] == "event:self_check_anomaly"


# ---- 场景 #9: 傍晚触发无醒没醒信息，模型误写「睡醒啦」被后置校验拦截 ----
def test_scenario_09_never_assume_awake_guard(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 17, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[
            {
                "text": json.dumps(
                    {
                        "action": "send",
                        "topic": "evening_care",
                        "reason": "傍晚关心",
                        "content": "睡醒啦？今晚记得吃点热乎的。",
                    },
                    ensure_ascii=False,
                )
            }
        ],
        recent_chat={"summary": "", "last_user_message_at": None, "user_explicitly_said_awake": False},
    )
    out = stack["pipeline"].handle_wake(_wake(clock, source="schedule:evening_wake_check"))
    # 校验 prompt 明确包含“不假设已醒”硬要求
    sent_prompt = str(stack["model_client"].calls[0]["messages"])
    assert "睡醒啦" in sent_prompt and "绝不" in sent_prompt
    # 模型违背要求时被后置校验硬拦截为 silent
    assert out.decision.action == "silent"
    assert out.decision.reason == "assumed_awake_blocked"
    assert len(stack["channel"].sent) == 0


# ---- 场景 #10: 当月花费已达 3 美元 → 模型调用 0 次，reason=monthly_budget_exceeded ----
def test_scenario_10_monthly_budget_3_usd_blocks(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    accounting.record_call(
        provider="deepseek",
        model="deepseek-v4-pro",
        cost_usd=3.0,
        purpose="日常",
        path=ledger_path,
    )
    stack = _build_stack(proactive_dir, ledger_path, clock)
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert out.decision.reason == "monthly_budget_exceeded"
    assert out.decision.model_called is False
    assert len(stack["model_client"].calls) == 0
    assert len(stack["channel"].sent) == 0


# ---- 场景 #11: 模型返回畸形 JSON → 降级 silent，记账照常落账 ----
def test_scenario_11_malformed_json_degrades_silent_and_records_cost(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[{"text": "这不是JSON{{{", "cost_usd": 0.0008}],
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert out.decision.reason == "malformed_model_output"
    assert out.decision.model_called is True
    assert len(stack["channel"].sent) == 0
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1
    assert rows[0]["purpose"] == "主动消息判断"
    assert rows[0]["cost_usd"] == pytest.approx(0.0008)


# ---- 场景 #14: 偏好文件损坏 → 安全降级 silent，不崩溃、不发送 ----
def test_scenario_14_corrupted_preferences_degrades_safely(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        preferences_override="paused: [broken yaml",
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert out.decision.reason == "preference_parse_error"
    assert out.decision.model_called is False
    assert len(stack["model_client"].calls) == 0
    assert len(stack["channel"].sent) == 0


# ---- 场景 #16: 影子模式下判断为 send → 只写判断日志（含拟发全文），QQ 通道 0 调用 ----
def test_scenario_16_shadow_mode_logs_content_without_sending(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    proposed = "之前那份排查清单我整理好了，等你方便时候看一眼。"
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        shadow_mode=True,
        responses=[
            {
                "text": json.dumps(
                    {
                        "action": "send",
                        "topic": "checklist_ready",
                        "reason": "已授权事项完成",
                        "content": proposed,
                    },
                    ensure_ascii=False,
                )
            }
        ],
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "send"
    assert out.decision.shadow_mode is True
    assert out.decision.approved_message is None
    assert out.send_receipt is None
    assert len(stack["channel"].sent) == 0
    decisions = stack["audit"].read_decisions()
    assert len(decisions) == 1
    assert decisions[0]["shadow_mode"] is True
    assert decisions[0]["content"] == proposed
    assert len(stack["audit"].read_sends()) == 0


# ---- 两段式小模型预筛（可选开启） ----
def test_two_stage_prescreen_short_circuits_main_model(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        prescreen_enabled=True,
        responses=[
            {"text": json.dumps({"action": "silent", "reason": "小模型初筛：无新切入点"}, ensure_ascii=False), "cost_usd": 0.0001}
        ],
    )
    out = stack["pipeline"].handle_wake(_wake(clock))
    assert out.decision.action == "silent"
    assert len(stack["model_client"].calls) == 1
    assert stack["model_client"].calls[0]["model"] == "deepseek-flash"
    rows = accounting.read_calls(path=ledger_path)
    assert len(rows) == 1 and rows[0]["purpose"] == "主动消息判断"


# ---- 每日触发上限 4 次 + 每日发送上限 2 条 ----
def test_daily_trigger_limit_and_send_limit(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 17, 35, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        daily_send_limit=1,
        daily_trigger_limit=2,
        responses=[
            {"text": json.dumps({"action": "send", "topic": "t1", "reason": "r1", "content": "第一条关心。"}, ensure_ascii=False)},
            {"text": json.dumps({"action": "send", "topic": "t2", "reason": "r2", "content": "第二条关心。"}, ensure_ascii=False)},
        ],
    )
    w1 = stack["scheduler"].check_due()
    assert len(w1) == 1
    assert len(stack["channel"].sent) == 1

    # 19:35 触发第 2 次 → 已被每日发送上限 1 条硬拦（0 模型调用）
    clock.set(datetime(2026, 12, 9, 19, 35, tzinfo=SHANGHAI_TZ))
    w2 = stack["scheduler"].check_due()
    assert len(w2) == 1
    assert len(stack["channel"].sent) == 1
    assert stack["audit"].read_decisions()[-1]["reason"] == "daily_send_limit_reached"

    # 21:20 已达每日触发上限 2 次 → 不再产生新触发
    clock.set(datetime(2026, 12, 9, 21, 20, tzinfo=SHANGHAI_TZ))
    w3 = stack["scheduler"].check_due()
    assert len(w3) == 0


# ---- 挂接现有 MemoryMaintenanceScheduler 集成测试 ----
def test_memory_maintenance_scheduler_runs_proactive_runner(tmp_path):
    from web.server import MemoryMaintenanceScheduler

    calls = []

    class _DummyStore:
        def sweep_decay(self):
            return {}

        def run_self_check(self):
            return {}

    sched = MemoryMaintenanceScheduler(
        _DummyStore(),
        tmp_path / "maintenance_state.json",
        proactive_runner=lambda now=None: calls.append(now) or {"triggered": 0},
    )
    ran = sched.run_due(now=1700000000.0)
    assert ran.get("proactive") is True
    assert len(calls) == 1

    # 未注入 proactive_runner 时不改变既有返回键
    sched_plain = MemoryMaintenanceScheduler(_DummyStore(), tmp_path / "m2.json")
    ran_plain = sched_plain.run_due(now=1700000000.0)
    assert "proactive" not in ran_plain


# ---- P0-4：历史 COMPLETED 任务时效过滤、已汇报销账、条数上限与 PendingQuestions 适配 ----


def _seed_tasks_json(path, tasks):
    """直接落盘 tasks.json（保留历史 updated_at，不被 TaskStore.save 改写为当前墙钟）。"""
    path.write_text(
        json.dumps({t["task_id"]: t for t in tasks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def test_old_completed_tasks_do_not_bypass_non_preferred_window(tmp_path, proactive_dir, ledger_path):
    """P0-4：TaskStore 里塞入 100 条超过 24h 的历史 COMPLETED 任务，不得打穿免打扰延后窗口。"""
    from proactive.context_builder import make_pending_matters_reader
    from tasks.task_store import TaskStore, make_task

    now = datetime(2026, 12, 9, 14, 0, tzinfo=SHANGHAI_TZ)  # 非偏好时段、非傍晚窗口
    clock = FakeClock(now)
    tasks_file = tmp_path / "tasks_old.json"
    old_ts = (now - timedelta(hours=30)).isoformat(timespec="seconds")
    tasks = []
    for i in range(100):
        t = make_task(f"历史旧任务-{i}", "deepseek-flash", task_id=f"task_old_{i}")
        t["status"] = "COMPLETED"
        t["updated_at"] = old_ts
        tasks.append(t)
    _seed_tasks_json(tasks_file, tasks)
    task_store = TaskStore(str(tasks_file))

    reader = make_pending_matters_reader(task_store=task_store, clock=clock.now)
    assert reader() == []

    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        pending_matters=reader,
        responses=[{"text": json.dumps({"action": "send", "topic": "t", "reason": "r", "content": "不应触发"})}],
    )
    wake = WakeRequest.create("schedule:midday_check", clock.now())
    outcome = stack["pipeline"].handle_wake(wake)
    assert outcome.decision.action == "defer"
    assert outcome.decision.reason == "outside_preferred_window"
    assert outcome.decision.model_called is False


def test_recent_completed_task_penetrates_once_then_marked_reported(tmp_path, proactive_dir, ledger_path):
    """P0-4：1 小时内完成的 COMPLETED 任务首次可穿透非偏好时段；真发后销账，二次唤醒不再穿透。"""
    from proactive.context_builder import make_pending_matters_reader
    from tasks.task_store import TaskStore, make_task

    now = datetime(2026, 12, 9, 14, 0, tzinfo=SHANGHAI_TZ)  # 非偏好时段
    clock = FakeClock(now)
    tasks_file = tmp_path / "tasks_recent.json"
    recent_ts = (now - timedelta(hours=1)).isoformat(timespec="seconds")
    t = make_task("帮我查完报告", "deepseek-flash", task_id="task_recent_1")
    t["status"] = "COMPLETED"
    t["result"] = "报告已整理好"
    t["updated_at"] = recent_ts
    _seed_tasks_json(tasks_file, [t])
    task_store = TaskStore(str(tasks_file))

    store_cfg_ref = {}
    reader = make_pending_matters_reader(
        task_store=task_store,
        clock=clock.now,
        reported_ids_getter=lambda: store_cfg_ref["store"].load_state().get("reported_completed_task_ids", []),
    )
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        daily_send_limit=3,
        pending_matters=reader,
        responses=[
            {"text": json.dumps({"action": "send", "topic": "report_done", "reason": "任务完成", "content": "报告整理好了，方便时可以看。"}, ensure_ascii=False)},
            {"text": json.dumps({"action": "send", "topic": "other", "reason": "不应再触发", "content": "不应该再发。"}, ensure_ascii=False)},
        ],
    )
    store_cfg_ref["store"] = stack["store"]

    # 首次唤醒：允许穿透并送达
    out1 = stack["pipeline"].handle_wake(WakeRequest.create("schedule:midday_1", clock.now()))
    assert out1.decision.action == "send"
    assert out1.send_receipt is not None and out1.send_receipt.delivered is True
    assert "task_recent_1" in out1.decision.completed_task_ids
    state_after = stack["store"].load_state()
    assert "task_recent_1" in state_after["reported_completed_task_ids"]

    # 第二次唤醒（仍在非偏好时段）：已销账不再穿透，直接 defer 且零模型调用
    clock.advance(minutes=10)
    out2 = stack["pipeline"].handle_wake(WakeRequest.create("schedule:midday_2", clock.now()))
    assert out2.decision.action == "defer"
    assert out2.decision.reason == "outside_preferred_window"
    assert out2.decision.model_called is False


def test_shadow_mode_does_not_mark_completed_task_reported(tmp_path, proactive_dir, ledger_path):
    """P0-4：shadow_mode=True 影子演练只读安全，不把真实未汇报任务标成已汇报。"""
    from proactive.context_builder import make_pending_matters_reader
    from tasks.task_store import TaskStore, make_task

    now = datetime(2026, 12, 9, 14, 0, tzinfo=SHANGHAI_TZ)
    clock = FakeClock(now)
    tasks_file = tmp_path / "tasks_shadow.json"
    t = make_task("影子模式任务", "deepseek-flash", task_id="task_shadow_1")
    t["status"] = "COMPLETED"
    t["updated_at"] = (now - timedelta(minutes=30)).isoformat(timespec="seconds")
    _seed_tasks_json(tasks_file, [t])
    task_store = TaskStore(str(tasks_file))

    reader = make_pending_matters_reader(task_store=task_store, clock=clock.now)
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        shadow_mode=True,
        pending_matters=reader,
        responses=[
            {"text": json.dumps({"action": "send", "topic": "shadow_t", "reason": "r", "content": "影子演练消息。"}, ensure_ascii=False)},
        ],
    )
    out = stack["pipeline"].handle_wake(WakeRequest.create("schedule:shadow_1", clock.now()))
    assert out.decision.action == "send"
    assert out.decision.shadow_mode is True
    assert out.send_receipt is None
    assert stack["store"].load_state()["reported_completed_task_ids"] == []


