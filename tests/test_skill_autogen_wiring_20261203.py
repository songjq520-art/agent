# tests/test_skill_autogen_wiring_20261203.py（技能生成器接线）
# 钉住 2026-12-03 接线口径：
#   1. 信号来源＝现行任务记录（TaskStore）：终态＋真动过工具的
#      任务才转经历记录；只转元数据（工具名序列/成败/任务号/
#      时间），任务目标原文与工具参数绝不进记录。
#   2. 触发＝维护调度每日一批（autogen_runner 注入套路同影子
#      任务）：没注入时 run_due 不多出 autogen 键；到期才跑、
#      失败只记 error 不拖垮调度。
#   3. 批跑：同签名成功 ≥3 成信号→生成；信号内容没变（指纹
#      相同）跳过不重跑；经验涨了才再生成。注入考题执行器时
#      草稿能进待转正队列；生产默认没执行器，草稿只落区待考。
#   4. 红线：批跑只调 generate，永不调用 approve/reject（队列
#      里 pending 的只能等人工点头，批跑前后状态不变）。

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skills import autogen_wiring as wiring  # noqa: E402
from skills.autogen import SkillAutogen  # noqa: E402
from tasks.task_store import TaskStore, make_task  # noqa: E402
from web.server import MemoryMaintenanceScheduler  # noqa: E402


def _task(status="COMPLETED", tools=("search", "read_file"), goal="秘密目标原文"):
    task = make_task(goal, "test-model")
    task["status"] = status
    task["tool_calls"] = [
        {"tool": name, "args": {"query": "秘密参数"}, "tool_call_id": f"c{i}",
         "status": "ok"}
        for i, name in enumerate(tools)
    ]
    return task


# ---------- 1. 任务 → 经历记录 ----------

def test_completed_task_with_tools_becomes_success_record():
    record = wiring.task_to_experience_record(_task())
    assert record is not None
    assert record["outcome"] == "success"
    assert record["signature"] == "search>read_file"
    assert record["steps"] == ["调用工具 search", "调用工具 read_file"]
    assert record["id"].startswith("task_")


def test_record_carries_metadata_only_no_goal_no_args():
    record = wiring.task_to_experience_record(_task())
    blob = json.dumps(record, ensure_ascii=False)
    assert "秘密目标原文" not in blob
    assert "秘密参数" not in blob
    assert "args" not in record


def test_failed_task_becomes_failure_record():
    record = wiring.task_to_experience_record(_task(status="FAILED"))
    assert record["outcome"] == "failure"


def test_non_terminal_and_tool_free_tasks_are_not_experience():
    assert wiring.task_to_experience_record(_task(status="RUNNING")) is None
    assert wiring.task_to_experience_record(_task(tools=())) is None
    chat_only = make_task("闲聊", "m")
    chat_only["status"] = "COMPLETED"
    assert wiring.task_to_experience_record(chat_only) is None


def test_records_from_task_store_reads_terminal_only(tmp_path):
    store = TaskStore(tmp_path / "tasks.json")
    for _ in range(3):
        store.save(_task())
    store.save(_task(status="FAILED"))
    running = _task(status="RUNNING")
    store.save(running)
    records = wiring.records_from_task_store(store)
    assert len(records) == 4
    assert sum(r["outcome"] == "success" for r in records) == 3


# ---------- 2. 批跑：聚簇 → 生成 → 指纹去重 ----------

def _passing_executor(_case_input):
    return "核对完成，一切正常。"


def _record(rid, signature="restart-service-check", outcome="success"):
    return {
        "id": rid,
        "signature": signature,
        "outcome": outcome,
        "title": "服务重启后按清单核对状态",
        "steps": ["停旧进程", "拉起新进程", "按清单核对状态"],
        "summary": "服务重启后按清单核对状态：已成功做成多次的成套做法。",
        "suggested_name": "restart-service-check",
        "example_cases": [
            {"input": "服务刚重启", "expect_contains": "核对完成"}
        ],
    }


def test_batch_generates_and_queues_when_threshold_met(tmp_path):
    records = [_record(f"r{i}") for i in range(3)]
    runner = wiring.AutogenBatchRunner(
        tmp_path / "drafts",
        records_provider=lambda: records,
        exam_executor=_passing_executor,
    )
    summary = runner.run_batch()
    assert summary["signals"] == 1
    assert summary["pending_approval"] == 1
    pending = SkillAutogen(tmp_path / "drafts").pending_approvals()
    assert [p["name"] for p in pending] == ["restart-service-check"]


def test_batch_below_threshold_generates_nothing(tmp_path):
    records = [_record(f"r{i}") for i in range(2)]
    runner = wiring.AutogenBatchRunner(
        tmp_path / "drafts", records_provider=lambda: records,
        exam_executor=_passing_executor,
    )
    summary = runner.run_batch()
    assert summary["signals"] == 0
    assert summary["generated"] == 0


def test_batch_skips_unchanged_signal_and_regenerates_on_growth(tmp_path):
    records = [_record(f"r{i}") for i in range(3)]
    runner = wiring.AutogenBatchRunner(
        tmp_path / "drafts",
        records_provider=lambda: list(records),
        exam_executor=_passing_executor,
    )
    first = runner.run_batch()
    assert first["generated"] == 1 and first["skipped_unchanged"] == 0
    second = runner.run_batch()
    assert second["generated"] == 0 and second["skipped_unchanged"] == 1
    records.append(_record("r3"))
    third = runner.run_batch()
    assert third["generated"] == 1 and third["skipped_unchanged"] == 0


def test_batch_from_task_store_lands_draft_without_executor(tmp_path):
    store = TaskStore(tmp_path / "tasks.json")
    for _ in range(3):
        store.save(_task())
    runner = wiring.AutogenBatchRunner(
        tmp_path / "drafts",
        records_provider=lambda: wiring.records_from_task_store(store),
    )
    summary = runner.run_batch()
    assert summary["records"] == 3
    assert summary["signals"] == 1
    # 生产默认口径：没考题执行器、任务记录也提炼不出考题，
    # 草稿只落区待考，绝不假考入队。
    assert summary["draft"] == 1
    assert summary["pending_approval"] == 0
    status = SkillAutogen(tmp_path / "drafts").status()
    assert status["total"] == 1


def test_batch_never_promotes_anything(tmp_path):
    records = [_record(f"r{i}") for i in range(3)]
    runner = wiring.AutogenBatchRunner(
        tmp_path / "drafts",
        records_provider=lambda: records,
        exam_executor=_passing_executor,
    )
    runner.run_batch()
    runner.run_batch()
    autogen = SkillAutogen(tmp_path / "drafts")
    assert autogen.status()["by_status"] == {"pending_approval": ["restart-service-check"]}


# ---------- 3. 维护调度挂载 ----------

class _BareStore:
    """没有 sweep_decay / run_self_check 的空 store。"""


def _sched(tmp_path, runner, interval=100):
    return MemoryMaintenanceScheduler(
        _BareStore(), tmp_path / "maintenance_state.json",
        decay_interval_seconds=100, self_check_interval_seconds=100,
        tick_seconds=60, autogen_runner=runner,
        autogen_interval_seconds=interval,
    )


def test_scheduler_without_autogen_runner_shape_unchanged(tmp_path):
    sched = MemoryMaintenanceScheduler(
        _BareStore(), tmp_path / "maintenance_state.json",
        decay_interval_seconds=100, self_check_interval_seconds=100,
        tick_seconds=60,
    )
    ran = sched.run_due(now=1_000)
    assert "autogen" not in ran


def test_scheduler_autogen_due_then_interval(tmp_path):
    calls = []

    def runner():
        calls.append(1)
        return {"status": "ok", "records": 4, "signals": 1,
                "generated": 1, "pending_approval": 0, "draft": 1,
                "exam_failed": 0, "rejected": 0, "skipped_unchanged": 0}

    sched = _sched(tmp_path, runner)
    ran = sched.run_due(now=10_000)
    assert ran["autogen"] is True
    assert calls == [1]
    state = json.loads(
        (tmp_path / "maintenance_state.json").read_text(encoding="utf-8"))
    assert state["autogen_last_run"] == 10_000
    assert state["autogen_last_status"] == "ok"
    assert state["autogen_last_summary"]["generated"] == 1
    ran = sched.run_due(now=10_050)
    assert ran["autogen"] is False
    assert calls == [1]
    ran = sched.run_due(now=10_100)
    assert ran["autogen"] is True
    assert calls == [1, 1]


def test_scheduler_autogen_failure_logged_not_fatal(tmp_path):
    def runner():
        raise RuntimeError("simulated autogen failure")

    sched = _sched(tmp_path, runner)
    ran = sched.run_due(now=10_000)  # 不许抛
    assert ran["autogen"] is True
    state = json.loads(
        (tmp_path / "maintenance_state.json").read_text(encoding="utf-8"))
    assert state["autogen_last_status"] == "error"
    ran = sched.run_due(now=10_050)
    assert ran["autogen"] is False


def test_start_memory_maintenance_wires_autogen_runner(tmp_path, monkeypatch):
    import web.server as server

    sentinel_calls = []

    def fake_make_runner(**kwargs):
        def _run():
            sentinel_calls.append(1)
            return {"status": "ok", "records": 0, "signals": 0,
                    "generated": 0, "pending_approval": 0, "draft": 0,
                    "exam_failed": 0, "rejected": 0, "skipped_unchanged": 0}
        return _run

    monkeypatch.delenv("SHIER_HEALTHCHECK_CONFIG", raising=False)
    monkeypatch.setattr(
        wiring, "make_maintenance_runner", fake_make_runner)
    monkeypatch.setattr(
        MemoryMaintenanceScheduler, "start", lambda self: None)
    store = TaskStore(tmp_path / "tasks.json")
    store.ledger_path = str(tmp_path / "ledger.jsonl")
    scheduler = server.start_memory_maintenance(store)
    assert scheduler._autogen_runner is not None
    result = scheduler._autogen_runner()
    assert result["status"] == "ok"
    assert sentinel_calls == [1]
