# tests/proactive/test_shadow_rehearsal_and_edges.py
# 测试：
#   1. 5 个影子模式脚本化演练场景全过（0 真发、日志与记账完整）；
#   2. 后置安全校验边界（绝不提话题、密钥防泄密、重复消息、模型返回 defer）；
#   3. 全 proactive/ 包静态防绕过检查（无直接 requests / urllib / http.client 调用）；
#   4. 真实 ConversationStore / TaskStore / PendingQuestions 只读适配器验证。

import ast
from datetime import datetime, timedelta
import json
from pathlib import Path
import pytest

from memory.conversation_store import ConversationStore
from memory.pending_questions import PendingQuestions
from proactive.context_builder import (
    make_conversation_reader,
    make_pending_matters_reader,
)
from proactive.models import WakeRequest
from proactive.shadow_rehearsal import run_shadow_rehearsal
from tasks.task_store import TaskStore, make_task
from tests.proactive.helpers import (
    FakeClock,
    SHANGHAI_TZ,
    _block_real_network_and_qq,
    ledger_path,
    proactive_dir,
)
from tests.proactive.test_decision_and_pipeline import _build_stack


def test_five_scripted_shadow_scenarios(tmp_path):
    results = run_shadow_rehearsal(tmp_path / "rehearsal")
    assert len(results) == 5

    by_id = {r["id"]: r for r in results}
    # 全部处于影子模式且 QQ 发送次数恒为 0
    assert all(r["shadow_mode"] is True and r["qq_sent_count"] == 0 for r in results)
    assert all(r["decision_log_entry"] for r in results)

    # 场景 1：傍晚无事由 → silent
    assert by_id[1]["action"] == "silent"
    assert by_id[1]["model_called"] is True
    assert by_id[1]["ledger_rows_count"] == 1

    # 场景 2：有已授权事项完成 → send（影子拟发全文落判断日志）
    assert by_id[2]["action"] == "send"
    assert by_id[2]["content"]
    assert by_id[2]["decision_log_entry"]["content"] == by_id[2]["content"]
    assert len(by_id[2]["content"]) <= 80

    # 场景 3：刚聊完 → Stage 1a 短路 silent，0 模型调用
    assert by_id[3]["action"] == "silent"
    assert by_id[3]["reason"] == "recent_chat_quiet_window"
    assert by_id[3]["model_calls_count"] == 0
    assert by_id[3]["ledger_rows_count"] == 0

    # 场景 4：深夜自检异常 → Stage 1a 硬线 defer，0 模型调用
    assert by_id[4]["action"] == "defer"
    assert by_id[4]["reason"] == "outside_preferred_window_hard_guard"
    assert by_id[4]["model_calls_count"] == 0
    assert by_id[4]["defer_until"] is not None

    # 场景 5：BOOS 刚说完「今天累了」（超过 45 分钟静默窗、在偏好时段）→ 温和陪伴不假设已醒
    assert by_id[5]["action"] == "send"
    assert "睡醒" not in by_id[5]["content"]
    assert "起床" not in by_id[5]["content"]
    assert by_id[5]["decision_log_entry"]["content"] == by_id[5]["content"]


def test_post_checks_forbidden_topic_secret_and_duplicate(proactive_dir, ledger_path):
    clock = FakeClock(datetime(2026, 12, 9, 19, 30, tzinfo=SHANGHAI_TZ))
    stack = _build_stack(
        proactive_dir,
        ledger_path,
        clock,
        responses=[
            # 1) 命中 forbidden_topics（催作息）
            {"text": json.dumps({"action": "send", "topic": "催作息", "reason": "r", "content": "你该按时睡觉了"}, ensure_ascii=False)},
            # 2) 含疑似密钥
            {"text": json.dumps({"action": "send", "topic": "care", "reason": "r", "content": "你的 api_key=sk-1234567890abcdef 过期了"}, ensure_ascii=False)},
            # 3) 正常发一条
            {"text": json.dumps({"action": "send", "topic": "t_ok", "reason": "r", "content": "今晚风有点大，出门注意保暖。"}, ensure_ascii=False)},
            # 4) 换话题但复制完全相同句子
            {"text": json.dumps({"action": "send", "topic": "t_other", "reason": "r", "content": "今晚风有点大，出门注意保暖。"}, ensure_ascii=False)},
            # 5) 模型输出 defer
            {"text": json.dumps({"action": "defer", "topic": "later", "reason": "等晚点再看"}, ensure_ascii=False)},
        ],
        daily_send_limit=5,
    )
    wake = lambda: WakeRequest.create("schedule:preferred_slot_1", clock.now())

    r1 = stack["pipeline"].handle_wake(wake())
    assert r1.decision.action == "silent" and r1.decision.reason == "forbidden_topic_blocked"

    r2 = stack["pipeline"].handle_wake(wake())
    assert r2.decision.action == "silent" and r2.decision.reason == "sensitive_content_blocked"

    r3 = stack["pipeline"].handle_wake(wake())
    assert r3.decision.action == "send" and len(stack["channel"].sent) == 1

    r4 = stack["pipeline"].handle_wake(wake())
    assert r4.decision.action == "silent" and r4.decision.reason == "duplicate_message_blocked"

    r5 = stack["pipeline"].handle_wake(wake())
    assert r5.decision.action == "defer"
    state = stack["store"].load_state()
    assert state["last_defer"] is not None
    assert state["last_defer"]["reason"] == "等晚点再看"


def test_proactive_package_has_no_direct_http_or_llm_sdk_imports():
    """静态检查：proactive/ 下绝不允许直接导入 requests / urllib / httpx / openai，防止绕过记账网关。"""
    repo_root = Path(__file__).resolve().parents[2]
    proactive_root = repo_root / "proactive"
    forbidden = {"requests", "urllib", "httpx", "http", "openai", "aiohttp"}
    for py_file in proactive_root.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file.name} 禁止直接导入网络库 {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file.name} 禁止直接导入网络库 {node.module}"


def test_readonly_adapters_with_real_stores(tmp_path):
    conv_store = ConversationStore(db_path=tmp_path / "conversations.sqlite3")
    key = "qq:dm:BOOS_TEST"
    conv_store.append_messages(
        key,
        [
            {"role": "user", "content": "刚醒，看看今天天气"},
            {"role": "assistant", "content": "今天晴，晚上有点凉。"},
        ],
        meta={"channel": "qq", "chat_type": "c2c", "sender_id": "BOOS_TEST"},
    )
    conv_store.update_summary(key, "BOOS 询问今天天气", 2)

    chat_reader = make_conversation_reader(conv_store, key)
    chat_data = chat_reader()
    assert chat_data["summary"] == "BOOS 询问今天天气"
    assert chat_data["user_explicitly_said_awake"] is True
    assert chat_data["last_user_message_at"] is not None

    task_store = TaskStore(str(tmp_path / "tasks.json"))
    t = make_task("核对日志清理", "deepseek-flash")
    t["status"] = "COMPLETED"
    t["result"] = "已释放 1.2GB"
    task_store.save(t)

    pq = PendingQuestions(path=tmp_path / "pending_questions.json")
    matters_reader = make_pending_matters_reader(task_store=task_store, pending_questions=pq)
    matters = matters_reader()
    assert any(m["title"] == "核对日志清理" and m["status"] == "COMPLETED" for m in matters)


def test_pending_matters_reader_caps_recent_completed_and_reads_pending_questions(tmp_path):
    """P0-4：20 条近期完成任务截断为 max_completed，且真实 PendingQuestions.list_unanswered() 正确读出并截断。"""
    now = datetime(2026, 12, 9, 18, 0, tzinfo=SHANGHAI_TZ)
    tasks_file = tmp_path / "tasks_cap.json"
    tasks_map = {}
    for i in range(20):
        t = make_task(f"近期完成-{i}", "deepseek-flash", task_id=f"task_cap_{i:02d}")
        t["status"] = "COMPLETED"
        t["updated_at"] = (now - timedelta(minutes=20 - i)).isoformat(timespec="seconds")
        tasks_map[t["task_id"]] = t
    tasks_file.write_text(
        json.dumps(tasks_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    task_store = TaskStore(str(tasks_file))

    pq = PendingQuestions(path=tmp_path / "pq_real.json")
    for i in range(8):
        pq.add(
            kind="importance",
            text=f"要不要记住这件事-{i}？",
            options=["进核心", "当一次性经历", "不存"],
            reason="测试待问读取",
            memory_id=f"mem-{i}",
            turn_id=f"turn-{i}",
        )
    assert not hasattr(pq, "list_pending")
    assert hasattr(pq, "list_unanswered")

    reader = make_pending_matters_reader(
        task_store=task_store,
        pending_questions=pq,
        clock=lambda: now,
        max_completed=5,
        max_questions=5,
    )
    matters = reader()
    completed = [m for m in matters if m["source"] == "task_store" and m["status"] == "COMPLETED"]
    questions = [m for m in matters if m["source"] == "pending_questions"]

    assert len(completed) == 5
    # 按完成时间倒序取最新的 5 条（19, 18, 17, 16, 15）
    assert [m["task_id"] for m in completed] == [
        "task_cap_19",
        "task_cap_18",
        "task_cap_17",
        "task_cap_16",
        "task_cap_15",
    ]
    assert len(questions) == 5
    assert all("要不要记住这件事-" in q["title"] for q in questions)

