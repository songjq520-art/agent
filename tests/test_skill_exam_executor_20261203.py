# tests/test_skill_exam_executor_20261203.py（技能考题执行器接线）
#
# 覆盖 BOOS 2026-12-03 拍板口径：考官用 DeepSeek 满血版
# （v4-pro）、flash 兜底、本地只做死检查：
# ① 模型考官走整理路由（OrganizingModelRouter）同一条通路：
#    judge 的 purpose=技能考题、记账 caller=skills.exam_executor
#    透传到 provider；不传记账参数时 provider 调用形状一字不变
#    （既有调用方的账面不动）。
# ② 考官不可用（没 Key / 被叫停 / 主备两层都调不通）：不开考
#    或成绩作废，草稿保持待考，绝不降级放行；断线标记可消费，
#    下一批能重试。
# ③ 存量待考草稿补考：工具流程类按 SKILL.md 步骤合成固定
#    考题（tool_called 死检查）、经安全壳落盘；考过进待转正
#    队列（仍须人工点头）；真考过没过的不重复考；步骤里解析
#    不出工具调用的不许假考、保持待考。
#
# 全部离线：路由器与执行器一律打桩，不调真 API、不花钱；
# 草稿区都在 tmp_path 里现造。

import json

import pytest

import config
from memory.model_router import OrganizingModelRouter
from skills import autogen_wiring as wiring
from skills.autogen import (
    STATUS_DRAFT,
    STATUS_EXAM_FAILED,
    STATUS_PENDING,
    SkillAutogen,
    collect_signals,
)
from skills.exam_executor import (
    ACCOUNTING_CALLER,
    ModelExamExecutor,
    synthesize_tool_exam,
)


@pytest.fixture(autouse=True)
def _fake_api_key(monkeypatch):
    """考官可用性检查要看 Key：测试环境一律打桩成「有 Key」，
    没 Key 的用例自己再改。"""
    monkeypatch.setattr(config, "get_api_key", lambda name: "test-key")


# ---------- 假路由器（OrganizingModelRouter 同形状） ----------

class FakeRouter:
    def __init__(self, script=(), paused=False):
        self.script = list(script)
        self.paused = paused
        self.calls = []

    def judge(self, system_prompt, user_prompt, max_tokens=500,
              purpose="organize", probe_primary=False,
              accounting_purpose=None, accounting_caller=None):
        self.calls.append({
            "system": system_prompt, "user": user_prompt,
            "max_tokens": max_tokens, "purpose": purpose,
            "probe_primary": probe_primary,
            "accounting_purpose": accounting_purpose,
            "accounting_caller": accounting_caller,
        })
        if self.script:
            return self.script.pop(0)
        return {"text": "{}", "model": "deepseek-v4-pro",
                "cost_usd": 0.001, "tier": "primary"}

    def status(self):
        return {"paused_by_user": self.paused}


def _judge_result(text):
    return {"text": text, "model": "deepseek-v4-pro",
            "cost_usd": 0.001, "tier": "primary"}


# ---------- ① 模型考官：解析与记账透传 ----------

def test_executor_parses_json_and_marks_accounting():
    router = FakeRouter(script=[_judge_result(
        '{"text": "先查后写", "tool_calls": ["search", "add_memory"]}'
    )])
    executor = ModelExamExecutor(router)
    result = executor("技能步骤……场景……")
    assert result == {"text": "先查后写",
                      "tool_calls": ["search", "add_memory"]}
    call = router.calls[0]
    assert call["purpose"] == "技能考题"
    assert call["accounting_caller"] == ACCOUNTING_CALLER
    assert call["accounting_purpose"] == "日常"
    assert executor.outage_reason() == ""
    assert executor.consume_outage() == ""


def test_executor_strips_code_fence():
    router = FakeRouter(script=[_judge_result(
        '```json\n{"text": "做完了", "tool_calls": ["search"]}\n```'
    )])
    executor = ModelExamExecutor(router)
    assert executor("题面") == {"text": "做完了", "tool_calls": ["search"]}


def test_executor_unparseable_output_falls_back_to_raw_text():
    router = FakeRouter(script=[_judge_result("我把事办了。")])
    executor = ModelExamExecutor(router)
    assert executor("题面") == {"text": "我把事办了。", "tool_calls": []}


def test_executor_sandbox_accounting_purpose():
    router = FakeRouter()
    executor = ModelExamExecutor(router, accounting_purpose="测试")
    executor("题面")
    assert router.calls[0]["accounting_purpose"] == "测试"


# ---------- ② 考官不可用：保持待考、不降级放行 ----------

def test_executor_outage_trips_and_consumes():
    router = FakeRouter(script=[None])
    executor = ModelExamExecutor(router)
    assert executor("题面") == {"text": "", "tool_calls": []}
    reason = executor.consume_outage()
    assert "主备两层都调不通" in reason
    # 标记取走即清零：下一轮能重试，不永久堵死。
    assert executor.consume_outage() == ""


def test_outage_reason_no_key(monkeypatch):
    monkeypatch.setattr(config, "get_api_key", lambda name: "")
    executor = ModelExamExecutor(FakeRouter())
    assert "DEEPSEEK_API_KEY" in executor.outage_reason()


def test_outage_reason_paused_by_user():
    executor = ModelExamExecutor(FakeRouter(paused=True))
    assert "叫停" in executor.outage_reason()


class _OutageExecutor:
    """带可用性口径的打桩执行器：开考前就不可用。"""

    def __init__(self):
        self.called = 0

    def __call__(self, _case_input):
        self.called += 1
        return {"text": "打包完成", "tool_calls": []}

    def outage_reason(self):
        return "没找到 DEEPSEEK_API_KEY，考官没接好"

    def consume_outage(self):
        return ""


class _MidOutageExecutor:
    """答题看似正常、但本轮中途断过线的打桩执行器。"""

    def __call__(self, _case_input):
        return {"text": "打包完成，文件已生成。", "tool_calls": []}

    def outage_reason(self):
        return ""

    def consume_outage(self):
        return "考官模型主备两层都调不通"


def _signal_with_cases():
    records = [
        {
            "id": f"log-{i}", "signature": "pack-logs",
            "title": "把服务日志打包成 zip", "outcome": "success",
            "steps": ["定位日志目录", "打包成 zip"],
            "suggested_name": "pack-logs",
            "example_cases": [
                {"input": "把昨天的日志打包", "expect_contains": "打包完成"}
            ],
        }
        for i in range(3)
    ]
    return collect_signals(records)[0]


def test_generate_unavailable_examiner_keeps_draft(tmp_path):
    executor = _OutageExecutor()
    autogen = SkillAutogen(tmp_path / "drafts", exam_executor=executor)
    result = autogen.generate(_signal_with_cases())
    assert result.status == STATUS_DRAFT
    assert "考官不可用" in result.reason
    assert executor.called == 0  # 没开考，一道题都没跑
    record = autogen.list_drafts()[0]
    assert record["status"] == STATUS_DRAFT
    assert record["exam"] is None


def test_generate_mid_outage_voids_result(tmp_path):
    autogen = SkillAutogen(
        tmp_path / "drafts", exam_executor=_MidOutageExecutor())
    result = autogen.generate(_signal_with_cases())
    assert result.status == STATUS_DRAFT
    assert "成绩作废" in result.reason
    record = autogen.list_drafts()[0]
    assert record["status"] == STATUS_DRAFT
    assert record["exam"] is None  # 作废的成绩不进队列记录


# ---------- ③ 考题合成（工具流程类） ----------

def test_synthesize_tool_exam_from_steps():
    skill_md = (
        "# 工具流程：search → search\n\n## 步骤\n\n"
        "1. 调用工具 search\n2. 调用工具 search\n"
    )
    exam = synthesize_tool_exam(skill_md, "search-search")
    assert exam["skill"] == "search-search"
    checks = exam["cases"][0]["checks"]
    assert checks == [{"type": "tool_called", "tool": "search"}]
    assert "调用工具 search" in exam["cases"][0]["input"]


def test_synthesize_tool_exam_multi_tool_order():
    skill_md = "1. 调用工具 search\n2. 调用工具 add_memory\n"
    exam = synthesize_tool_exam(skill_md, "search-then-add")
    tools = [c["tool"] for c in exam["cases"][0]["checks"]]
    assert tools == ["search", "add_memory"]


def test_synthesize_tool_exam_no_tools_returns_none():
    assert synthesize_tool_exam("# 纯文字做法\n\n## 步骤\n\n1. 想一想\n", "x") is None


# ---------- ③ 存量草稿补考 ----------

def _tool_signal_records():
    """任务记录形状的一簇信号：步骤是工具调用、没有预设题。"""
    return [
        {
            "id": f"t-{i}", "signature": "search",
            "title": "工具流程：search", "outcome": "success",
            "steps": ["调用工具 search"],
            "suggested_name": "search",
            "example_cases": [],
        }
        for i in range(3)
    ]


def _make_pending_draft(tmp_path):
    """先用没配执行器的生成器落一份待考草稿（生产首批同形状）。"""
    drafts = tmp_path / "drafts"
    autogen = SkillAutogen(drafts)
    signal = collect_signals(_tool_signal_records())[0]
    result = autogen.generate(signal)
    assert result.status == STATUS_DRAFT
    assert not (drafts / "search" / "evals.json").exists()
    return drafts


def test_examine_draft_synthesizes_exam_and_queues(tmp_path):
    drafts = _make_pending_draft(tmp_path)

    def executor(_case_input):
        return {"text": "已按步骤调用 search 完成检索。",
                "tool_calls": ["search"]}

    autogen = SkillAutogen(drafts, exam_executor=executor)
    result = autogen.examine_draft("search")
    assert result.status == STATUS_PENDING
    assert (drafts / "search" / "evals.json").is_file()
    assert [p["name"] for p in autogen.pending_approvals()] == ["search"]
    # 成绩单已存档（补考走的也是 evals 同一条存档路）。
    archived = list((drafts / "eval_archive").glob("search-*.json"))
    assert len(archived) == 1


def test_examine_draft_wrong_tools_fails_exam(tmp_path):
    drafts = _make_pending_draft(tmp_path)

    def executor(_case_input):
        return {"text": "我用了别的工具。", "tool_calls": ["add_memory"]}

    autogen = SkillAutogen(drafts, exam_executor=executor)
    result = autogen.examine_draft("search")
    assert result.status == STATUS_EXAM_FAILED
    assert autogen.pending_approvals() == []
    # 真考过没过的：不再重复考（不许天天烧钱重考同一份）。
    calls = {"n": 0}

    def counting_executor(case_input):
        calls["n"] += 1
        return executor(case_input)

    autogen2 = SkillAutogen(drafts, exam_executor=counting_executor)
    assert autogen2.examine_pending_drafts() == []
    assert calls["n"] == 0


def test_examine_draft_no_tools_stays_draft(tmp_path):
    drafts = tmp_path / "drafts"
    autogen = SkillAutogen(drafts)
    records = [
        {
            "id": f"r-{i}", "signature": "think-hard",
            "title": "想一想再回答", "outcome": "success",
            "steps": ["先想一想", "再回答"],
            "suggested_name": "think-hard",
            "example_cases": [],
        }
        for i in range(3)
    ]
    autogen.generate(collect_signals(records)[0])
    autogen2 = SkillAutogen(
        drafts, exam_executor=lambda _i: {"text": "x", "tool_calls": []})
    result = autogen2.examine_draft("think-hard")
    assert result.status == STATUS_DRAFT
    assert "解析不出工具调用" in result.reason
    assert not (drafts / "think-hard" / "evals.json").exists()


def test_examine_draft_without_executor_stays_draft(tmp_path):
    drafts = _make_pending_draft(tmp_path)
    autogen = SkillAutogen(drafts)
    result = autogen.examine_draft("search")
    assert result.status == STATUS_DRAFT
    assert "未配置考题执行器" in result.reason


def test_examine_draft_outage_keeps_draft_and_retries(tmp_path):
    drafts = _make_pending_draft(tmp_path)
    autogen = SkillAutogen(drafts, exam_executor=_OutageExecutor())
    result = autogen.examine_draft("search")
    assert result.status == STATUS_DRAFT
    assert "考官不可用" in result.reason
    # 考官恢复后能补考成功（待考不是死局）。
    autogen2 = SkillAutogen(
        drafts,
        exam_executor=lambda _i: {"text": "好", "tool_calls": ["search"]},
    )
    assert autogen2.examine_draft("search").status == STATUS_PENDING


def test_batch_runner_examines_existing_drafts(tmp_path):
    drafts = tmp_path / "drafts"
    # 第一批：没配执行器，任务记录信号落成待考草稿（与 wiring
    # 既有测试同款造数：make_task + save）。
    from tasks.task_store import TaskStore, make_task

    store = TaskStore(tmp_path / "tasks.json")
    for _ in range(3):
        task = make_task("查点资料", "test-model")
        task["status"] = "COMPLETED"
        task["tool_calls"] = [
            {"tool": "search", "args": {}, "tool_call_id": "c0",
             "status": "ok"}
        ]
        store.save(task)
    runner1 = wiring.AutogenBatchRunner(
        drafts, records_provider=lambda: wiring.records_from_task_store(store))
    summary1 = runner1.run_batch()
    assert summary1["draft"] == 1

    # 第二批：配上执行器，没有新信号也要把存量待考草稿补考掉。
    def executor(_case_input):
        return {"text": "已按步骤执行。", "tool_calls": ["search"]}

    runner2 = wiring.AutogenBatchRunner(
        drafts, records_provider=lambda: [], exam_executor=executor)
    summary2 = runner2.run_batch()
    assert summary2["examined"] == 1
    assert summary2["pending_approval"] == 1
    assert (drafts / "search" / "evals.json").is_file()


# ---------- ① 路由器记账透传：不传时旧形状不变 ----------

class _KwargProvider:
    def __init__(self, test_case):
        self.test_case = test_case

    def chat_messages(self, messages, **kwargs):
        self.test_case.append(kwargs)
        return {"text": "好", "cost_usd": 0.001,
                "model": "deepseek-v4-pro", "usage": None}


def test_router_judge_accounting_kwargs_passthrough(tmp_path):
    seen = []
    factory_calls = []

    def factory(model_name, budget_tracker=None):
        factory_calls.append(model_name)
        return _KwargProvider(seen)

    router = OrganizingModelRouter(
        state_path=str(tmp_path / "state.json"), provider_factory=factory)
    router.judge("sys", "usr")
    assert "purpose" not in seen[0] and "caller" not in seen[0]
    router.judge("sys", "usr", purpose="技能考题",
                 accounting_purpose="测试",
                 accounting_caller=ACCOUNTING_CALLER)
    assert seen[1]["purpose"] == "测试"
    assert seen[1]["caller"] == ACCOUNTING_CALLER
