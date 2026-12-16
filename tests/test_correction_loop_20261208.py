# tests/test_correction_loop_20261208.py（人格层第 3 件：纠正闭环机制）
#
# 覆盖口径（方案第三节③五步，机制部分；提炼是维护者的人工步，
# 程序只做捕获/清单/入壳通道，助手不许给自己写规矩）：
#   1. 捕获：用户 在渠道/网页里表达不满（啰嗦、没接住、语气、
#      事实纠正、确认过度、重话）→ 那一轮自动标记、攒进待提炼
#      清单（落盘 JSONL，可查）；正常聊天不误报。
#   2. 清单读取接口：CorrectionInbox.list_pending / list_entries，
#      状态流转 pending → refined / needs_ask（待问）/ dismissed；
#      manage.py corrections 子命令只读列待提炼清单（维护者审阅用）。
#   3. 入壳通道：persona_shell.append_rule_to_shell 只往壳的
#      APPENDED_RULES 段追加（带日期/来源原话/提炼者，编号不复用），
#      revoke_appended_rule 只改状态留痕、不删原文（可回滚可查）。
#   4. 加载：追加后 persona_layer_injection_block 立刻带上新规矩
#      （注入每轮现读壳）；撤销后不再注入。
#
# 全程离线：ChatState 的 run_question 打桩，壳用临时文件。

import json
from pathlib import Path

import pytest

import manage as manage_module
from config import BudgetTracker
from memory import persona_shell as _ps
from memory.correction_inbox import (
    CorrectionInbox,
    default_inbox_path,
    detect_dissatisfaction,
)
from memory.sqlite_store import SQLiteStore
from web.server import ChatState

# 空白通用壳夹具：只有段标记，不含任何人格文本。
BLANK_SHELL_TEXT = (
    "# 示例壳\n"
    + _ps.CLAUSES_BEGIN + "\n" + _ps.CLAUSES_END + "\n"
    + _ps.APPENDED_BEGIN + "\n" + _ps.APPENDED_END + "\n"
)


# ---------- 1. 捕获：不满识别 ----------


@pytest.mark.parametrize(
    "text,category",
    [
        ("你这回答也太啰嗦了", "too_long"),
        ("说重点，别长篇大论", "too_long"),
        ("你又答非所问了", "missed_context"),
        ("没接住，我不是这个意思", "missed_context"),
        ("说话别这么生硬，跟个机器人似的", "tone"),
        ("别老说教", "tone"),
        ("你说错了吧，999001 是 A 类", "fact_correction"),
        ("记错了，应该是每周三", "fact_correction"),
        ("别问了，直接做", "over_confirm"),
        ("不用确认，问这么多干嘛", "over_confirm"),
        ("你怎么又这样，太差了", "dissatisfied"),
    ],
)
def test_detect_dissatisfaction_hits(text, category):
    assert detect_dissatisfaction(text) == category


@pytest.mark.parametrize(
    "text",
    [
        "今天好累",
        "睡醒了",
        "烦。",
        "好的",
        "帮我查一下今天的限购",
        "我示例基金定投是多少来着",
        "把那个关了吧",
        "谢谢",
        "你记得我叫什么吗？",
    ],
)
def test_detect_dissatisfaction_ignores_normal_chat(text):
    assert detect_dissatisfaction(text) is None


# ---------- 2. 清单：落盘 + 状态流转 + 读取接口 ----------


def test_inbox_roundtrip_and_status_flow(tmp_path):
    inbox = CorrectionInbox(tmp_path / "inbox.jsonl")
    entry = inbox.append(
        conversation_key="qq:dm:user-1",
        channel="qq",
        user_text="你又答非所问了",
        prev_assistant_text="（上一条答偏的回复）",
        category="missed_context",
    )
    assert entry["id"] and entry["status"] == "pending"
    assert (tmp_path / "inbox.jsonl").exists()

    pending = inbox.list_pending()
    assert [e["id"] for e in pending] == [entry["id"]]
    assert pending[0]["user_text"] == "你又答非所问了"
    assert pending[0]["prev_assistant_text"] == "（上一条答偏的回复）"

    inbox.set_status(entry["id"], "needs_ask", note="指代不清，等 用户 确认")
    assert inbox.list_pending() == []
    needs = inbox.list_entries(status="needs_ask")
    assert len(needs) == 1 and needs[0]["note"] == "指代不清，等 用户 确认"

    inbox.set_status(entry["id"], "refined", rule_id="R1")
    refined = inbox.list_entries(status="refined")
    assert refined[0]["rule_id"] == "R1"
    # 落盘可查：重开一个实例读得到。
    assert CorrectionInbox(tmp_path / "inbox.jsonl").list_entries()[0]["id"] == entry["id"]


def test_manage_corrections_lists_pending(tmp_path, monkeypatch, capsys):
    path = tmp_path / "inbox.jsonl"
    inbox = CorrectionInbox(path)
    entry = inbox.append(
        conversation_key="web:conv:1", channel="web",
        user_text="太啰嗦了", prev_assistant_text="……", category="too_long",
    )
    monkeypatch.setenv("SHIER_CORRECTION_INBOX", str(path))
    rc = manage_module.main(["corrections"])
    assert rc == 0
    out = capsys.readouterr().out
    assert entry["id"] in out and "太啰嗦了" in out and "too_long" in out


def test_default_inbox_path_under_repo_data():
    p = default_inbox_path()
    assert p.name == "correction_inbox.jsonl"
    assert p.parent.name == "persona"


# ---------- 3+4. 入壳通道：追加 / 撤销 / 注入 ----------


def _tmp_shell(tmp_path):
    shell = tmp_path / "SOUL.md"
    shell.write_text(BLANK_SHELL_TEXT, encoding="utf-8")
    return shell


def test_append_rule_enters_shell_and_injection(tmp_path):
    shell = _tmp_shell(tmp_path)
    rule_id = _ps.append_rule_to_shell(
        "用户 问结果时先报结论，不许先讲过程。",
        source_quote="别啰嗦，先说结果",
        refiner="维护者",
        date="2026-12-08",
        path=shell,
    )
    assert rule_id == "R1"
    segment = _ps.read_shell_appended(shell)
    assert "先报结论" in segment
    assert "2026-12-08" in segment and "维护者" in segment
    assert "别啰嗦，先说结果" in segment  # 来源原话留痕

    block = _ps.build_appended_rules_block(segment)
    assert "先报结论" in block

    rule_id2 = _ps.append_rule_to_shell(
        "报坏消息必须带上自己打算怎么办。",
        source_quote="别光报问题",
        refiner="维护者",
        date="2026-12-08",
        path=shell,
    )
    assert rule_id2 == "R2"


def test_revoke_keeps_text_but_stops_injection(tmp_path):
    shell = _tmp_shell(tmp_path)
    _ps.append_rule_to_shell(
        "规矩甲。", source_quote="原话甲", refiner="维护者",
        date="2026-12-08", path=shell,
    )
    _ps.append_rule_to_shell(
        "规矩乙。", source_quote="原话乙", refiner="维护者",
        date="2026-12-08", path=shell,
    )
    assert _ps.revoke_appended_rule("R1", date="2026-12-09", path=shell) is True
    segment = _ps.read_shell_appended(shell)
    assert "规矩甲" in segment  # 原文留痕不删
    assert "已撤销" in segment
    block = _ps.build_appended_rules_block(segment)
    assert "规矩甲" not in block and "规矩乙" in block
    # 编号不复用：撤销后再追加是 R3。
    assert _ps.append_rule_to_shell(
        "规矩丙。", source_quote="原话丙", refiner="维护者",
        date="2026-12-09", path=shell,
    ) == "R3"
    # 重复撤销如实返回 False，不报错。
    assert _ps.revoke_appended_rule("R1", path=shell) is False


def test_append_requires_segment(tmp_path):
    bare = tmp_path / "SOUL.md"
    bare.write_text("# 没有追加段的壳\n", encoding="utf-8")
    with pytest.raises(ValueError):
        _ps.append_rule_to_shell(
            "规矩。", source_quote="原话", refiner="维护者", path=bare,
        )


def test_appended_rule_reaches_store_injection(tmp_path, monkeypatch):
    monkeypatch.setattr(SQLiteStore, "_embed_text", lambda self, text: None)
    monkeypatch.setattr(
        SQLiteStore, "_ask_semantic_judge",
        lambda self, text, candidates, context=None: None,
    )
    shell = _tmp_shell(tmp_path)
    _ps.append_rule_to_shell(
        "先报结论再报过程。",
        source_quote="别啰嗦", refiner="维护者", date="2026-12-08", path=shell,
    )
    store = SQLiteStore(
        memory_dir=str(tmp_path / "mem"), shell_soul_path=str(shell),
    )
    block = store.persona_layer_injection_block()
    assert _ps.APPENDED_TITLE in block and "先报结论再报过程" in block


# ---------- 1（接线）. ChatState 捕获钩子 ----------


def _fake_success(prompt, budget_tracker=None, messages=None, **kwargs):
    return {
        "mode": "real",
        "route": {"task_type": "question", "provider": "deepseek",
                  "model": "deepseek-flash"},
        "result": {"text": "假回答", "model": "deepseek-flash",
                   "cost_usd": 0.0001, "usage": {"total_tokens": 10}},
        "message": "真实调用完成。",
        "model_status": {},
    }


def test_chatstate_captures_dissatisfaction(tmp_path, monkeypatch):
    monkeypatch.setattr("web.server.run_question", _fake_success)
    inbox = CorrectionInbox(tmp_path / "inbox.jsonl")
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    state = ChatState(
        budget_tracker=tracker,
        correction_inbox=inbox,
        followup_caller=lambda prompt: (_ for _ in ()).throw(RuntimeError("不可用")),
    )
    state.ask("帮我查一下今天的限购")
    assert inbox.list_entries() == []  # 正常交代任务，不捕获

    state.ask("你又答非所问了，太啰嗦")
    entries = inbox.list_entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["user_text"] == "你又答非所问了，太啰嗦"
    assert entry["prev_assistant_text"] == "假回答"  # 上一轮助手的回复
    assert entry["status"] == "pending"
    assert entry["category"] in ("too_long", "missed_context")

    state.ask("今天好累")
    assert len(inbox.list_entries()) == 1  # 闲聊不误报
