# tests/test_turn_trace_20261211.py（T1：透视单——旁路 JSONL，只记骨架+ID）
#
# 覆盖口径：
#   - 严格字段白名单：prompt/reply/memory_text/user_text/tool_args/api_key
#     及嵌套项里的原文一律剥掉，绝不落盘；
#   - append_turn_trace 正常落盘单行 JSONL，自动补 ts；
#   - prune_turn_traces(keep_days=30) 只删过期行、保留有效行，返回删除条数；
#   - 写入失败不抛异常（静默降级+记日志），绝不拦聊天主链；
#   - 会话键哈希不包含原会话键明文。

import json
from datetime import datetime, timedelta, timezone

from tools.turn_trace import (
    ALLOWED_TOP_LEVEL_KEYS,
    append_turn_trace,
    hash_session_key,
    prune_turn_traces,
    sanitize_turn_trace,
)


def test_sanitize_strips_raw_text_and_secrets_at_all_levels():
    raw = {
        "turn_id": "t-001",
        "ts": "2026-12-11T10:00:00Z",
        "channel": "web",
        "session_key_hash": hash_session_key("web:conv:secret-id"),
        "turn_kind": "followup_delta",
        "persona_mode": "chat",
        "scene": "chat",
        "scene_confidence": "high",
        "scene_reasons": ["chitchat_signal", "no_active_task"],
        "recalled_memories": [
            {
                "id": "mem-1",
                "score": 0.82,
                "injected": True,
                "text": "绝对不能落盘的记忆原文",
                "metadata": {"source": "user"},
            },
            {
                "id": "mem-2",
                "score": 0.31,
                "injected": False,
                "memory": "也不能落盘",
            },
        ],
        "provider": "deepseek",
        "model": "deepseek-flash",
        "memory_actions": [
            {
                "action": "drop",
                "category": "smalltalk",
                "id": None,
                "question_id": None,
                "reason_code": "smalltalk",
                "text": "在吗有点无聊",
            },
            {
                "action": "hold",
                "category": "ambiguous",
                "id": None,
                "question_id": "q-123",
                "held_text": "拿不准的原话",
            },
            {
                "action": "store",
                "category": "preference",
                "id": "mem-9",
                "memory": "我喜欢喝美式",
            },
        ],
        "correction_kind": "style",
        "correction_category": "too_long",
        "correction_captured": True,
        "session_tact_codes": ["prefer_short"],
        "reply_len": 42,
        "tools_used": ["search", {"name": "calculate", "args": {"expr": "1+1"}}],
        "cost_usd": 0.00025,
        "duration_ms": 312.5,
        "degraded_codes": [],
        # 以下均为禁止字段，必须全部剥掉
        "prompt": "示例用户 原话不能落盘",
        "reply": "助手回复原文不能落盘",
        "memory_text": "记忆原文",
        "user_text": "用户原话",
        "tool_args": {"query": "机密"},
        "api_key": "sk-super-secret-12345",
        "system_prompt": "系统提示词",
        "messages": [{"role": "user", "content": "历史原文"}],
    }
    clean = sanitize_turn_trace(raw)

    assert set(clean.keys()).issubset(ALLOWED_TOP_LEVEL_KEYS)
    serialized = json.dumps(clean, ensure_ascii=False)
    for forbidden in (
        "示例用户 原话不能落盘",
        "助手回复原文不能落盘",
        "绝对不能落盘的记忆原文",
        "也不能落盘",
        "在吗有点无聊",
        "拿不准的原话",
        "我喜欢喝美式",
        "sk-super-secret-12345",
        "系统提示词",
        "历史原文",
        "机密",
        "1+1",
        "secret-id",
        "prompt",
        "tool_args",
        "api_key",
    ):
        assert forbidden not in serialized

    assert clean["turn_id"] == "t-001"
    assert clean["recalled_memories"] == [
        {"id": "mem-1", "score": 0.82, "injected": True},
        {"id": "mem-2", "score": 0.31, "injected": False},
    ]
    assert clean["memory_actions"] == [
        {"action": "drop", "category": "smalltalk", "id": None, "question_id": None, "reason_code": "smalltalk"},
        {"action": "hold", "category": "ambiguous", "id": None, "question_id": "q-123", "reason_code": None},
        {"action": "store", "category": "preference", "id": "mem-9", "question_id": None, "reason_code": None},
    ]
    assert clean["tools_used"] == ["search", "calculate"]
    assert clean["reply_len"] == 42


def test_append_and_prune_30_days(tmp_path):
    trace_file = tmp_path / "traces" / "turn_traces.jsonl"
    now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=31)).isoformat().replace("+00:00", "Z")
    edge_ts = (now - timedelta(days=29)).isoformat().replace("+00:00", "Z")
    fresh_ts = now.isoformat().replace("+00:00", "Z")

    assert append_turn_trace({"turn_id": "old-1", "ts": old_ts, "prompt": "secret"}, path=trace_file) is True
    assert append_turn_trace({"turn_id": "keep-1", "ts": edge_ts, "scene": "chat"}, path=trace_file) is True
    assert append_turn_trace({"turn_id": "keep-2", "ts": fresh_ts, "scene": "task"}, path=trace_file) is True

    lines_before = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(lines_before) == 3
    assert "secret" not in trace_file.read_text(encoding="utf-8")

    removed = prune_turn_traces(keep_days=30, path=trace_file, now=now)
    assert removed == 1

    lines_after = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert [row["turn_id"] for row in lines_after] == ["keep-1", "keep-2"]


def test_append_failure_does_not_raise(tmp_path, caplog):
    # 把目标路径指到一个已存在的目录，打开写入必然 OSError，绝不抛异常。
    bad_path = tmp_path / "is_a_directory"
    bad_path.mkdir()
    ok = append_turn_trace({"turn_id": "t-err", "scene": "chat"}, path=bad_path)
    assert ok is False


def test_prune_missing_file_returns_zero(tmp_path):
    assert prune_turn_traces(keep_days=30, path=tmp_path / "missing.jsonl") == 0


def test_append_autofills_timestamp(tmp_path):
    trace_file = tmp_path / "auto_ts.jsonl"
    assert append_turn_trace({"turn_id": "t-auto", "scene": "chat"}, path=trace_file) is True
    row = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    assert row["turn_id"] == "t-auto"
    assert row["ts"].endswith("Z")
