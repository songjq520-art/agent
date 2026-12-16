# tests/test_channel_approval_exit_20261206.py（A+B 第 3 包：A3+A6）
# 2026-12-06：验三件事——
#   A3 QQ 确认出口：助手在渠道里停在确认卡上时，用户不再只收到
#     沉默，而是收到一条说清事项的确认提示；回「确认」走
#     resolve_approval 恢复执行、结果回达；回无关内容不误批；
#     跨会话隔离（别人的「确认」批不到本会话的挂起）；四种例外
#     （抽验围栏外写删）在 QQ 路径上同样先建卡、经确认出口问用户。
#   A6a 长度规矩：第 6 条带具体数字（段落/字数/列举上限）。
#   A6b 第 14 条逐步报进度只限网页：渠道会话的系统提示不含它。
#   A6c QQ 分条发送：超长按段落切、代码围栏不切坏、顺序拼接等价。
# 全部离线：QQ 用 MockTransport + FakeHTTP，ChatState 用打桩替身
# （只验渠道接线，ask/resolve 本身由别处测）。

import time

import pytest

from channels.qq.adapter import QQ_SPLIT_LIMIT_CHARS, split_qq_message
from channels.qq.config import TOKEN_URL
from channels.qq.mock_transport import MockTransport
from tools.agent_loop import LOOP_SYSTEM_MESSAGE, build_loop_system_message
from web.server import start_channels

OWNER_A = "OWNER-A"
OWNER_B = "OWNER-B"

NEEDS = {
    "task_id": "task-1",
    "run_id": "run-1",
    "approval_id": "appr-1",
    "tool": "delete_memory",
    "args": {"text": "示例面食"},
    "summary": "删除记忆「示例面食」",
    "risk_level": "medium",
    "expires_at": None,
}


class FakeResp:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.content = b"x"

    def json(self):
        return self._data


class FakeHTTP:
    def __init__(self):
        self.posts = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append({"url": url, "json": json, "headers": headers})
        if url == TOKEN_URL:
            return FakeResp({"access_token": "tok-123", "expires_in": 7200})
        return FakeResp({"id": "sent-1"})

    def get(self, url, headers=None, timeout=None):
        return FakeResp({"url": "wss://mock.gateway/"})

    def posts_to(self, fragment):
        return [p for p in self.posts if fragment in p["url"]]


class StubState:
    """ChatState 替身：ask / resolve_approval 都记账，行为可编排。"""

    def __init__(self):
        self.channel_service = None
        self.ask_calls = []      # [(text, conversation_key)]
        self.resolve_calls = []  # [(task_id, approval_id, decision, key)]
        self.ask_handler = lambda text, key: {"reply": "普通回复", "mode": "real"}
        self.resolve_handler = lambda tid, aid, dec, key: {
            "ok": True, "reply": "恢复执行完了。"
        }

    def ask(self, text, conversation_key=None, inbound=None):
        self.ask_calls.append((text, conversation_key))
        return self.ask_handler(text, conversation_key)

    def resolve_approval(self, task_id, approval_id, decision,
                         conversation_key=None):
        self.resolve_calls.append(
            (task_id, approval_id, decision, conversation_key)
        )
        return self.resolve_handler(
            task_id, approval_id, decision, conversation_key
        )


def _wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _c2c(text, sender, msg_id, seq):
    return {
        "op": 0, "s": seq, "t": "C2C_MESSAGE_CREATE",
        "d": {
            "id": msg_id, "content": text,
            "timestamp": "2026-12-06T10:00:00+08:00",
            "author": {"user_openid": sender},
        },
    }


@pytest.fixture
def stack(tmp_path):
    state = StubState()
    transport = MockTransport()
    transport.feed({"op": 10, "d": {"heartbeat_interval": 45000}})
    transport.feed(
        {"op": 0, "s": 0, "t": "READY", "d": {"session_id": "s1"}}
    )
    http = FakeHTTP()
    env = {
        "SHIER_CHANNELS_ENABLED": "1",
        "SHIER_QQ_APP_ID": "app-1",
        "SHIER_QQ_APP_SECRET": "sec-1",
    }
    service = start_channels(
        state,
        environ=env,
        pairing_path=tmp_path / "pairing.json",
        qq_http=http,
        qq_transport_factory=lambda: transport,
    )
    assert service is not None
    assert _wait_for(lambda: service.health()["qq"].get("session") is True)
    service.pairing.add_owner("qq", OWNER_A)
    service.pairing.add_owner("qq", OWNER_B)
    yield state, service, transport, http
    service.stop()


def _sends(http, sender):
    return http.posts_to(f"/v2/users/{sender}/messages")


def _feed(transport, text, sender, msg_id, seq):
    transport.feed(_c2c(text, sender, msg_id, seq))


# ---------- A3 ①：停在确认卡上不再是沉默 ----------


def test_waiting_approval_sends_confirmation_prompt(stack):
    state, service, transport, http = stack
    state.ask_handler = lambda text, key: {
        "reply": "", "mode": "waiting_approval", "needs_approval": dict(NEEDS),
    }
    _feed(transport, "删掉示例面食那条记忆", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)
    sent = _sends(http, OWNER_A)[0]["json"]
    assert "删除记忆「示例面食」" in sent["content"]  # 事项摘要说清了
    assert "delete_memory" in sent["content"]       # 工具名也在
    assert "确认" in sent["content"]                  # 告诉用户怎么批
    assert sent["msg_id"] == "m-1"                    # 仍是被动回复


# ---------- A3 ②：回「确认」走恢复路、结果回达；回无关内容不误批 ----------


def test_confirm_reply_resolves_and_result_comes_back(stack):
    state, service, transport, http = stack
    state.ask_handler = lambda text, key: {
        "reply": "", "mode": "waiting_approval", "needs_approval": dict(NEEDS),
    }
    _feed(transport, "删掉示例面食那条记忆", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)

    _feed(transport, "确认", OWNER_A, "m-2", 2)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 2)
    assert state.resolve_calls == [
        ("task-1", "appr-1", "confirm", "qq:dm:OWNER-A")
    ]
    assert _sends(http, OWNER_A)[1]["json"]["content"] == "恢复执行完了。"
    # 恢复走的是 resolve 路，不是把「确认」当新问题再问一遍
    assert [c[0] for c in state.ask_calls] == ["删掉示例面食那条记忆"]


def test_unrelated_reply_does_not_approve(stack):
    state, service, transport, http = stack
    state.ask_handler = lambda text, key: {
        "reply": "", "mode": "waiting_approval", "needs_approval": dict(NEEDS),
    }
    _feed(transport, "删掉示例面食那条记忆", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)

    state.ask_handler = lambda text, key: {"reply": "今天晴天", "mode": "real"}
    _feed(transport, "今天天气怎么样", OWNER_A, "m-2", 2)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 2)
    assert state.resolve_calls == []  # 没被误批
    # 无关内容按新消息正常走 ask
    assert state.ask_calls[-1][0] == "今天天气怎么样"
    assert _sends(http, OWNER_A)[1]["json"]["content"] == "今天晴天"

    # 挂起已随新消息作废：再回「确认」也只是普通消息，不许批旧卡
    _feed(transport, "确认", OWNER_A, "m-3", 3)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 3)
    assert state.resolve_calls == []
    assert state.ask_calls[-1][0] == "确认"


def test_cancel_reply_resolves_as_cancel(stack):
    state, service, transport, http = stack
    state.ask_handler = lambda text, key: {
        "reply": "", "mode": "waiting_approval", "needs_approval": dict(NEEDS),
    }
    state.resolve_handler = lambda tid, aid, dec, key: {
        "ok": True, "reply": "好的，不删了。"
    }
    _feed(transport, "删掉示例面食那条记忆", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)
    _feed(transport, "取消", OWNER_A, "m-2", 2)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 2)
    assert state.resolve_calls == [
        ("task-1", "appr-1", "cancel", "qq:dm:OWNER-A")
    ]
    assert _sends(http, OWNER_A)[1]["json"]["content"] == "好的，不删了。"


# ---------- A3 ③：跨会话隔离 ----------


def test_other_session_confirm_cannot_approve(stack):
    state, service, transport, http = stack
    state.ask_handler = lambda text, key: {
        "reply": "", "mode": "waiting_approval", "needs_approval": dict(NEEDS),
    }
    _feed(transport, "删掉示例面食那条记忆", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)

    # B 没有挂起：B 的「确认」只是 B 的普通消息，批不到 A 的卡
    state.ask_handler = lambda text, key: {"reply": "B 的普通回复", "mode": "real"}
    _feed(transport, "确认", OWNER_B, "m-2", 2)
    assert _wait_for(lambda: len(_sends(http, OWNER_B)) == 1)
    assert state.resolve_calls == []

    # A 自己的「确认」仍然有效
    _feed(transport, "确认", OWNER_A, "m-3", 3)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 2)
    assert state.resolve_calls == [
        ("task-1", "appr-1", "confirm", "qq:dm:OWNER-A")
    ]


# ---------- A3 ④：四种例外在 QQ 路径同样建卡（抽验围栏外写删） ----------


def test_outside_fence_write_still_cards_on_qq_path(stack, tmp_path, monkeypatch):
    """事项已批准时，围栏外 rm 命令经真网关判定仍要单独确认；
    这张卡经 QQ 确认出口发到用户手里，而不是被事项批准吞掉。"""
    from tasks.task_store import TaskStore
    from tools.audit import AuditLog
    from tools.command_tool import register_command_tools
    from tools.matter_approval import MatterApprovalStore
    from tools.tool_gateway import ToolGateway

    monkeypatch.setenv("TWELVE_WORKSPACE", str(tmp_path / "ws"))
    register_command_tools()
    matter_store = MatterApprovalStore(str(tmp_path / "matter.json"))
    scope = "conv:qq:dm:OWNER-A|task-x"
    matter_store.grant(scope)  # 事项已批准——普通步骤本可直行
    gateway = ToolGateway(
        audit_log=AuditLog(str(tmp_path / "audit.log")),
        matter_store=matter_store,
    )
    task_store = TaskStore(file_path=str(tmp_path / "tasks.json"))

    def ask_with_gateway(text, key):
        outcome = gateway.execute(
            "run_command", {"argv": ["rm", "/tmp/outside_fence_qq.txt"]},
            task_id="task-x", tool_call_id="call-x", matter_scope=scope,
        )
        assert outcome["decision"] == "needs_approval", outcome
        approval = outcome["approval"]
        return {
            "reply": "", "mode": "waiting_approval",
            "needs_approval": {
                "task_id": "task-x",
                "approval_id": approval["approval_id"],
                "tool": "run_command",
                "summary": "确认执行这个操作",
            },
        }

    state, service, transport, http = stack
    state.ask_handler = ask_with_gateway
    _feed(transport, "把外面的临时文件删了", OWNER_A, "m-1", 1)
    assert _wait_for(lambda: len(_sends(http, OWNER_A)) == 1)
    content = _sends(http, OWNER_A)[0]["json"]["content"]
    assert "run_command" in content and "确认" in content
    assert task_store is not None  # 网关/任务存储都是临时件，没碰真库


# ---------- A6a：长度规矩带具体数字 ----------


def test_length_rule_has_concrete_numbers():
    rule6 = [
        line for line in LOOP_SYSTEM_MESSAGE.split("\n")
        if line.startswith("6.")
    ]
    assert rule6, "第 6 条不见了"
    text = rule6[0]
    assert "先给结论，再给必要的解释" in text  # 老口径保留
    assert "3 段" in text   # 段落软上限
    assert "5 条" in text   # 列举软上限
    assert "详细" in text   # 用户明确要详细时才放长


# ---------- A6b：第 14 条只限网页 ----------


def test_progress_rule_web_only():
    web_msg = build_loop_system_message()
    assert "第几步/共几步" in web_msg  # 网页照旧逐步报进度
    qq_msg = build_loop_system_message(channel="qq")
    assert "第几步/共几步" not in qq_msg  # 渠道会话关掉逐步报进度
    assert "先给结论" in qq_msg  # 其他规矩不受影响


# ---------- A6c：QQ 分条 ----------


def test_split_short_text_untouched():
    assert split_qq_message("你好") == ["你好"]
    assert split_qq_message("") == [""]


def test_split_long_text_by_paragraphs():
    para = "第一段。" + "话" * 100
    text = "\n\n".join([para] * 15)  # 每段 104 字、共 1500+ 字
    parts = split_qq_message(text)
    assert len(parts) >= 2
    assert all(len(p) <= QQ_SPLIT_LIMIT_CHARS for p in parts)
    assert "\n\n".join(parts) == text  # 顺序拼接与原文等价


def test_split_code_fence_not_broken():
    code_line = "print('hello world')  # 代码行\n"
    text = "先看代码：\n\n```python\n" + code_line * 80 + "```\n\n完了。"
    parts = split_qq_message(text)
    assert len(parts) >= 2
    for part in parts:
        assert part.count("```") % 2 == 0, f"围栏没闭合：{part[:80]}"
        assert len(part) <= QQ_SPLIT_LIMIT_CHARS + 20
    # 把分条里补的围栏标记去掉后，代码行一行不丢、顺序不变
    rejoined = "\n".join(parts)
    assert rejoined.count("print('hello world')") == 80
    assert "```python" in parts[0] or "```python" in rejoined


def test_split_single_long_line_by_sentences():
    sentence = "这是一个句子，讲一件事。"
    text = sentence * 200  # 单行 2400 字、无换行
    parts = split_qq_message(text)
    assert len(parts) >= 3
    assert all(len(p) <= QQ_SPLIT_LIMIT_CHARS for p in parts)
    assert "".join(parts) == text


def test_qq_send_splits_long_reply(stack):
    """经真门 send：长回复分条顺序发出，每条都带同一 msg_id 被动回复。"""
    state, service, transport, http = stack
    long_reply = "\n\n".join("第%d段。" % i + "内容" * 60 for i in range(12))
    state.ask_handler = lambda text, key: {"reply": long_reply, "mode": "real"}
    _feed(transport, "给我长一点的", OWNER_A, "m-long", 1)
    sends = lambda: _sends(http, OWNER_A)
    assert _wait_for(lambda: len(sends()) >= 2)
    parts = [s["json"]["content"] for s in sends()]
    assert all(s["json"]["msg_id"] == "m-long" for s in sends())
    assert "\n\n".join(parts) == long_reply
