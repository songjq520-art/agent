# tests/test_channel_qq_botpy_20261206.py（QQ 门 botpy 传输实现离线测试）
# 2026-12-06 A+B 第 4 包（B 包）：QQ 网关传输层换 qq-botpy-sdk。
# 全部离线：不用真凭据、不连真网关。覆盖：
#   - SDK 消息 → InboundMessage 与 legacy QQDoor._to_inbound 逐字段一致；
#   - send 经假 api 的参数（openid/group_openid、msg_id、msg_seq、分条）；
#   - health 键名口径与 legacy 一致、未启动不假报 ok；
#   - 队列+消费线程：SDK 回调只投递不跑业务（门框 handler 阻塞时
#     投递立刻返回，handler 在消费线程里跑）；
#   - service 接线开关 SHIER_QQ_TRANSPORT（默认 botpy、legacy、
#     SDK 导入失败自动回退 legacy）。

import asyncio
import dataclasses
import sys
import threading
import time

import pytest

from channels.message import OutboundMessage
from channels.qq.adapter import QQDoor
from channels.qq.config import QQConfig

CONFIG = QQConfig(app_id="test-app", app_secret="test-secret")

C2C_DATA = {
    "id": "msg-c2c-1",
    "content": "你好 <@!999> 世界",
    "timestamp": "2026-12-06T10:00:00+08:00",
    "author": {"user_openid": "USER_OPENID", "username": "boos"},
}

GROUP_DATA = {
    "id": "msg-group-1",
    "content": "<@!999> 在吗",
    "timestamp": "2026-12-06T10:01:00+08:00",
    "group_openid": "GROUP_OPENID",
    "author": {"member_openid": "MEMBER_OPENID", "username": "boos"},
}


def _normalized(event_type, data):
    from botpy.protocol.events import RawEvent, normalize_inbound_message

    msg = normalize_inbound_message(
        RawEvent(event_type=event_type, data=dict(data), sequence=7)
    )
    assert msg is not None
    return msg


def _legacy(event_type, data):
    door = QQDoor(CONFIG)
    return door._to_inbound(event_type, dict(data))


def _assert_same_inbound(a, b, skip_raw=False):
    da = dataclasses.asdict(a)
    db = dataclasses.asdict(b)
    da.pop("id")
    db.pop("id")
    if skip_raw:
        da.pop("raw")
        db.pop("raw")
    assert da == db


# ---------- 映射：与 legacy 逐字段一致 ----------


def test_normalized_c2c_maps_same_as_legacy():
    from channels.qq.botpy_door import botpy_message_to_inbound

    sdk_msg = _normalized("C2C_MESSAGE_CREATE", C2C_DATA)
    got = botpy_message_to_inbound(sdk_msg)
    _assert_same_inbound(got, _legacy("C2C_MESSAGE_CREATE", C2C_DATA))


def test_normalized_group_maps_same_as_legacy():
    from channels.qq.botpy_door import botpy_message_to_inbound

    sdk_msg = _normalized("GROUP_AT_MESSAGE_CREATE", GROUP_DATA)
    got = botpy_message_to_inbound(sdk_msg)
    _assert_same_inbound(got, _legacy("GROUP_AT_MESSAGE_CREATE", GROUP_DATA))


def test_sdk_message_object_c2c_maps_same_as_legacy():
    from botpy.message import C2CMessage

    from channels.qq.botpy_door import botpy_message_to_inbound

    sdk_msg = C2CMessage(None, "evt-1", dict(C2C_DATA))
    got = botpy_message_to_inbound(sdk_msg)
    _assert_same_inbound(
        got, _legacy("C2C_MESSAGE_CREATE", C2C_DATA), skip_raw=True
    )


def test_sdk_message_object_group_maps_same_as_legacy():
    from botpy.message import GroupMessage

    from channels.qq.botpy_door import botpy_message_to_inbound

    sdk_msg = GroupMessage(None, "evt-2", dict(GROUP_DATA))
    got = botpy_message_to_inbound(sdk_msg)
    _assert_same_inbound(
        got, _legacy("GROUP_AT_MESSAGE_CREATE", GROUP_DATA), skip_raw=True
    )


def test_unknown_scope_returns_none():
    from channels.qq.botpy_door import botpy_message_to_inbound

    sdk_msg = _normalized("AT_MESSAGE_CREATE", {
        "id": "m1", "content": "hi", "channel_id": "CH1",
        "author": {"id": "U1"},
    })
    assert botpy_message_to_inbound(sdk_msg) is None


# ---------- 假 Client / 假 api ----------


class FakeAPI:
    def __init__(self):
        self.calls = []

    async def post_c2c_message(self, **kwargs):
        self.calls.append(("c2c", kwargs))
        return {"id": "sent-c2c"}

    async def post_group_message(self, **kwargs):
        self.calls.append(("group", kwargs))
        return {"id": "sent-group"}


class FakeBotpyClient:
    """BotpyDoor 用到的 Client 表面：loop / api / start / close / is_closed。"""

    def __init__(self, door):
        self._door = door
        self.loop = asyncio.new_event_loop()
        self.api = FakeAPI()
        self._closed = False
        self._close_event = None
        self.started_with = None

    async def start(self, appid, secret):
        self.started_with = (appid, secret)
        self._close_event = asyncio.Event()
        if self._closed:
            self._close_event.set()
        await self._close_event.wait()

    async def close(self):
        self._closed = True
        if self._close_event is not None:
            self._close_event.set()

    def is_closed(self):
        return self._closed

    # 测试驱动点：模拟 SDK 在事件循环里收到一条消息 / 会话就绪。
    def simulate_sdk_message(self, sdk_msg):
        self._door._enqueue_sdk_message(sdk_msg)

    def simulate_ready(self):
        self._door._note_ready()


def _make_door(tmp_path, on_message=None):
    from channels.qq.botpy_door import BotpyDoor

    return BotpyDoor(
        CONFIG,
        on_message=on_message,
        session_dir=tmp_path / "sess",
        client_factory=lambda door: FakeBotpyClient(door),
    )


# ---------- health / start / stop ----------


def test_health_before_start_not_ok_and_legacy_keys(tmp_path):
    door = _make_door(tmp_path)
    h = door.health()
    assert h["door"] == "qq"
    assert h["ok"] is False
    assert h["connected"] is False
    assert h["session"] is False
    assert "detail" in h


def test_start_stop_and_health_session(tmp_path):
    door = _make_door(tmp_path)
    door.start()
    try:
        deadline = time.time() + 5
        while door._client is None and time.time() < deadline:
            time.sleep(0.01)
        assert door._client is not None
        assert door._client.started_with == ("test-app", "test-secret")
        assert door.health()["session"] is False
        door._client.simulate_ready()
        h = door.health()
        assert h["session"] is True
        assert h["ok"] is True
        assert h["connected"] is True
    finally:
        door.stop()
    assert door.health()["ok"] is False


def test_send_before_start_raises(tmp_path):
    door = _make_door(tmp_path)
    with pytest.raises(RuntimeError):
        door.send(OutboundMessage(
            channel="qq", chat_type="c2c", target_id="U1", text="hi"))


# ---------- send：参数与分条 ----------


def test_send_c2c_splits_and_carries_msg_id(tmp_path):
    door = _make_door(tmp_path)
    door.start()
    try:
        deadline = time.time() + 5
        while door._client is None and time.time() < deadline:
            time.sleep(0.01)
        long_text = "甲" * 1000 + "\n" + "乙" * 500
        result = door.send(OutboundMessage(
            channel="qq", chat_type="c2c", target_id="USER_OPENID",
            text=long_text, reply_to_msg_id="orig-1"))
        calls = door._client.api.calls
        assert len(calls) == 2
        assert all(kind == "c2c" for kind, _ in calls)
        assert calls[0][1]["openid"] == "USER_OPENID"
        assert calls[0][1]["msg_id"] == "orig-1"
        assert calls[1][1]["msg_id"] == "orig-1"
        # 同一 msg_id 多条被动回复靠 msg_seq 区分（SDK 规矩）。
        assert calls[0][1]["msg_seq"] != calls[1][1]["msg_seq"]
        joined = "".join(kw["content"] for _, kw in calls)
        assert joined.replace("\n", "") == long_text.replace("\n", "")
        assert result == {"id": "sent-c2c"}
    finally:
        door.stop()


def test_send_c2c_long_single_line_code_fence_no_hang(tmp_path):
    """P0-1 端到端：BotpyDoor.send 发送超长单行代码块不死循环，正常分条且每条围栏闭合。"""
    door = _make_door(tmp_path)
    door.start()
    try:
        deadline = time.time() + 5
        while door._client is None and time.time() < deadline:
            time.sleep(0.01)
        payload = "b" * 1500
        long_code = f"```python\n{payload}\n```"
        result = door.send(OutboundMessage(
            channel="qq", chat_type="c2c", target_id="USER_OPENID",
            text=long_code, reply_to_msg_id="orig-fence"))
        calls = door._client.api.calls
        assert len(calls) >= 2
        for kind, kw in calls:
            assert kind == "c2c"
            assert kw["content"].count("```") == 2
        reconstructed = "".join(
            kw["content"][len("```python\n") : -len("\n```")]
            for _, kw in calls
        )
        assert reconstructed == payload
        assert result == {"id": "sent-c2c"}
    finally:
        door.stop()


def test_send_group_uses_group_openid_and_no_msg_id_when_not_reply(tmp_path):
    door = _make_door(tmp_path)
    door.start()
    try:
        deadline = time.time() + 5
        while door._client is None and time.time() < deadline:
            time.sleep(0.01)
        door.send(OutboundMessage(
            channel="qq", chat_type="group", target_id="GROUP_OPENID",
            text="群里好"))
        calls = door._client.api.calls
        assert len(calls) == 1
        kind, kwargs = calls[0]
        assert kind == "group"
        assert kwargs["group_openid"] == "GROUP_OPENID"
        assert kwargs["content"] == "群里好"
        assert kwargs.get("msg_id") is None
    finally:
        door.stop()


# ---------- 队列：回调只投递、业务在消费线程 ----------


def test_enqueue_does_not_block_on_frame_handler(tmp_path):
    handler_started = threading.Event()
    handler_release = threading.Event()
    received = []

    def on_message(door, inbound):
        handler_started.set()
        handler_release.wait(timeout=10)
        received.append(inbound)

    door = _make_door(tmp_path, on_message=on_message)
    door.start()
    try:
        deadline = time.time() + 5
        while door._client is None and time.time() < deadline:
            time.sleep(0.01)
        sdk_msg = _normalized("C2C_MESSAGE_CREATE", C2C_DATA)
        t0 = time.time()
        door._client.simulate_sdk_message(sdk_msg)
        elapsed = time.time() - t0
        # 投递必须立刻返回，哪怕门框 handler 还堵着。
        assert elapsed < 1.0
        assert handler_started.wait(timeout=5)
        assert received == []  # handler 还没放行
        handler_release.set()
        deadline = time.time() + 5
        while not received and time.time() < deadline:
            time.sleep(0.01)
        assert len(received) == 1
        _assert_same_inbound(
            received[0], _legacy("C2C_MESSAGE_CREATE", C2C_DATA))
    finally:
        handler_release.set()
        door.stop()


# ---------- service 接线开关 ----------


def _qq_env(**extra):
    env = {"SHIER_QQ_APP_ID": "test-app", "SHIER_QQ_APP_SECRET": "test-secret"}
    env.update(extra)
    return env


def test_service_defaults_to_botpy_door():
    from channels.qq.botpy_door import BotpyDoor
    from channels.service import build_doors

    doors = build_doors(_qq_env())
    assert isinstance(doors[0], BotpyDoor)


def test_service_legacy_switch():
    from channels.service import build_doors

    doors = build_doors(_qq_env(SHIER_QQ_TRANSPORT="legacy"))
    assert isinstance(doors[0], QQDoor)
    assert not type(doors[0]).__name__ == "BotpyDoor"


def test_service_falls_back_to_legacy_when_sdk_missing(monkeypatch, caplog):
    from channels.service import build_doors

    monkeypatch.setitem(sys.modules, "channels.qq.botpy_door", None)
    with caplog.at_level("WARNING", logger="channels.service"):
        doors = build_doors(_qq_env(SHIER_QQ_TRANSPORT="botpy"))
    assert isinstance(doors[0], QQDoor)
    assert any("botpy" in r.message.lower() for r in caplog.records)
