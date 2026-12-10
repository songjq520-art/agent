# tests/test_channel_qq_20261204.py（渠道层 + QQ 门离线测试）
# 2026-12-04：渠道层第一版。全部离线：QQ 网关用 MockTransport 喂帧，
# REST 用 FakeHTTP 记请求，不连真号、不用真凭据、不花钱。
# 覆盖：配置读取、Hello→Identify 握手、READY 建会话、心跳、
# 断线 Resume、私聊/群聊全链路（收到消息→门框查名单→主服务回复→
# REST 发回去）、名单外配对码流程、配对码过期。

import pytest

from channels.frame import RESULT_HANDLED, RESULT_PAIRING, ChannelFrame
from channels.pairing import PAIRING_CODE_TTL_SECONDS, PairingStore
from channels.qq.adapter import (
    INTENT_GROUP_AND_C2C,
    OP_HEARTBEAT,
    OP_IDENTIFY,
    OP_RESUME,
    QQ_SPLIT_LIMIT_CHARS,
    QQDoor,
    ReconnectNeeded,
    split_qq_message,
)
from channels.qq.config import TOKEN_URL, QQConfig
from channels.qq.mock_transport import MockTransport

OWNER = "OWNER_OPENID"
STRANGER = "STRANGER_OPENID"
GROUP = "GROUP_OPENID"


class FakeResp:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.content = b"x"

    def json(self):
        return self._data


class FakeHTTP:
    """记下所有请求并按 URL 给假响应。"""

    def __init__(self):
        self.posts = []
        self.gets = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append({"url": url, "json": json, "headers": headers})
        if url == TOKEN_URL:
            return FakeResp({"access_token": "tok-123", "expires_in": 7200})
        return FakeResp({"id": "sent-1"})

    def get(self, url, headers=None, timeout=None):
        self.gets.append({"url": url, "headers": headers})
        return FakeResp({"url": "wss://mock.gateway/"})

    def posts_to(self, fragment):
        return [p for p in self.posts if fragment in p["url"]]


def hello_frame(interval_ms=45000):
    return {"op": 10, "d": {"heartbeat_interval": interval_ms}}


def ready_frame():
    return {"op": 0, "s": 0, "t": "READY", "d": {"session_id": "sess-1"}}


def c2c_frame(text="你好，十二", sender=OWNER, msg_id="msg-1", seq=1):
    return {
        "op": 0,
        "s": seq,
        "t": "C2C_MESSAGE_CREATE",
        "d": {
            "id": msg_id,
            "content": text,
            "timestamp": "2026-12-04T10:00:00+08:00",
            "author": {"user_openid": sender},
        },
    }


def group_frame(text="十二在吗", sender=OWNER, msg_id="gmsg-1", seq=2):
    return {
        "op": 0,
        "s": seq,
        "t": "GROUP_AT_MESSAGE_CREATE",
        "d": {
            "id": msg_id,
            "content": text,
            "timestamp": "2026-12-04T10:01:00+08:00",
            "group_openid": GROUP,
            "author": {"member_openid": sender},
        },
    }


def make_stack(tmp_path, handler, owners=(), clock=None):
    store = PairingStore(
        tmp_path / "pairing.json",
        code_factory=lambda: "123456",
        clock=lambda: 1000.0,
    )
    for owner in owners:
        store.add_owner("qq", owner)
    frame = ChannelFrame(store, handler)
    transport = MockTransport()
    http = FakeHTTP()
    door = QQDoor(
        QQConfig(app_id="app-1", app_secret="sec-1"),
        http=http,
        transport_factory=lambda: transport,
        clock=clock or (lambda: 0.0),
    )
    door.on_message = frame.receive
    return store, door, transport, http


def handshake(door, transport):
    """喂 Hello 并处理：应发出 Identify；再喂 READY 建会话。"""
    transport.feed(hello_frame())
    door.connect()
    door.process_one()
    transport.feed(ready_frame())
    door.process_one()


# ---------- 配置 ----------


def test_config_from_env_and_file(tmp_path):
    cfg = QQConfig.from_env(
        {"SHIER_QQ_APP_ID": "a1", "SHIER_QQ_APP_SECRET": "s1"}
    )
    assert cfg.app_id == "a1" and cfg.app_secret == "s1"
    cfg.require_credentials()  # 不抛错

    path = tmp_path / "qq.json"
    path.write_text('{"app_id": "a2", "app_secret": "s2"}', encoding="utf-8")
    cfg2 = QQConfig.from_env({"SHIER_QQ_CONFIG": str(path)})
    assert cfg2.app_id == "a2" and cfg2.app_secret == "s2"

    with pytest.raises(RuntimeError):
        QQConfig.from_env({}).require_credentials()


# ---------- 握手 / 会话 ----------


def test_handshake_identify(tmp_path):
    _, door, transport, http = make_stack(tmp_path, lambda inbound: "好")
    transport.feed(hello_frame())
    door.connect()
    assert transport.connected_url == "wss://mock.gateway/"
    door.process_one()
    assert transport.sent_ops() == [OP_IDENTIFY]
    identify = transport.sent[0]["d"]
    assert identify["token"] == "QQBot tok-123"
    assert identify["intents"] == INTENT_GROUP_AND_C2C
    # token 只拿了一次（发 Identify 时复用缓存）
    assert len(http.posts_to("getAppAccessToken")) == 1


def test_heartbeat_after_interval(tmp_path):
    now = [0.0]
    _, door, transport, _ = make_stack(
        tmp_path, lambda inbound: "好", clock=lambda: now[0]
    )
    handshake(door, transport)
    transport.feed(c2c_frame())  # seq=1，但没人处理也先喂给 seq 逻辑
    # 先把这帧收掉（handler 是名单外路径前先确认：OWNER 未加名单会走配对，
    # 这里只关心心跳的 d 值，用 process_one 推进 seq 即可）
    door.process_one()
    now[0] = 44.0
    door.maybe_heartbeat()
    assert transport.sent_ops().count(OP_HEARTBEAT) == 0
    now[0] = 46.0
    door.maybe_heartbeat()
    beats = [f for f in transport.sent if f["op"] == OP_HEARTBEAT]
    assert len(beats) == 1 and beats[0]["d"] == 1


def test_reconnect_resume(tmp_path):
    transports = []

    def factory():
        t = MockTransport()
        transports.append(t)
        return t

    store = PairingStore(tmp_path / "pairing.json")
    frame = ChannelFrame(store, lambda inbound: "好")
    door = QQDoor(
        QQConfig(app_id="app-1", app_secret="sec-1"),
        http=FakeHTTP(),
        transport_factory=factory,
        clock=lambda: 0.0,
    )
    door.on_message = frame.receive

    t1 = None
    door.connect()
    t1 = transports[-1]
    t1.feed(hello_frame())
    door.process_one()
    t1.feed(ready_frame())
    door.process_one()
    t1.feed(c2c_frame(seq=7))
    door.process_one()  # seq 推进到 7
    t1.feed({"op": 7})
    with pytest.raises(ReconnectNeeded):
        door.process_one()

    door.connect()  # 新连接
    t2 = transports[-1]
    assert t2 is not t1
    t2.feed(hello_frame())
    door.process_one()
    assert t2.sent_ops() == [OP_RESUME]
    resume = t2.sent[0]["d"]
    assert resume["session_id"] == "sess-1" and resume["seq"] == 7


# ---------- 全链路：私聊 ----------


def test_full_chain_owner_c2c_reply_sent(tmp_path):
    seen = []

    def handler(inbound):
        seen.append(inbound)
        return "收到：" + inbound.text

    _, door, transport, http = make_stack(
        tmp_path, handler, owners=(OWNER,)
    )
    handshake(door, transport)
    transport.feed(c2c_frame())
    door.process_one()

    assert len(seen) == 1
    inbound = seen[0]
    assert inbound.channel == "qq"
    assert inbound.source == "qq/c2c"
    assert inbound.type == "shier.message.received"
    assert inbound.chat_type == "c2c"
    assert inbound.sender_id == OWNER
    assert inbound.text == "你好，十二"
    assert inbound.platform_msg_id == "msg-1"
    assert inbound.time == "2026-12-04T10:00:00+08:00"

    sends = http.posts_to(f"/v2/users/{OWNER}/messages")
    assert len(sends) == 1
    assert sends[0]["json"]["content"] == "收到：你好，十二"
    assert sends[0]["json"]["msg_id"] == "msg-1"  # 被动回复带原消息 id
    assert sends[0]["headers"]["Authorization"] == "QQBot tok-123"


def test_full_chain_group_reply_sent(tmp_path):
    _, door, transport, http = make_stack(
        tmp_path, lambda inbound: "在的", owners=(OWNER,)
    )
    handshake(door, transport)
    transport.feed(group_frame())
    door.process_one()
    sends = http.posts_to(f"/v2/groups/{GROUP}/messages")
    assert len(sends) == 1
    assert sends[0]["json"]["content"] == "在的"
    assert sends[0]["json"]["msg_id"] == "gmsg-1"


# ---------- 白名单 / 配对 ----------


def test_stranger_gets_pairing_code_then_approved(tmp_path):
    calls = []

    def handler(inbound):
        calls.append(inbound)
        return "欢迎"

    store, door, transport, http = make_stack(tmp_path, handler)
    handshake(door, transport)

    transport.feed(c2c_frame(sender=STRANGER, msg_id="s-1"))
    door.process_one()
    assert calls == []  # 没进主服务
    sends = http.posts_to(f"/v2/users/{STRANGER}/messages")
    assert len(sends) == 1
    assert "123456" in sends[0]["json"]["content"]  # 回的是配对码
    assert store.pending()["123456"]["sender_id"] == STRANGER

    assert store.approve("123456") == ("qq", STRANGER)
    assert store.is_owner("qq", STRANGER)

    transport.feed(c2c_frame(text="是我", sender=STRANGER, msg_id="s-2", seq=3))
    door.process_one()
    assert len(calls) == 1 and calls[0].text == "是我"
    sends = http.posts_to(f"/v2/users/{STRANGER}/messages")
    assert sends[-1]["json"]["content"] == "欢迎"


def test_pairing_code_expires(tmp_path):
    now = [0.0]
    store = PairingStore(
        tmp_path / "pairing.json",
        code_factory=lambda: "654321",
        clock=lambda: now[0],
    )
    code = store.request_pairing("qq", STRANGER)
    assert code == "654321"
    # 同一人在有效期内重复请求，复用同一个码
    assert store.request_pairing("qq", STRANGER) == "654321"
    now[0] = PAIRING_CODE_TTL_SECONDS + 1
    assert store.approve("654321") is None
    assert not store.is_owner("qq", STRANGER)


def test_frame_result_codes(tmp_path):
    store = PairingStore(
        tmp_path / "pairing.json",
        code_factory=lambda: "111111",
        clock=lambda: 0.0,
    )
    frame = ChannelFrame(store, lambda inbound: "好")
    sent = []

    class FakeDoor:
        def send(self, outbound):
            sent.append(outbound)

    from channels.message import InboundMessage

    base = dict(
        id="e1",
        source="qq/c2c",
        type="shier.message.received",
        time="2026-12-04T10:00:00+08:00",
        channel="qq",
        chat_type="c2c",
        platform_msg_id="m1",
        raw={},
    )
    stranger_msg = InboundMessage(
        sender_id=STRANGER, target_id=STRANGER, text="hi", **base
    )
    assert frame.receive(FakeDoor(), stranger_msg) == RESULT_PAIRING
    store.add_owner("qq", OWNER)
    owner_msg = InboundMessage(
        sender_id=OWNER, target_id=OWNER, text="hi", **base
    )
    assert frame.receive(FakeDoor(), owner_msg) == RESULT_HANDLED
    assert sent[-1].text == "好"


# ---------- P0-1：超长单行代码块分条防死循环 ----------


def test_split_long_single_line_code_fence_no_infinite_loop():
    """```python\\n + 1500 个 'a'（无换行无中文句末标点）正常分条、围栏成对闭合且内容完整。"""
    payload = "a" * 1500
    text = f"```python\n{payload}\n```"
    parts = split_qq_message(text)
    assert len(parts) >= 2
    for part in parts:
        assert len(part) <= QQ_SPLIT_LIMIT_CHARS + 20
        assert part.count("```") == 2, f"围栏未成对闭合：{part[:80]}"
        assert part.startswith("```python\n")
        assert part.endswith("\n```")
    # 剥去各片外层围栏后拼回与原 payload 完全一致
    reconstructed = "".join(
        p[len("```python\n") : -len("\n```")] for p in parts
    )
    assert reconstructed == payload


def test_split_prefix_text_plus_long_single_line_json_fence():
    """开头普通文字 + 紧跟超长单行 ```json\\n{...} 不死循环且不丢内容。"""
    body = '{"k":"' + ("x" * 1400) + '"}'
    text = f"这是接口返回：\n```json\n{body}\n```"
    parts = split_qq_message(text)
    assert len(parts) >= 2
    for part in parts:
        assert len(part) <= QQ_SPLIT_LIMIT_CHARS + 20
        assert part.count("```") % 2 == 0
    combined_no_fences = "".join(
        line
        for p in parts
        for line in p.split("\n")
        if not line.strip().startswith("```")
    )
    assert "这是接口返回：" in combined_no_fences
    assert body in combined_no_fences


@pytest.mark.parametrize("limit", [12, 5, 1])
def test_split_tiny_limit_never_loops(limit):
    """极小 limit（含连围栏头都装不下）下绝不死循环或报错，且保留全部字符。"""
    text = "```python\n" + ("z" * 40) + "\n```"
    parts = split_qq_message(text, limit=limit)
    assert len(parts) >= 2
    assert "".join(parts).count("z") == 40


def test_split_malformed_fence_without_newline_never_loops():
    """极端异常输入：``` 后无换行直接超长字符，也不会增长或死循环。"""
    text = "```" + ("m" * 1500)
    parts = split_qq_message(text)
    assert len(parts) == 2
    assert "".join(parts) == text

