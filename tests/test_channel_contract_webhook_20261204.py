# tests/test_channel_contract_webhook_20261204.py（万能契约 + Webhook 门）
# 2026-12-04：证明万能适配器契约（channels/contract.py）与平台无关：
#   - QQ 门和 Webhook 门都按同一份契约实现；
#   - 同一条测试消息（同发送者、同正文）从两扇门进来，走同一个
#     门框 + 同一个 handler，两边都能把回复送回各自的门外；
#   - Webhook 门真实 HTTP 往返（含密钥校验）走一遍。
# 全部离线：QQ 用 MockTransport + FakeHTTP，Webhook 回调用 FakeHTTP，
# HTTP 往返只连 127.0.0.1 随机端口。

import json
import urllib.request

import pytest

from channels.contract import Door
from channels.frame import ChannelFrame
from channels.pairing import PairingStore
from channels.qq.adapter import QQDoor
from channels.qq.config import TOKEN_URL, QQConfig
from channels.qq.mock_transport import MockTransport
from channels.webhook.adapter import WebhookDoor
from channels.webhook.config import WebhookConfig

OWNER_ID = "OWNER-1"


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


def make_frame(tmp_path, handler):
    store = PairingStore(tmp_path / "pairing.json", clock=lambda: 0.0)
    store.add_owner("qq", OWNER_ID)
    store.add_owner("webhook", OWNER_ID)
    return ChannelFrame(store, handler), store


def make_qq_door(frame):
    transport = MockTransport()
    http = FakeHTTP()
    door = QQDoor(
        QQConfig(app_id="app-1", app_secret="sec-1"),
        http=http,
        transport_factory=lambda: transport,
        clock=lambda: 0.0,
    )
    frame.attach(door)
    return door, transport, http


def qq_handshake(door, transport):
    transport.feed({"op": 10, "d": {"heartbeat_interval": 45000}})
    door.connect()
    door.process_one()
    transport.feed({"op": 0, "s": 0, "t": "READY", "d": {"session_id": "s1"}})
    door.process_one()


def make_webhook_door(frame, **cfg_kwargs):
    http = FakeHTTP()
    config = WebhookConfig(
        callback_url="http://callback.local/reply", **cfg_kwargs
    )
    door = WebhookDoor(config, http=http)
    frame.attach(door)
    return door, http


# ---------- 契约符合性 ----------


def test_both_doors_satisfy_contract(tmp_path):
    frame, _ = make_frame(tmp_path, lambda inbound: "好")
    qq, _, _ = make_qq_door(frame)
    wh, _ = make_webhook_door(frame)
    for door in (qq, wh):
        assert isinstance(door, Door)
        for method in ("start", "stop", "send", "health"):
            assert callable(getattr(door, method))
        assert door.capabilities["text"] is True
        assert "media" in door.capabilities
        health = door.health()
        assert health["door"] == door.name and "ok" in health


def test_qq_health_after_handshake(tmp_path):
    frame, _ = make_frame(tmp_path, lambda inbound: "好")
    qq, transport, _ = make_qq_door(frame)
    assert qq.health()["ok"] is False
    qq_handshake(qq, transport)
    health = qq.health()
    assert health["ok"] is True and health["session"] is True


# ---------- 同一条消息走两扇门 ----------


def test_same_message_flows_through_both_doors(tmp_path):
    seen = []

    def handler(inbound):
        seen.append(inbound)
        return "回复：" + inbound.text

    frame, _ = make_frame(tmp_path, handler)
    qq, transport, qq_http = make_qq_door(frame)
    wh, wh_http = make_webhook_door(frame)

    # 从 QQ 门进
    qq_handshake(qq, transport)
    transport.feed({
        "op": 0, "s": 1, "t": "C2C_MESSAGE_CREATE",
        "d": {
            "id": "q-1", "content": "助手，报个数",
            "timestamp": "2026-12-04T10:00:00+08:00",
            "author": {"user_openid": OWNER_ID},
        },
    })
    qq.process_one()

    # 从 Webhook 门进（同一发送者、同一正文）
    wh.handle_payload({
        "sender_id": OWNER_ID,
        "text": "助手，报个数",
        "chat_type": "c2c",
        "msg_id": "w-1",
        "timestamp": "2026-12-04T10:00:00+08:00",
    })

    # 两边都进了同一个 handler，信封核心字段一致（只差 channel/source）
    assert len(seen) == 2
    assert {m.channel for m in seen} == {"qq", "webhook"}
    for m in seen:
        assert m.text == "助手，报个数"
        assert m.sender_id == OWNER_ID
        assert m.type == "shier.message.received"

    # 回复分别从各自的门送出去了
    qq_sends = qq_http.posts_to(f"/v2/users/{OWNER_ID}/messages")
    assert len(qq_sends) == 1
    assert qq_sends[0]["json"]["content"] == "回复：助手，报个数"
    assert qq_sends[0]["json"]["msg_id"] == "q-1"

    wh_sends = wh_http.posts_to("callback.local/reply")
    assert len(wh_sends) == 1
    assert wh_sends[0]["json"]["text"] == "回复：助手，报个数"
    assert wh_sends[0]["json"]["reply_to_msg_id"] == "w-1"


# ---------- Webhook 门本身 ----------


def test_webhook_stranger_pairing_and_hook(tmp_path):
    calls = []
    frame, store = make_frame(tmp_path, lambda inbound: calls.append(inbound))
    wh, wh_http = make_webhook_door(frame)

    approved = []
    wh.on_pairing_approved = lambda sender_id: approved.append(sender_id)

    wh.handle_payload({"sender_id": "NEW-1", "text": "你好", "msg_id": "w-9"})
    assert calls == []  # 名单外，没进 handler
    sends = wh_http.posts_to("callback.local/reply")
    assert len(sends) == 1 and "配对码" in sends[0]["json"]["text"]

    code = next(iter(store.pending()))
    assert frame.approve_pairing(code) == ("webhook", "NEW-1")
    assert approved == ["NEW-1"]  # 批准钩子被回调了
    assert store.is_owner("webhook", "NEW-1")


def test_webhook_http_roundtrip_and_secret(tmp_path):
    seen = []

    def handler(inbound):
        seen.append(inbound)
        return "收到"

    frame, _ = make_frame(tmp_path, handler)
    wh, wh_http = make_webhook_door(frame, port=0, secret="s3cret")
    wh.start()
    try:
        url = f"http://127.0.0.1:{wh.server_port}/webhook/inbound"
        body = json.dumps({
            "sender_id": OWNER_ID, "text": "在吗", "msg_id": "w-100",
        }).encode("utf-8")

        def post(headers):
            req = urllib.request.Request(
                url, data=body, method="POST",
                headers={"Content-Type": "application/json", **headers},
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        assert post({"X-Shier-Secret": "wrong"}) == 403
        assert seen == []
        assert post({"X-Shier-Secret": "s3cret"}) == 200
        assert len(seen) == 1 and seen[0].text == "在吗"
        sends = wh_http.posts_to("callback.local/reply")
        assert len(sends) == 1 and sends[0]["json"]["text"] == "收到"
        assert wh.health()["ok"] is True
    finally:
        wh.stop()
    assert wh.health()["ok"] is False


def test_webhook_bad_payload_rejected(tmp_path):
    frame, _ = make_frame(tmp_path, lambda inbound: "好")
    wh, _ = make_webhook_door(frame)
    with pytest.raises(ValueError):
        wh.handle_payload({"sender_id": "", "text": "hi"})
    with pytest.raises(ValueError):
        wh.handle_payload({"sender_id": "X", "text": ""})
