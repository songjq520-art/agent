# tests/test_channel_server_wiring_20261204.py（渠道层接进真服务）
# 2026-12-04 第二轮：验 web/server.py 的 start_channels 接线——
# 渠道层（万能接口）挂进真服务后，三种情形都不能把服务带歪：
#   1. 总开关关（缺省）：不组装渠道层，/api/status 里没有
#      channels 键，行为和没有渠道层时一模一样；
#   2. 总开关开但没配凭据：服务照常启动，每扇门在 status 的
#      channels 里标 not_configured，缺席不报错；
#   3. 总开关开且配了（mock）凭据：QQ 门真连上（mock 网关）、
#      Webhook 门真起来，一条消息经门框走 ChatState.ask 那条
#      现成通路、回复从 QQ 门送回去。
#   4. 只配 Webhook、QQ 缺席的混合情形：QQ 占位、Webhook 真门。
# 全部离线：QQ 用 MockTransport + FakeHTTP，服务只听 127.0.0.1
# 随机端口，ChatState.ask 在全链路那条里打桩记录（只验接线，
# run_question 本身由别处测）。

import http.client
import json
import threading
import time

from config import BudgetTracker
from channels.qq.config import TOKEN_URL
from channels.qq.mock_transport import MockTransport
from web.server import ServerConfig, create_server, start_channels

OWNER_ID = "OWNER-1"


class FakeResp:
    def __init__(self, data, status_code=200):
        self._data = data
        self.status_code = status_code
        self.content = b"x"

    def json(self):
        return self._data


class FakeHTTP:
    """QQ 门要的假 HTTP：拿 token、问网关、发消息都记下来。"""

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


def _make_server(tmp_path):
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    config = ServerConfig(host="127.0.0.1", port=0)
    server, state = create_server(config=config, budget_tracker=tracker)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1], state


def _get_status(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/api/status")
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8"))
    conn.close()
    return resp.status, data


def _wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


# ---------- 情形 1：总开关关 ----------


def test_channels_off_by_default(tmp_path):
    server, port, state = _make_server(tmp_path)
    try:
        for env in ({}, {"SHIER_CHANNELS_ENABLED": "0"},
                    {"SHIER_CHANNELS_ENABLED": "off"}):
            assert start_channels(state, environ=env) is None
            assert state.channel_service is None
            assert "channels" not in state.status()
        status, data = _get_status(port)
        assert status == 200
        assert "channels" not in data  # 线上返回和以前一模一样
        assert data["memory_enabled"] is False
    finally:
        server.shutdown()
        server.server_close()


# ---------- 情形 2：开但无凭据 ----------


def test_channels_on_without_credentials_marks_not_configured(tmp_path):
    server, port, state = _make_server(tmp_path)
    service = None
    try:
        service = start_channels(
            state,
            environ={"SHIER_CHANNELS_ENABLED": "1"},
            pairing_path=tmp_path / "pairing.json",
        )
        assert service is not None
        assert state.channel_service is service

        health = service.health()
        assert set(health) == {"qq", "webhook"}
        for name in ("qq", "webhook"):
            assert health[name]["status"] == "not_configured"
            assert health[name]["configured"] is False
            assert health[name]["ok"] is False

        # 状态接口里如实标注（页面/体检看的就是这份）
        status, data = _get_status(port)
        assert status == 200
        assert data["channels"]["qq"]["status"] == "not_configured"
        assert data["channels"]["webhook"]["status"] == "not_configured"
    finally:
        if service is not None:
            service.stop()  # 占位门 stop 是空操作，不许抛
        server.shutdown()
        server.server_close()


# ---------- 情形 3：开且 mock 凭据，全链路 ----------


def test_channels_on_with_mock_credentials_full_chain(tmp_path, monkeypatch):
    server, port, state = _make_server(tmp_path)
    service = None
    try:
        asked = []

        def fake_ask(text):
            asked.append(text)
            return {"reply": "接线回复", "mode": "real"}

        monkeypatch.setattr(state, "ask", fake_ask)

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
            "SHIER_WEBHOOK_CALLBACK_URL": "http://callback.local/reply",
            "SHIER_WEBHOOK_PORT": "0",
        }
        service = start_channels(
            state,
            environ=env,
            pairing_path=tmp_path / "pairing.json",
            qq_http=http,
            qq_transport_factory=lambda: transport,
        )
        assert service is not None

        # QQ 是真门：mock 网关握手后会话建立；Webhook 是真门：服务已起
        assert _wait_for(lambda: service.health()["qq"].get("session") is True)
        webhook_health = service.health()["webhook"]
        assert "status" not in webhook_health  # 不是占位门
        assert webhook_health["ok"] is True

        # 用户 的 QQ 号预置进名单，发一条私聊进来
        service.pairing.add_owner("qq", OWNER_ID)
        transport.feed({
            "op": 0, "s": 1, "t": "C2C_MESSAGE_CREATE",
            "d": {
                "id": "q-1", "content": "在吗",
                "timestamp": "2026-12-04T10:00:00+08:00",
                "author": {"user_openid": OWNER_ID},
            },
        })

        # 回复经 ChatState.ask 那条路拿回来、从 QQ 门送出去
        sends = lambda: http.posts_to(f"/v2/users/{OWNER_ID}/messages")
        assert _wait_for(lambda: len(sends()) == 1)
        assert asked == ["在吗"]
        assert sends()[0]["json"]["content"] == "接线回复"
        assert sends()[0]["json"]["msg_id"] == "q-1"

        # 状态接口里 QQ 门是健康的真门
        status, data = _get_status(port)
        assert status == 200
        assert data["channels"]["qq"]["ok"] is True
    finally:
        if service is not None:
            service.stop()
        server.shutdown()
        server.server_close()


# ---------- 情形 4：只配 Webhook ----------


def test_channels_on_webhook_only_qq_not_configured(tmp_path):
    server, port, state = _make_server(tmp_path)
    service = None
    try:
        env = {
            "SHIER_CHANNELS_ENABLED": "1",
            "SHIER_WEBHOOK_CALLBACK_URL": "http://callback.local/reply",
            "SHIER_WEBHOOK_PORT": "0",
        }
        service = start_channels(
            state, environ=env, pairing_path=tmp_path / "pairing.json"
        )
        assert service is not None
        health = service.health()
        assert health["qq"]["status"] == "not_configured"
        assert "status" not in health["webhook"]
        assert health["webhook"]["ok"] is True  # 真门已启动
    finally:
        if service is not None:
            service.stop()
        server.shutdown()
        server.server_close()
