# tests/test_channel_qq_botpy_loopback_20261206.py（botpy 真实传输层回环测试）
# 2026-12-06 A+B 第 4 包（B 包）：不用 mock 糊弄传输层——用真
# qq-botpy-sdk 的 Client + BotWebSocket，连一个 localhost 假 QQ
# 网关（websockets 库起的 WS 服务器；仓库没装 aiohttp，websockets
# 已是钉死依赖，协议层等价），只把 SDK 拿 token / 登录 / 网关地址
# 的三处 REST 步骤 monkeypatch 到假数据，WS 协议全程真跑。
# 验证：
#   1. 收到 Hello 后 SDK 发 Identify（intents/token 对）；
#   2. 假网关不下发任何业务帧时，心跳仍按 Hello 的 interval 准时到；
#   3. 假网关传输层硬断后 SDK 重连并发出 Resume（原 session_id + seq）；
#   4. 一直不回心跳 ACK 时 SDK 能检测到 ACK 超时（探针断言）；
#   5. 门级监督：网关干净 close / ACK 超时这两种 SDK 2.4.0 内部
#      重连兜不住的断法（回环实测，见 botpy_door._run_loop 注释），
#      BotpyDoor 重建 Client + 落盘 session 后 Resume 回来。
# 全程离线、假凭据（字面量 fake-*），不连真网关。

import asyncio
import json
import time

import pytest
import websockets.asyncio.server

HEARTBEAT_INTERVAL_MS = 100
SESSION_ID = "sess-loopback-42"


@pytest.fixture(autouse=True)
def _scrub_proxy_env(monkeypatch):
    # 本机（CI 沙箱）环境里有出口代理变量，httpx 构造 AsyncClient 时
    # 解析 no_proxy 的 [::1] 条目会抛 InvalidURL，与 SDK 无关；
    # 回环全在 localhost，代理变量一律摘掉（生产笔记本无此变量）。
    for name in (
        "http_proxy", "https_proxy", "all_proxy",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "no_proxy", "NO_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)


class FakeGateway:
    def __init__(self, ack=True, drop_after_first_heartbeat=False,
                 drop_mode="abort"):
        self.ack = ack
        self.drop_after_first_heartbeat = drop_after_first_heartbeat
        self.drop_mode = drop_mode
        self.frames = []  # (conn_idx, frame_dict, monotonic_ts)
        self.connections = 0
        self._dropped = False
        self._server = None
        self.port = None

    async def start(self):
        self._server = await websockets.asyncio.server.serve(
            self._handle, "127.0.0.1", 0
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}/gateway"

    def frames_of(self, op, conn=None):
        return [
            (f, ts) for (idx, f, ts) in self.frames
            if f.get("op") == op and (conn is None or idx == conn)
        ]

    async def _handle(self, ws):
        idx = self.connections
        self.connections += 1
        await ws.send(json.dumps(
            {"op": 10, "d": {"heartbeat_interval": HEARTBEAT_INTERVAL_MS}}
        ))
        try:
            async for raw in ws:
                frame = json.loads(raw)
                self.frames.append((idx, frame, time.monotonic()))
                op = frame.get("op")
                if op == 2:  # Identify → READY
                    await ws.send(json.dumps({
                        "op": 0, "s": 1, "t": "READY",
                        "d": {
                            "version": 1,
                            "session_id": SESSION_ID,
                            "user": {"id": "12345", "username": "fakebot"},
                            "shard": [0, 1],
                        },
                    }))
                elif op == 6:  # Resume → RESUMED
                    await ws.send(json.dumps(
                        {"op": 0, "s": 2, "t": "RESUMED", "d": {}}
                    ))
                elif op == 1:  # Heartbeat
                    if self.ack:
                        await ws.send(json.dumps({"op": 11}))
                    if (
                        self.drop_after_first_heartbeat
                        and idx == 0
                        and not self._dropped
                    ):
                        self._dropped = True
                        if self.drop_mode == "clean":
                            await ws.close(
                                code=1011, reason="gateway boom"
                            )
                        else:
                            # 传输层硬断（不发 close 帧）：真实世界
                            # 网关崩溃/网络断开就是这个形态。
                            ws.transport.abort()
                        return
        except websockets.ConnectionClosed:
            pass


def _make_client(monkeypatch, gateway):
    import botpy
    from botpy.flags import Intents
    from botpy.robot import Token

    async def fake_check_token(self):
        self.access_token = "fake-token"

    async def fake_get_access_token(self, force_refresh=False):
        return "fake-token"

    monkeypatch.setattr(Token, "check_token", fake_check_token)
    monkeypatch.setattr(Token, "get_access_token", fake_get_access_token)
    monkeypatch.setattr(
        Token, "start_background_refresh", lambda self: None
    )

    client = botpy.Client(
        intents=Intents(public_messages=True),
        bot_log=False,
        ext_handlers=False,
    )

    async def fake_login(token):
        return {"id": "12345", "username": "fakebot", "avatar": ""}

    async def fake_ws_url():
        return {
            "url": gateway.url,
            "shards": 1,
            "session_start_limit": {"max_concurrency": 1, "remaining": 99},
        }

    client.http.login = fake_login
    client.api.get_ws_url = fake_ws_url
    client._schedule_media_image_sync = lambda: None
    return client


async def _wait_until(predicate, timeout=20.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return predicate()


def _client_run(client):
    # 简易 async 上下文：手动驱动（不用 pytest-asyncio，仓库没装）。
    class _Ctx:
        async def __aenter__(self):
            self.task = asyncio.ensure_future(
                client.start("fake-app", "fake-secret")
            )
            return self.task

        async def __aexit__(self, *exc):
            try:
                await asyncio.wait_for(client.close(), timeout=5)
            except Exception:
                pass
            self.task.cancel()
            try:
                await self.task
            except BaseException:
                pass
            return False

    return _Ctx()


def test_loopback_identify_and_heartbeat(monkeypatch):
    async def scenario():
        gateway = await FakeGateway(ack=True).start()
        try:
            client = _make_client(monkeypatch, gateway)
            async with _client_run(client):
                ok = await _wait_until(
                    lambda: len(gateway.frames_of(2)) >= 1, timeout=10
                )
                assert ok, "SDK 没在 Hello 后发 Identify"
                identify = gateway.frames_of(2)[0][0]
                assert identify["d"]["intents"] == 1 << 25
                assert identify["d"]["token"] == "QQBot fake-token"

                # 网关不下发任何业务帧，心跳应按 100ms 间隔准时来。
                ok = await _wait_until(
                    lambda: len(gateway.frames_of(1)) >= 3, timeout=10
                )
                assert ok, "心跳没按 Hello 的 interval 到达假网关"
                times = [ts for _, ts in gateway.frames_of(1)[:3]]
                gaps = [b - a for a, b in zip(times, times[1:])]
                assert all(g < 1.0 for g in gaps), f"心跳间隔异常：{gaps}"
        finally:
            await gateway.stop()

    asyncio.run(scenario())


def test_loopback_resume_after_gateway_drop(monkeypatch):
    async def scenario():
        gateway = await FakeGateway(
            ack=True, drop_after_first_heartbeat=True
        ).start()
        try:
            client = _make_client(monkeypatch, gateway)
            async with _client_run(client):
                ok = await _wait_until(
                    lambda: len(gateway.frames_of(6)) >= 1, timeout=25
                )
                assert ok, "网关断连后 SDK 没发出 Resume"
                resume, _ = gateway.frames_of(6)[0]
                assert resume["d"]["session_id"] == SESSION_ID
                assert resume["d"]["seq"] == 1
                assert gateway.connections >= 2
        finally:
            await gateway.stop()

    asyncio.run(scenario())


def test_loopback_no_ack_triggers_reconnect(monkeypatch):
    # SDK 层面只断言「检测到了 ACK 超时」：回环实测 qq-botpy-sdk
    # 2.4.0 在 ACK 超时路径上有竞态（心跳任务排的重连要睡 1 秒，
    # 接收循环先退出、multi_run 见队列空就收工，Client 自关）——
    # 这一层的重连由 BotpyDoor 的监督循环兜底，见下面两个门级
    # 测试。这里用带探针的 Client 数它有没有走 _close_for_reconnect。
    import botpy.gateway

    closed_for_reconnect = []

    orig = botpy.gateway.BotWebSocket._close_for_reconnect

    async def spy(self, reason, can_resume):
        closed_for_reconnect.append(reason)
        return await orig(self, reason, can_resume)

    monkeypatch.setattr(
        botpy.gateway.BotWebSocket, "_close_for_reconnect", spy
    )

    async def scenario():
        gateway = await FakeGateway(ack=False).start()
        try:
            client = _make_client(monkeypatch, gateway)
            async with _client_run(client):
                ok = await _wait_until(
                    lambda: len(closed_for_reconnect) >= 1, timeout=15
                )
                assert ok, "不回 ACK 时 SDK 没有检测到心跳 ACK 超时"
                assert "ACK" in closed_for_reconnect[0]
        finally:
            await gateway.stop()

    asyncio.run(scenario())


# ---------- 门级监督：SDK 兜不住的两种断法，BotpyDoor 兜住 ----------


def _make_door(monkeypatch, gateway, tmp_path):
    """真 BotpyDoor + 真 SDK Client，只 patch 掉 REST 三步。"""
    import botpy
    from botpy.flags import Intents
    from botpy.robot import Token
    from botpy.storage import JsonFileKVStore, KVSessionStore

    from channels.qq.botpy_door import BotpyDoor
    from channels.qq.config import QQConfig

    async def fake_check_token(self):
        self.access_token = "fake-token"

    async def fake_get_access_token(self, force_refresh=False):
        return "fake-token"

    monkeypatch.setattr(Token, "check_token", fake_check_token)
    monkeypatch.setattr(Token, "get_access_token", fake_get_access_token)
    monkeypatch.setattr(
        Token, "start_background_refresh", lambda self: None
    )

    session_dir = tmp_path / "botpy-session"

    def factory(door):
        class _Client(botpy.Client):
            async def on_message(self, message):
                door._enqueue_sdk_message(message)

            async def on_ready(self):
                door._note_ready()

            async def on_resumed(self):
                door._note_ready()

        client = _Client(
            intents=Intents(public_messages=True),
            bot_log=False,
            ext_handlers=False,
            session_store=KVSessionStore(
                JsonFileKVStore(str(session_dir))
            ),
        )

        async def fake_login(token):
            return {"id": "12345", "username": "fakebot", "avatar": ""}

        async def fake_ws_url():
            return {
                "url": gateway.url,
                "shards": 1,
                "session_start_limit": {
                    "max_concurrency": 1, "remaining": 99,
                },
            }

        client.http.login = fake_login
        client.api.get_ws_url = fake_ws_url
        client._schedule_media_image_sync = lambda: None
        return client

    return BotpyDoor(
        QQConfig(app_id="fake-app", app_secret="fake-secret"),
        session_dir=session_dir,
        client_factory=factory,
    )


def _wait_for(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


class ThreadedGateway:
    """把 FakeGateway 放进自己的线程/事件循环里跑（门级测试用：
    门有自己的循环线程，主线程只负责断言和等待）。"""

    def __init__(self, gateway):
        self.gateway = gateway
        self._loop = None
        self._thread = None

    def start(self):
        import threading

        ready = threading.Event()

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(self.gateway.start())
            ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(
            target=run, name="fake-gateway", daemon=True
        )
        self._thread.start()
        assert ready.wait(timeout=5)
        return self.gateway

    def stop(self):
        if self._loop is not None:
            fut = asyncio.run_coroutine_threadsafe(
                self.gateway.stop(), self._loop
            )
            try:
                fut.result(timeout=5)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)


def test_door_recovers_from_clean_close_with_resume(monkeypatch, tmp_path):
    # 网关干净地发 close 帧：SDK 2.4.0 的接收循环直接 break、
    # 不重连（回环实测），靠门的监督循环重建 Client + 落盘
    # session Resume 兜回来。
    tg = ThreadedGateway(FakeGateway(
        ack=True, drop_after_first_heartbeat=True, drop_mode="clean"
    ))
    gateway = tg.start()
    door = _make_door(monkeypatch, gateway, tmp_path)
    door.start()
    try:
        ok = _wait_for(lambda: len(gateway.frames_of(6)) >= 1)
        assert ok, "门监督重建后没发出 Resume（干净 close 兜底失败）"
        resume, _ = gateway.frames_of(6)[0]
        assert resume["d"]["session_id"] == SESSION_ID
        assert resume["d"]["seq"] == 1
        assert _wait_for(lambda: door.health()["session"] is True)
    finally:
        door.stop()
        tg.stop()


def test_door_recovers_from_ack_timeout_with_resume(monkeypatch, tmp_path):
    # 网关永不回 ACK：SDK 检测到超时但内部重连竞态丢单（回环
    # 实测），靠门的监督循环重建 Client + 落盘 session Resume。
    tg = ThreadedGateway(FakeGateway(ack=False))
    gateway = tg.start()
    door = _make_door(monkeypatch, gateway, tmp_path)
    door.start()
    try:
        ok = _wait_for(lambda: len(gateway.frames_of(6)) >= 1)
        assert ok, "门监督重建后没发出 Resume（ACK 超时兜底失败）"
        resume, _ = gateway.frames_of(6)[0]
        assert resume["d"]["session_id"] == SESSION_ID
    finally:
        door.stop()
        tg.stop()
