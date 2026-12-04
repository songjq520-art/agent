# channels/qq/transport.py（WebSocket 传输层）
# 适配器只依赖这里的 Transport 接口（connect / send / recv / close），
# 不直接碰 websockets 库：真实环境用 WebSocketTransport，测试用
# MockTransport（channels/qq/mock_transport.py），全链路可以离线跑通。
# recv() 在连接断开时抛 TransportClosed，适配器据此走重连。

import json


class TransportClosed(Exception):
    """连接已断开（对端关闭 / 网络断 / mock 队列取空且已关闭）。"""


class Transport:
    """传输层接口：文本帧进出，JSON 编解码由适配器做。"""

    def connect(self, url):
        raise NotImplementedError

    def send(self, text):
        raise NotImplementedError

    def recv(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    # 便捷方法：JSON 帧
    def send_json(self, payload):
        self.send(json.dumps(payload, ensure_ascii=False))

    def recv_json(self):
        return json.loads(self.recv())


class WebSocketTransport(Transport):
    """真实传输：websockets 同步客户端（延迟导入，没装库时报错说清）。"""

    def __init__(self):
        self._ws = None

    def connect(self, url):
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise RuntimeError(
                "缺 websockets 库：请先 pip install -r requirements.txt"
            ) from exc
        self._ws = connect(url, max_size=8 * 1024 * 1024)

    def send(self, text):
        if self._ws is None:
            raise TransportClosed("尚未连接")
        self._ws.send(text)

    def recv(self):
        if self._ws is None:
            raise TransportClosed("尚未连接")
        try:
            return self._ws.recv()
        except Exception as exc:
            raise TransportClosed(str(exc)) from exc

    def close(self):
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None
