# channels/qq/mock_transport.py（离线测试用传输层）
# 把“服务器会发来的帧”预先排队喂进来，把“客户端发出去的帧”记下来，
# 测试就能离线验完整条 QQ 网关协议链（Hello → Identify → 心跳 →
# Dispatch → 断线 Resume），不连真号、不花一分钱。
# 队列取空时 recv() 抛 TransportClosed，模拟连接结束。

import json
from collections import deque

from channels.qq.transport import Transport, TransportClosed


class MockTransport(Transport):
    def __init__(self, incoming=()):
        self.incoming = deque(incoming)  # 待收的帧（dict 或 str）
        self.sent = []                   # 已发出的帧（dict，已解码）
        self.connected_url = None
        self.closed = False

    def connect(self, url):
        self.connected_url = url
        self.closed = False

    def feed(self, payload):
        """再往待收队列里塞一帧（dict 或 str）。"""
        self.incoming.append(payload)

    def send(self, text):
        if self.closed:
            raise TransportClosed("mock 连接已关闭")
        self.sent.append(json.loads(text))

    def recv(self):
        if not self.incoming:
            raise TransportClosed("mock 队列已空")
        item = self.incoming.popleft()
        return item if isinstance(item, str) else json.dumps(item)

    def close(self):
        self.closed = True

    # 测试便捷读法
    def sent_ops(self):
        return [frame.get("op") for frame in self.sent]
