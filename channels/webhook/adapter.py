# channels/webhook/adapter.py（通用 Webhook 门：契约的第二个实现）
# 收：起一个本机 HTTP 服务（标准库 http.server，不加依赖），
# POST /webhook/inbound 进来的 JSON 翻成 InboundMessage 交门框；
# 发：把 OutboundMessage POST 到配置的回调地址。
# 这扇门没有“平台连接”要维护，所以断线重连对它不适用：
# start() 起服务、stop() 关服务、health() 报服务在不在即可——
# 这正是契约要的形状：平台差异关在门里，门框只认契约。

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from channels.contract import Door
from channels.message import InboundMessage

logger = logging.getLogger("channels.webhook")


class WebhookDoor(Door):
    name = "webhook"
    capabilities = {"text": True, "media": False}

    def __init__(self, config, http=None):
        super().__init__()
        self._config = config
        self._http = http  # None 时延迟导入 requests（发回调用）
        self._server = None
        self._thread = None

    # ---------- 收 ----------

    def handle_payload(self, data):
        """把一份 inbound JSON 翻成内部信封并交给门框。

        HTTP 层和这里分开：测试可以直接调这里，不必真起服务。
        字段缺失抛 ValueError，HTTP 层据此回 400。
        """
        sender = str(data.get("sender_id", "")).strip()
        text = str(data.get("text", "")).strip()
        if not sender or not text:
            raise ValueError("sender_id 和 text 必填")
        chat_type = data.get("chat_type", "c2c")
        target = str(data.get("target_id", "")).strip() or sender
        inbound = InboundMessage(
            id=uuid.uuid4().hex,
            source=f"webhook/{chat_type}",
            type="shier.message.received",
            time=data.get("timestamp")
            or datetime.now(timezone.utc).isoformat(),
            channel=self.name,
            chat_type=chat_type,
            sender_id=sender,
            target_id=target,
            text=text,
            platform_msg_id=str(data.get("msg_id", "")),
            raw=dict(data),
        )
        self._emit(inbound)
        return inbound

    def start(self):
        if self._server is not None:
            return
        door = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/webhook/inbound":
                    self._reply(404, {"error": "not found"})
                    return
                secret = door._config.secret
                if secret and self.headers.get("X-Shier-Secret") != secret:
                    self._reply(403, {"error": "bad secret"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    data = json.loads(self.rfile.read(length) or b"{}")
                    door.handle_payload(data)
                except (ValueError, json.JSONDecodeError) as exc:
                    self._reply(400, {"error": str(exc)})
                    return
                self._reply(200, {"ok": True})

            def _reply(self, code, payload):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # 关掉默认访问日志刷屏
                pass

        self._server = ThreadingHTTPServer(
            (self._config.bind, self._config.port), Handler
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="channel-webhook",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Webhook 门已启动：%s:%s", self._config.bind, self.server_port
        )

    @property
    def server_port(self):
        if self._server is None:
            return self._config.port
        return self._server.server_address[1]

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # ---------- 发 ----------

    def _requests(self):
        if self._http is None:
            import requests

            self._http = requests
        return self._http

    def send(self, outbound):
        if not self._config.callback_url:
            raise RuntimeError(
                "Webhook 门没配回调地址（SHIER_WEBHOOK_CALLBACK_URL），"
                "回复发不出去"
            )
        body = {
            "channel": self.name,
            "chat_type": outbound.chat_type,
            "target_id": outbound.target_id,
            "text": outbound.text,
            "reply_to_msg_id": outbound.reply_to_msg_id,
        }
        headers = {"Content-Type": "application/json"}
        if self._config.secret:
            headers["X-Shier-Secret"] = self._config.secret
        resp = self._requests().post(
            self._config.callback_url, json=body, headers=headers, timeout=15
        )
        if getattr(resp, "status_code", 200) >= 300:
            raise RuntimeError(
                f"Webhook 门发消息失败（{resp.status_code}）"
            )
        return resp

    # ---------- 健康 ----------

    def health(self):
        running = self._server is not None
        return {
            "door": self.name,
            "ok": running,
            "connected": running,
            "detail": "服务运行中" if running else "未启动",
        }
