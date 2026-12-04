# channels/webhook/config.py（Webhook 门配置）
# 全部走环境变量，不写死：
#   SHIER_WEBHOOK_BIND        监听地址，默认 127.0.0.1（只听本机；
#                             要对外听必须自己改，并配好密钥）；
#   SHIER_WEBHOOK_PORT        监听端口，默认 8765；0 = 随机端口（测试）；
#   SHIER_WEBHOOK_CALLBACK_URL 回复往哪 POST（必填，没有就发不出去）；
#   SHIER_WEBHOOK_SECRET      共享密钥，收消息时校验请求头
#                             X-Shier-Secret；不配 = 不校验（只许本机用）。

import os
from dataclasses import dataclass


@dataclass
class WebhookConfig:
    bind: str = "127.0.0.1"
    port: int = 8765
    callback_url: str = ""
    secret: str = ""

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        return cls(
            bind=env.get("SHIER_WEBHOOK_BIND", "127.0.0.1").strip() or "127.0.0.1",
            port=int(env.get("SHIER_WEBHOOK_PORT", "8765") or 8765),
            callback_url=env.get("SHIER_WEBHOOK_CALLBACK_URL", "").strip(),
            secret=env.get("SHIER_WEBHOOK_SECRET", "").strip(),
        )
