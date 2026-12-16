# channels/qq/config.py（QQ 门配置）
# 凭据来源（按优先级）：
#   1. 环境变量 SHIER_QQ_APP_ID / SHIER_QQ_APP_SECRET；
#   2. 本地 JSON 配置文件（环境变量 SHIER_QQ_CONFIG 指路径，
#      文件内容 {"app_id": "...", "app_secret": "..."}），
#      这个文件放数据目录、不进 git。
# 代码里不出现任何真实凭据；缺凭据时 require_credentials() 明确报错，
# 不许悄悄连错号。SHIER_QQ_SANDBOX=1 时走沙箱环境（联调用）。

import json
import os
from dataclasses import dataclass
from pathlib import Path

API_BASE = "https://api.sgroup.qq.com"
API_BASE_SANDBOX = "https://sandbox.api.sgroup.qq.com"
TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"


@dataclass
class QQConfig:
    app_id: str = ""
    app_secret: str = ""
    sandbox: bool = False

    @property
    def api_base(self):
        return API_BASE_SANDBOX if self.sandbox else API_BASE

    def require_credentials(self):
        if not self.app_id or not self.app_secret:
            raise RuntimeError(
                "QQ 门缺凭据：请设置环境变量 SHIER_QQ_APP_ID / "
                "SHIER_QQ_APP_SECRET，或用 SHIER_QQ_CONFIG 指向本地配置文件。"
            )

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        app_id = env.get("SHIER_QQ_APP_ID", "").strip()
        app_secret = env.get("SHIER_QQ_APP_SECRET", "").strip()
        config_path = env.get("SHIER_QQ_CONFIG", "").strip()
        if config_path and (not app_id or not app_secret):
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
            app_id = app_id or str(data.get("app_id", "")).strip()
            app_secret = app_secret or str(data.get("app_secret", "")).strip()
        sandbox = env.get("SHIER_QQ_SANDBOX", "").strip() in ("1", "true", "yes")
        return cls(app_id=app_id, app_secret=app_secret, sandbox=sandbox)
