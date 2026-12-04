# channels/pairing.py（白名单 / 配对）
# 作用：渠道层只认 BOOS 本人。每个渠道维护一份“已批准名单”
# （平台 id 列表）；名单外的人发消息，不进主服务，只给他回一个
# 配对码——BOOS 在管理侧批准这个码，那个 id 才进名单。
# 原理：名单和待批准的配对码都存在一个本地 JSON 文件里
# （路径由调用方给，默认 data/channels/pairing.json，不进 git）；
# 每次变更都整文件原子写（先写临时文件再改名），进程重启不丢。
# 安全：文件里只有平台 openid 和配对码，没有任何密钥。

import json
import secrets
import time
from pathlib import Path

# PAIRING_CODE_TTL_SECONDS（配对码有效期）：过期的码批准不了，
# 重新发消息会再给一个新码。
PAIRING_CODE_TTL_SECONDS = 30 * 60


class PairingStore:
    """白名单 + 待批准配对码的存储。

    code_factory / clock 可注入，方便测试（生产用随机码和真实时间）。
    """

    def __init__(self, path, code_factory=None, clock=None):
        self._path = Path(path)
        self._code_factory = code_factory or (
            lambda: f"{secrets.randbelow(1_000_000):06d}"
        )
        self._clock = clock or time.time
        self._data = {"owners": {}, "pending": {}}
        self._load()

    # ---------- 内部：落盘 ----------

    def _load(self):
        if self._path.exists():
            with open(self._path, encoding="utf-8") as f:
                loaded = json.load(f)
            self._data = {
                "owners": dict(loaded.get("owners", {})),
                "pending": dict(loaded.get("pending", {})),
            }

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        tmp.replace(self._path)

    # ---------- 名单 ----------

    def is_owner(self, channel, sender_id):
        """这个 id 在这个渠道的已批准名单里吗？"""
        return sender_id in self._data["owners"].get(channel, [])

    def add_owner(self, channel, sender_id):
        """直接把 id 加进名单（管理侧手动批准 / 预置 BOOS 时用）。"""
        owners = self._data["owners"].setdefault(channel, [])
        if sender_id not in owners:
            owners.append(sender_id)
            self._save()

    def owners(self, channel):
        return list(self._data["owners"].get(channel, []))

    # ---------- 配对 ----------

    def request_pairing(self, channel, sender_id):
        """给一个名单外 id 发配对码；已有未过期的码就复用那个码。"""
        now = self._clock()
        for code, req in self._data["pending"].items():
            if (
                req["channel"] == channel
                and req["sender_id"] == sender_id
                and now - req["created_at"] <= PAIRING_CODE_TTL_SECONDS
            ):
                return code
        code = self._code_factory()
        self._data["pending"][code] = {
            "channel": channel,
            "sender_id": sender_id,
            "created_at": now,
        }
        self._save()
        return code

    def approve(self, code):
        """批准一个配对码：对应 id 进名单，码作废。

        返回 (channel, sender_id)；码不存在或已过期返回 None。
        """
        req = self._data["pending"].get(code)
        if req is None:
            return None
        if self._clock() - req["created_at"] > PAIRING_CODE_TTL_SECONDS:
            del self._data["pending"][code]
            self._save()
            return None
        del self._data["pending"][code]
        self.add_owner(req["channel"], req["sender_id"])
        return req["channel"], req["sender_id"]

    def pending(self):
        """所有待批准的配对请求（管理侧查看用）。"""
        return dict(self._data["pending"])
