# channels/service.py（渠道层装配点）
# 作用：把门框和各扇门装起来。装配只认万能适配器契约
# （channels/contract.py）：门用 frame.attach() 挂上门框，
# 启停走 door.start() / door.stop()，加新平台时这里只多一行。
# handler（问主服务一句话）由常驻服务在启动时做出来传进来：
# run_question 需要一整套上下文（预算、历史、记忆库），渠道层
# 不自己碰，免得和 web/server.py 各起一套（见 build_handler）。
#
# 真服务接线口径（2026-12-04 第二轮）：
#   - 总开关 SHIER_CHANNELS_ENABLED（缺省关）：关着时真服务根本
#     不组装渠道层，行为和没有渠道层时一模一样（见
#     web/server.py 的 start_channels）；
#   - 开关开了才按环境组装门（build_doors）：配齐凭据的是真门；
#     缺凭据的门不硬启、不报错，用 NotConfiguredDoor 占位——
#     start/stop 是空操作，health() 如实报 not_configured，
#     状态页上一眼能看出“这扇门还没配”，服务照常跑。

import logging
import os
from pathlib import Path

from channels.contract import Door
from channels.frame import ChannelFrame
from channels.pairing import PairingStore
from channels.qq.adapter import QQDoor
from channels.qq.config import QQConfig
from channels.webhook.adapter import WebhookDoor
from channels.webhook.config import WebhookConfig

logger = logging.getLogger("channels.service")

DEFAULT_PAIRING_PATH = Path("data/channels/pairing.json")

# 总开关认这些值（不分大小写）；没设或别的值一律算关。
_CHANNELS_ON_VALUES = ("1", "true", "yes", "on")


def channels_enabled(environ=None):
    """渠道层总开关开没开：环境变量 SHIER_CHANNELS_ENABLED，缺省关。"""
    env = os.environ if environ is None else environ
    return env.get("SHIER_CHANNELS_ENABLED", "").strip().lower() in (
        _CHANNELS_ON_VALUES
    )


class NotConfiguredDoor(Door):
    """缺席的门：凭据没配齐时占位用。

    它按契约实现（start/stop/send/health 都有），但不连任何平台：
    start/stop 是空操作，send 直接报错（门框不会往一扇没启动的门
    发消息，真发了也是配置出问题、应该当场暴露），health() 返回
    {"configured": False, "status": "not_configured", ...}，
    让状态页和体检能如实标注，而不是让整层装不上、服务起不来。
    """

    capabilities = {"text": False, "media": False}

    def __init__(self, name, detail):
        super().__init__()
        self.name = name
        self._detail = detail

    def start(self):
        return None

    def stop(self):
        return None

    def send(self, outbound):
        raise RuntimeError(f"{self.name} 门未配置，无法发消息：{self._detail}")

    def health(self):
        return {
            "door": self.name,
            "ok": False,
            "configured": False,
            "status": "not_configured",
            "detail": self._detail,
        }


def build_doors(environ=None, qq_http=None, qq_transport_factory=None):
    """按环境配置组装门列表（顺序固定：qq、webhook）。

    每扇门的判定只看它自己的配置齐不齐：
      - QQ：SHIER_QQ_APP_ID / SHIER_QQ_APP_SECRET 都有（或
        SHIER_QQ_CONFIG 指向的本地文件里有）→ 真门；缺 → 占位门。
      - Webhook：配了回调地址 SHIER_WEBHOOK_CALLBACK_URL → 真门
        （没有回调地址回复发不出去，等于没配）；缺 → 占位门。
    qq_http / qq_transport_factory 是测试注入点（离线假件），
    生产不传、走真实传输。
    """
    env = os.environ if environ is None else environ
    doors = []

    qq_config = QQConfig.from_env(env)
    if qq_config.app_id and qq_config.app_secret:
        doors.append(
            _build_qq_door(
                qq_config,
                env,
                qq_http=qq_http,
                qq_transport_factory=qq_transport_factory,
            )
        )
    else:
        doors.append(
            NotConfiguredDoor(
                "qq",
                "未配置凭据（SHIER_QQ_APP_ID / SHIER_QQ_APP_SECRET），本门缺席",
            )
        )

    webhook_config = WebhookConfig.from_env(env)
    if webhook_config.callback_url:
        doors.append(WebhookDoor(webhook_config))
    else:
        doors.append(
            NotConfiguredDoor(
                "webhook",
                "未配置回调地址（SHIER_WEBHOOK_CALLBACK_URL），本门缺席",
            )
        )

    return doors


def _build_qq_door(qq_config, env, qq_http=None, qq_transport_factory=None):
    """建 QQ 门：传输实现二选一（B 包，2026-12-06）。

    开关 SHIER_QQ_TRANSPORT=botpy|legacy，缺省 botpy（成熟 SDK
    qq-botpy-sdk，心跳独立任务 + ACK 超时重连 + Resume 落盘）。
    硬规矩：botpy 导入/构造失败时自动回退 legacy QQDoor 并大声
    警告——渠道层绝不能因为新传输起不来就整层装不上。
    测试注入点（qq_http / qq_transport_factory）只服务于 legacy
    离线测试，传了就直走 legacy，不受开关影响。
    """
    if qq_http is not None or qq_transport_factory is not None:
        return QQDoor(
            qq_config,
            http=qq_http,
            transport_factory=qq_transport_factory,
        )
    transport = env.get("SHIER_QQ_TRANSPORT", "botpy").strip().lower()
    if transport == "botpy":
        try:
            from channels.qq.botpy_door import BotpyDoor

            return BotpyDoor(qq_config)
        except Exception:
            logger.warning(
                "QQ 门 botpy 传输不可用（SDK 未装/导入失败），"
                "自动回退 legacy 传输",
                exc_info=True,
            )
    elif transport != "legacy":
        logger.warning(
            "SHIER_QQ_TRANSPORT 取值不认：%r，按 legacy 处理", transport
        )
    return QQDoor(qq_config)


def build_handler(run_question_callable):
    """把“问主服务一句话”的可调用对象包成门框 handler。

    run_question_callable 两种签名都支持：
      - (text) -> 回复文本（老签名，行为不变）；
      - (text, inbound=...) -> 回复文本：多收一个 inbound 时把整封
        InboundMessage 传下去——会话按渠道/人分键落盘（A1，
        2026-12-06）靠的就是它：channel / sender_id / chat_type /
        target_id 不许在这一层被丢掉。
    生产侧由常驻服务提供（内部调 ChatState.ask 并维护对话历史）；
    测试侧传假的即可。签名在组装时看一次，之后每条消息照着调，
    不靠 try/except 猜（免得可调用对象内部真抛 TypeError 时被误吞、
    还重复调用一遍）。
    """
    import inspect

    try:
        params = inspect.signature(run_question_callable).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_inbound = "inbound" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    def handler(inbound):
        if accepts_inbound:
            return run_question_callable(inbound.text, inbound=inbound)
        return run_question_callable(inbound.text)

    return handler


class ChannelService:
    """渠道层总装：一个门框 + 若干扇按契约实现的门。"""

    def __init__(self, frame, doors):
        self._frame = frame
        # pairing（白名单/配对存储）：build() 时挂上，管理侧批准
        # 配对码、预置 BOOS 时要够得着它；直接 new 构造时为 None。
        self.pairing = None
        self._doors = []
        for door in doors:
            self._doors.append(frame.attach(door))

    @classmethod
    def build(cls, handler, doors, pairing_path=DEFAULT_PAIRING_PATH):
        pairing = PairingStore(pairing_path)
        frame = ChannelFrame(pairing, handler)
        service = cls(frame, doors)
        service.pairing = pairing
        return service, pairing

    @classmethod
    def from_env(cls, handler, environ=None,
                 pairing_path=DEFAULT_PAIRING_PATH,
                 qq_http=None, qq_transport_factory=None):
        """按环境配置组装（真服务接线走这里）：门由 build_doors
        按各自配置决定真门/占位门。返回值和 build 一样是
        (service, pairing)。"""
        doors = build_doors(
            environ,
            qq_http=qq_http,
            qq_transport_factory=qq_transport_factory,
        )
        return cls.build(handler, doors, pairing_path=pairing_path)

    @classmethod
    def with_qq(cls, handler, pairing_path=DEFAULT_PAIRING_PATH,
                qq_config=None):
        door = QQDoor(qq_config or QQConfig.from_env())
        return cls.build(handler, [door], pairing_path=pairing_path)

    def start(self):
        for door in self._doors:
            door.start()
        logger.info("渠道层已启动：%s", [d.name for d in self._doors])

    def stop(self):
        for door in self._doors:
            door.stop()

    def health(self):
        """所有门的健康状态（每扇门按契约自己报）。"""
        return {door.name: door.health() for door in self._doors}
