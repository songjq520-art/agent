# channels/service.py（渠道层装配点）
# 作用：把门框和各扇门装起来。装配只认万能适配器契约
# （channels/contract.py）：门用 frame.attach() 挂上门框，
# 启停走 door.start() / door.stop()，加新平台时这里只多一行。
# handler（问主服务一句话）由常驻服务在启动时做出来传进来：
# run_question 需要一整套上下文（预算、历史、记忆库），渠道层
# 不自己碰，免得和 web/server.py 各起一套（见 build_handler）。

import logging
from pathlib import Path

from channels.frame import ChannelFrame
from channels.pairing import PairingStore
from channels.qq.adapter import QQDoor
from channels.qq.config import QQConfig

logger = logging.getLogger("channels.service")

DEFAULT_PAIRING_PATH = Path("data/channels/pairing.json")


def build_handler(run_question_callable):
    """把“问主服务一句话”的可调用对象包成门框 handler。

    run_question_callable 签名：(text) -> 回复文本。
    生产侧由常驻服务提供（内部调 main.run_question 并维护对话历史）；
    测试侧传假的即可。
    """

    def handler(inbound):
        return run_question_callable(inbound.text)

    return handler


class ChannelService:
    """渠道层总装：一个门框 + 若干扇按契约实现的门。"""

    def __init__(self, frame, doors):
        self._frame = frame
        self._doors = []
        for door in doors:
            self._doors.append(frame.attach(door))

    @classmethod
    def build(cls, handler, doors, pairing_path=DEFAULT_PAIRING_PATH):
        pairing = PairingStore(pairing_path)
        frame = ChannelFrame(pairing, handler)
        return cls(frame, doors), pairing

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
