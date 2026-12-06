# channels/frame.py（门框层）
# 作用：所有平台共用的规矩只写一份，放在门框层：
#   1. 消息进门先查白名单——不在名单里的，不进主服务，只回配对码；
#   2. 在名单里的，把内部统一消息交给主服务（handler），拿到回复；
#   3. 回复包成 OutboundMessage，从进来的那扇门送回去。
# 每扇门（channels/qq/ 等）只负责三件事：连平台、把平台报文翻成
# InboundMessage、把 OutboundMessage 按平台规矩发出去。门不查名单、
# 不调主服务——那些都是门框的事，这样加新平台时不会各写一套规矩。
#
# handler 签名：handler(inbound: InboundMessage) -> str | dict | None
#   返回要回复的文本；返回 None 或空串表示这条不回。
#   dict 形（A3，2026-12-06）：{"text": 要发的文本, "needs_approval":
#   {...}}——主服务停在确认卡上时，渠道确认出口把提示文本放在
#   text 里发给用户（不再是空回复被吞掉的沉默）；门框只认 text，
#   needs_approval 的挂起/恢复由接线层（web/server.py 的 _ask）
#   按 conversation_key 自己管。

import logging

from channels.message import OutboundMessage

logger = logging.getLogger("channels.frame")

# handle() 的三种结果（字符串常量，方便测试和日志对账）：
RESULT_HANDLED = "handled"          # 已交主服务并回了话（或主服务决定不回）
RESULT_PAIRING = "pairing"          # 名单外，已回配对码
RESULT_IGNORED = "ignored"          # 空消息等，直接忽略


class ChannelFrame:
    def __init__(self, pairing_store, handler):
        self._pairing = pairing_store
        self._handler = handler
        self._doors = {}  # channel 名 -> door（attach 时登记）

    def attach(self, door):
        """把一扇门挂到门框上：门的 on_message 接到 receive，
        并按渠道名登记，配对批准时能找到对应的门调钩子。"""
        door.on_message = self.receive
        self._doors[door.name] = door
        return door

    def approve_pairing(self, code):
        """管理侧批准配对码：进名单后回调对应那扇门的批准钩子。

        返回 (channel, sender_id)；码无效/过期返回 None。
        """
        result = self._pairing.approve(code)
        if result is None:
            return None
        channel, sender_id = result
        door = self._doors.get(channel)
        if door is not None:
            door.on_pairing_approved(sender_id)
        return result

    def receive(self, door, inbound):
        """一扇门收到一条消息时调这里。door 需有 send(OutboundMessage)。"""
        if not inbound.text or not inbound.text.strip():
            return RESULT_IGNORED

        if not self._pairing.is_owner(inbound.channel, inbound.sender_id):
            code = self._pairing.request_pairing(
                inbound.channel, inbound.sender_id
            )
            logger.info(
                "渠道 %s 收到名单外消息（sender=%s），已发配对码",
                inbound.channel,
                inbound.sender_id,
            )
            door.send(
                OutboundMessage(
                    channel=inbound.channel,
                    chat_type=inbound.chat_type,
                    target_id=inbound.target_id,
                    text=(
                        "你好，我是十二。还没认过你，请把这个配对码发给我的主人批准："
                        f"{code}（30 分钟内有效）"
                    ),
                    reply_to_msg_id=inbound.platform_msg_id,
                )
            )
            return RESULT_PAIRING

        reply = self._handler(inbound)
        if isinstance(reply, dict):
            reply = reply.get("text")
        if reply:
            door.send(
                OutboundMessage(
                    channel=inbound.channel,
                    chat_type=inbound.chat_type,
                    target_id=inbound.target_id,
                    text=reply,
                    reply_to_msg_id=inbound.platform_msg_id,
                )
            )
        return RESULT_HANDLED
