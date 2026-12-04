# channels/contract.py（万能适配器契约：每扇门必须实现的统一接口）
# 这是渠道层的“插座标准”：十二主服务只认这份契约，不认任何单个
# 平台。任何新平台（QQ、Telegram、Discord、飞书、Matrix……）想接
# 进来，就实现这份契约，门框层和主服务一行不用改。
#
# 两层架构（BOOS 2026-12-04 定）：
#   第一层＝万能接口（本契约）：覆盖能适配的主流 App；
#     不许为了迁就个别怪平台，把契约改弱、改复杂。
#   第二层＝专属接口：实在套不进契约的 App（没有官方 Bot API、
#     协议特殊、或像微信 iLink 那种同号排斥的），单独做一条专属
#     适配器——它可以用自己的接入方式，但最终仍必须通过一个
#     最小内部边界把消息送进十二：InboundMessage 进、
#     OutboundMessage 出（channels/message.py），并在方案文档里
#     写明为什么不能用万能接口、专属部分的维护成本在哪。
#
# 一扇门（Door）必须实现：
#   name            渠道名（小写，如 "qq"、"webhook"），消息信封的
#                   channel 字段用它，名单/配对按它分渠道存。
#   capabilities    能力声明 dict，至少含 "text" / "media" 两个键：
#                   本门不支持的能力必须明说 False，不许假装支持。
#   start()         开始收消息（非阻塞：门自己管线程/连接），
#                   收到消息时调 on_message(door, InboundMessage)。
#   stop()          停门：断开连接、收尾线程，调完不再投递消息。
#   send(outbound)  发一条文本（OutboundMessage），按本平台规矩发，
#                   被动回复要带 reply_to_msg_id（平台不支持时忽略）。
#   health()        健康检查，返回 dict，至少含
#                   {"door": name, "ok": bool, "detail": str}，
#                   供体检/看门狗判断这扇门活没活，不许抛异常。
# 可以选实现：
#   send_media(outbound_media)  发媒体（图片/文件/语音）；不支持时
#                   保持基类实现（抛 NotImplementedError 并说明），
#                   同时 capabilities["media"] 必须为 False。
#   on_pairing_approved(sender_id)  配对批准钩子：门框批准某人的
#                   配对码后回调，门可以借此发欢迎语等；默认空实现。
# 断线重连是门自己的责任：start() 之后门要自己按退避重连，
# health() 要能反映“正在重连”这类状态，门框不替门重连。
# 白名单/配对不在门里做：门只管把消息翻成 InboundMessage 交上来，
# 查名单、发配对码由门框层统一做（channels/frame.py）。

from channels.message import OutboundMedia, OutboundMessage  # noqa: F401


class Door:
    """适配器契约基类。新平台继承它并实现 start/stop/send/health。"""

    name = "door"
    capabilities = {"text": True, "media": False}

    def __init__(self):
        # 门框的接收回调：frame.attach(door) 时接上。
        # 签名：on_message(door, inbound: InboundMessage)
        self.on_message = None

    # ---------- 必须实现 ----------

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    def send(self, outbound):
        raise NotImplementedError

    def health(self):
        return {"door": self.name, "ok": False, "detail": "health 未实现"}

    # ---------- 可选实现 ----------

    def send_media(self, outbound_media):
        raise NotImplementedError(
            f"{self.name} 门不支持发媒体（capabilities['media']=False）"
        )

    def on_pairing_approved(self, sender_id):
        """配对批准钩子（默认什么都不做）。"""
        return None

    # ---------- 门内部用 ----------

    def _emit(self, inbound):
        """门收到一条消息、翻成内部信封后，用这个交给门框。"""
        if self.on_message is not None:
            self.on_message(self, inbound)
