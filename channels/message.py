# channels/message.py（内部统一消息格式）
# 作用：不管消息从哪扇门进来（QQ、将来的飞书 / 网页……），一进门框
# 就先翻译成这里的统一格式，主服务只认这个格式，不认任何平台的
# 原始报文；回复出门时再由各扇门翻回平台格式。
# 信封字段对齐 CloudEvents 1.0 的习惯（id / source / type / time /
# subject / data 的命名），以后要接标准事件总线时不用改名。
# 这里只放数据结构，不做任何 IO。

from dataclasses import dataclass, field


@dataclass
class InboundMessage:
    """一封从平台进来的消息（已翻译成内部格式）。

    id：事件 id（信封 id，门内生成，全局唯一）；
    source：来源，形如 "qq/c2c"、"qq/group"（渠道/场景）；
    type：事件类型，固定 "shier.message.received"；
    time：事件时间（ISO 8601 字符串，优先用平台给的时间）；
    channel：渠道名，如 "qq"；
    chat_type："c2c"（私聊）或 "group"（群聊）；
    sender_id：发送者在该平台的 id（QQ 是 openid）；
    target_id：回复该发到哪——私聊时是对方 openid，群聊时是群 openid；
    text：消息正文（纯文本）；
    platform_msg_id：平台侧消息 id，被动回复时要带上（QQ 的规矩）；
    raw：平台原始报文，留着排查问题用，主服务不许依赖它。
    """

    id: str
    source: str
    type: str
    time: str
    channel: str
    chat_type: str
    sender_id: str
    target_id: str
    text: str
    platform_msg_id: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class OutboundMessage:
    """一封要发出去的消息（内部格式，由门翻成平台格式）。

    reply_to_msg_id：被动回复时带上原消息的平台 id（QQ 要求带，
    不带就按主动消息算，主动消息有条数限制）。
    """

    channel: str
    chat_type: str
    target_id: str
    text: str
    reply_to_msg_id: str = ""


@dataclass
class OutboundMedia:
    """一封要发出去的媒体消息（图片 / 文件 / 语音）。

    不是每扇门都支持发媒体：支持与否看门的 capabilities["media"]，
    不支持的门 send_media 会明确抛 NotImplementedError（契约规定，
    见 channels/contract.py），不许悄悄丢消息。
    media_type："image" / "file" / "voice"；
    source：本地文件路径或可下载 URL，由门决定怎么取。
    """

    channel: str
    chat_type: str
    target_id: str
    media_type: str
    source: str
    caption: str = ""
    reply_to_msg_id: str = ""
