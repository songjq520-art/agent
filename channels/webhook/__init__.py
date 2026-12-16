# channels/webhook/__init__.py（Webhook 证明门包）
# 第二扇门：一个最小的通用 HTTP Webhook 门，和任何具体平台无关。
# 存在的意义是证明万能适配器契约（channels/contract.py）真的与
# 平台无关：同一条消息、同一个门框、同一个 handler，能从 QQ 门
# 和这扇门各走通一遍（见 tests/test_channel_contract_webhook_20261204.py）。
# 协议（自己定的最小约定，将来真平台的 Webhook 也是这个形状）：
#   收：POST /webhook/inbound，JSON
#       {"sender_id", "text", "chat_type", "target_id", "msg_id",
#        "timestamp"}，带请求头 X-Shier-Secret（配了密钥时校验）；
#   发：把回复 POST 到配置的回调地址，JSON
#       {"channel", "chat_type", "target_id", "text",
#        "reply_to_msg_id"}。
