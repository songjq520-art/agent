# channels/__init__.py（渠道层包）
# 作用：让 channels/ 成为一个 Python 包，和 web/、tools/、memory/ 一样。
# 里面放“渠道层”：十二对外说话的门。
#   - contract.py：万能适配器契约——每扇门必须实现的统一接口，
#     十二主服务只认契约不认平台（两层架构：万能接口优先，
#     实在不适配的平台才走专属接口，见 contract.py 文件头）；
#   - message.py：内部统一消息格式（信封对齐 CloudEvents 字段习惯）；
#   - pairing.py：白名单 / 配对（只认 BOOS 本人，陌生人先配对再批准）；
#   - frame.py：门框层——所有平台共用的规矩（查白名单、把消息交给
#     主服务、把回复送回对应的门），每个平台的怪脾气关在自己的门里；
#   - qq/：第一扇门，腾讯官方 QQ Bot API（契约的第一个实现）；
#   - webhook/：通用 Webhook 门（契约的第二个实现，证明与平台无关）；
#   - service.py：把门框和各扇门装起来、一起跑的装配点。
