# channels/qq/__init__.py（QQ 门包）
# 第一扇门：腾讯官方 QQ Bot API（WebSocket 网关收消息 + REST 发消息）。
# 只走官方接口，不用 OneBot 之类的灰色路线（BOOS 2026-12-03 已否）。
# 和贵妃（Hermes）的 QQ 机器人是两个独立的号，互不排斥；
# 建号扫码必须 BOOS 本人用手机 QQ 做，凭据（appid / secret）只从
# 环境变量或本地配置文件读，绝不写进代码、绝不进 git。
