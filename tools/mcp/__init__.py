# tools/mcp（MCP 接入层，工具层＋MCP 块件 5，2026-12-01）
# 按公开 MCP 协议（JSON-RPC 2.0，协议版本 2025-03-26）实现，
# 不自创格式（BOOS 2026-12-01 通则：有国际标准按国际标准）。
# 选型记录：手写，不引官方 mcp SDK——仓库已有 Parallel 手写
# 客户端先例（tools/search.py 的 ParallelMCPClient），协议面
# （initialize / tools/list / tools/call）不大，手写可控、零新
# 依赖，不冒 Windows 兼容风险；以后真需要 SDK 的高级能力
# （resources/prompts/sampling）再换。
#
# 分工：
#   config.py  —— mcp.json 的加载与校验；
#   client.py  —— 通用客户端（stdio 子进程 + streamable HTTP 两种传输）；
#   bridge.py  —— 外部工具登记进注册表、结果映射、MCPManager
#                 （加载/热加载/降级）；
#   server.py  —— 把十二自己的工具以 MCP 协议暴露出去（stdio）。
