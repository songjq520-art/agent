# tools/mcp/config.py（mcp.json 配置加载与校验）
# 配置文件：仓库根 mcp.json，形状照 MCP 生态的通行写法：
#   {"servers": [
#       {"name": "scrapling", "enabled": false,
#        "transport": "stdio", "command": "scrapling", "args": ["mcp"],
#        "env": {}, "env_from": ["SOME_KEY"],
#        "timeout": 60,
#        "tools_allowlist": ["make_request"],
#        "tools": {"make_request": {"risk_level": "low",
#                    "needs_confirmation": false,
#                    "side_effect_free": true, "replay_safe": true}}}
#   ]}
# 规矩：
#   - 密钥不许写进 mcp.json：env 只放非敏感的字面量；要传密钥
#     用 env_from 写环境变量名，值从进程环境里取，不落盘；
#   - stdio 的 command 是“拉起一个子进程”，等于终端权限外延：
#     命令名（basename）必须在允许名单里（默认 python/python3/
#     node/npx/uvx/scrapling，可用环境变量
#     SHIER_MCP_ALLOWED_COMMANDS 逗号分隔覆盖），不在名单的
#     服务器直接判配置错误、不启动；
#   - 校验不过抛 ValueError 并说清哪台服务器哪儿不对；单台坏
#     配置不许拖垮整份文件——load_servers 把坏的那台标成
#     error 条目返回，其余照常。

import json
import os
import re
from pathlib import Path

_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "mcp.json"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_DEFAULT_ALLOWED_COMMANDS = ("python", "python3", "node", "npx", "uvx", "scrapling")


def default_config_path():
    return _DEFAULT_PATH


def allowed_commands():
    raw = os.environ.get("SHIER_MCP_ALLOWED_COMMANDS")
    if raw:
        return tuple(x.strip() for x in raw.split(",") if x.strip())
    return _DEFAULT_ALLOWED_COMMANDS


def _normalize_server(raw, index):
    """校验并补全一台服务器的配置，返回规范化字典。
    不合格抛 ValueError（带服务器名/序号）。"""
    if not isinstance(raw, dict):
        raise ValueError(f"第 {index + 1} 台服务器不是对象。")
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"第 {index + 1} 台服务器的 name 不合格（只认小写字母/数字/-/_）：{name!r}"
        )
    transport = raw.get("transport")
    command = raw.get("command")
    url = raw.get("url")
    if transport is None:
        transport = "stdio" if command else ("http" if url else None)
    if transport not in ("stdio", "http"):
        raise ValueError(f"服务器 {name} 的 transport 只认 stdio / http：{transport!r}")
    if transport == "stdio":
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"服务器 {name} 是 stdio 传输，必须给 command。")
        base = Path(command).name
        if base not in allowed_commands():
            raise ValueError(
                f"服务器 {name} 的 command {command!r} 不在允许名单里"
                f"（{', '.join(allowed_commands())}；可用环境变量 "
                "SHIER_MCP_ALLOWED_COMMANDS 改）——mcp.json 不能变成任意命令执行入口。"
            )
        args = raw.get("args") or []
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError(f"服务器 {name} 的 args 必须是字符串列表。")
    else:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError(f"服务器 {name} 是 http 传输，url 必须是 http/https 地址。")
        args = []
    env = raw.get("env") or {}
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise ValueError(f"服务器 {name} 的 env 必须是字符串字典（密钥请用 env_from）。")
    env_from = raw.get("env_from") or []
    if not isinstance(env_from, list) or not all(isinstance(x, str) for x in env_from):
        raise ValueError(f"服务器 {name} 的 env_from 必须是环境变量名列表。")
    timeout = raw.get("timeout", 60)
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        raise ValueError(f"服务器 {name} 的 timeout 必须是秒数。")
    if timeout <= 0:
        raise ValueError(f"服务器 {name} 的 timeout 必须为正数。")
    allowlist = raw.get("tools_allowlist")
    if allowlist is not None and (
        not isinstance(allowlist, list)
        or not all(isinstance(x, str) for x in allowlist)
    ):
        raise ValueError(f"服务器 {name} 的 tools_allowlist 必须是工具名列表。")
    tools = raw.get("tools") or {}
    if not isinstance(tools, dict):
        raise ValueError(f"服务器 {name} 的 tools 必须是对象（按工具名给权限标注）。")
    return {
        "name": name,
        "enabled": bool(raw.get("enabled", True)),
        "transport": transport,
        "command": command,
        "args": args,
        "url": url,
        "env": env,
        "env_from": env_from,
        "timeout": timeout,
        "tools_allowlist": allowlist,
        "tools": tools,
    }


def load_servers(path=None):
    """读 mcp.json，返回服务器列表（规范化后的字典）。
    文件不存在返回空列表（没配外部服务器是正常状态）。
    文件本身不是 JSON / 顶层形状不对抛 ValueError；
    单台服务器校验不过时，那台以 {"name": ..., "error": ...}
    的形状留在列表里，其余照常——管理器会把它标成不可用。"""
    path = Path(path) if path else _DEFAULT_PATH
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"mcp.json 读不了：{exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("servers"), list):
        raise ValueError("mcp.json 顶层必须是 {\"servers\": [...]}。")
    servers = []
    seen = set()
    for index, raw in enumerate(payload["servers"]):
        try:
            server = _normalize_server(raw, index)
        except ValueError as exc:
            name = raw.get("name") if isinstance(raw, dict) else None
            servers.append({"name": name or f"#{index + 1}", "error": str(exc)})
            continue
        if server["name"] in seen:
            servers.append({
                "name": server["name"],
                "error": f"服务器名重复：{server['name']}",
            })
            continue
        seen.add(server["name"])
        servers.append(server)
    return servers
