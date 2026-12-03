# Agent-Reach 接入（2026-12-02，分支 feat/agent-reach）

## 这是什么

Agent-Reach（Panniantong/Agent-Reach）是给 AI Agent 上网用的脚手架：
它本身不干活，负责把每个平台最靠谱的上游 CLI 选好、装好、体检好
（YouTube→yt-dlp、Bilibili→bili-cli、GitHub→gh、网页→Jina Reader，
要凭据的平台→mcporter/MCP），再附一份技能说明。

十二这边的接法（`tools/reach_tool.py`）：不走裸 shell，把零配置、
纯只读的上游能力包成登记工具，过网关的校验/审计/超时：

| 工具 | 上游 | 说明 |
|---|---|---|
| reach_doctor | agent-reach | 体检上游装没装＋doctor 结论 |
| youtube_search / youtube_video | yt-dlp | 搜索；视频信息＋字幕全文 |
| github_search / github_repo | gh | 仓库搜索与详情 |
| bilibili_search / bilibili_hot | bili-cli | 搜索与热门（免登录） |

写操作（发帖/评论/点赞/关注）一律不接。配套技能在
`bundled_skills/agent-reach/SKILL.md`，部署时拷进十二的技能目录
（memory/skills/agent-reach/）。

## 笔记本侧安装（沙盒/真机测试时做）

```
pip install git+https://github.com/Panniantong/Agent-Reach
```

注意：PyPI 上的 `agent-reach` 是同名异物（别人的项目），
不许装错；装完正版后再装齐 yt-dlp（PyPI 官方）、gh
（GitHub CLI 官方 MSI／winget）、bili-cli（public-clis
GitHub 仓库 pip 直装）。

装完在十二里调 `reach_doctor`，应能看到 yt-dlp / gh / bili 都在。
注意：Bilibili 封服务器 IP，这套东西只能在笔记本（家里网络）跑，
不要在云服务器上测 B 站部分。

## 沙盒测试要点（拉分支后）

1. 定向测试（离线，假上游输出）：`tests/test_agent_reach_20261202.py`。
2. 真实小测（每条各跑一次，记账外无费用——全部免费上游）：
   - reach_doctor：三件套都在；
   - youtube_search「Muse」出 5 条、youtube_video 任选一条带字幕的能回全文；
   - github_search「agent framework」、github_repo「HKUDS/nanobot」；
   - bilibili_search「Muse 更新」、bilibili_hot 出列表。
3. **bili-cli 输出格式以这次实测为准**：`_bilibili_items` 现在是防御
   解析（JSON 就结构化、不是就回原文）。实测拿到真实输出后，把解析
   收紧再补一条真实样本测试。（2026-12-03 已实测收紧：bili-cli
   0.6.2 须带 `--json`，信封与字段口径见 `tools/reach_tool.py`
   的 `_bilibili_items`／`_bilibili_result` 与定向测试夹具。）
4. **启动器被 SAC 拦走侧门**（2026-12-03 BOOS 拍板）：pip 生成的
   agent-reach／yt-dlp／bili 启动器 exe 被笔记本系统策略拦
   （WinError 4551，SAC 不关）。`_run_cli` 先按原样启动，启动层
   抛 OSError 时自动改走解释器入口重试一次：yt-dlp 走
   `python -m yt_dlp`；agent-reach／bili 没有 `__main__`，走
   `-c` 调入口函数（`agent_reach.cli:main`／`bili_cli.cli:cli`）。
   gh 是签名 MSI 本体、不被拦，无侧门。doctor 报告若经侧门拿到，
   返回里有 `doctor_via` 标注。

## 第二期（等 BOOS 拍板）

小红书（xiaohongshu-mcp，扫码登录）、Twitter（cookie）、Reddit
（Exa/MCP）——都涉及账号凭据，按「凭据走保险箱、先问 BOOS」的
规矩单独议，本版不碰。
