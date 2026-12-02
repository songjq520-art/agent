# Paperclip 三借鉴（2026-12-02 施工）

来源：Paperclip（paperclipai/paperclip，BOOS 精选收藏③）。整套「管一群
Agent」的编排平台等十二接入其他模型（真身）后再议；BOOS 2026-12-02
拍板先借三条现在就能用的：①技能考题集 ②任务工单带「为什么」
③任务认领锁。分支 `feat/paperclip-borrows`（从 `feat/agent-reach`
@ 94977fe 开）。

## ① 技能考题集（skill evals）

- `skills/evals.py`：
  - 考题文件跟技能目录走：`<技能目录>/evals.json`。格式：`{skill,
    version, cases: [{id, input, checks: [...]}]}`；检查器四种：
    `contains`（输出必须包含 text）、`not_contains`（必须不包含）、
    `tool_called`（必须调用某工具）、`json_structure`（输出须为
    JSON 对象，keys 必备、fields 值对得上）。加载时严校验形状，
    错了说清哪条。
  - `run_skill_evals(skill_dir, executor, archive_dir=None)`：
    执行函数由调用方注入（`executor(用例输入) -> 字符串 |
    {text/output, tool_calls}`），本模块不认识模型——测试用替身
    执行器端到端跑，以后接真 Agent 循环只换注入。逐条判分，
    单条执行抛错只算这条不过，不带崩整轮。
  - 成绩单落盘存档：默认 `memory/skill_evals/<技能>-<时间>.json`
    （跟记忆数据同一约定、本地不上传；与主账本分开——成绩是
    验收材料，不是记忆事件）。成绩单记技能名、SKILL.md 内容
    哈希（sha256）、时间、逐条结果、总分。
  - `latest_report(skill_name)` 查最近一次成绩单；
    `check_promotion_readiness(skill_dir)` 转正前检查，三拦：
    没有成绩单、最近一次没全过、技能内容在考后改过（哈希对
    不上＝成绩单过期），各返回明确原因。**只做检查函数，未改
    `memory/skills.py` 的 promote 调用方，接线等后续拍板。**
- 示例考题：`bundled_skills/agent-reach/evals.json`（4 条用例，
  覆盖 YouTube/GitHub/Bilibili 工具选择与小红书未接不许绕）。

## ② 任务工单（task tickets）

- `tasks/ticket_store.py` 的 `TicketStore`：落盘
  `tasks/tickets.json`（.gitignore 已忽略）。持久化与并发复用
  `tasks/task_store.py` 的同一套底盘：进程内按路径共享锁＋
  跨进程锁文件＋唯一临时文件原子替换；所有改动都是锁里
  「读盘→改→写回」，多实例同开一文件不互覆。和 task_store
  的分工：那个存工具循环运行状态，这个存协作工单。
- 工单字段：`id`、`title`、`why`（必填，`{goal_ref 目标引用,
  reason 理由}`，空了不许建）、`status`（open / claimed /
  in_progress / blocked / done / cancelled）、`assignee`、
  `plan`、`blockers`、`claim`（认领信息）、`history`（带时间戳
  的追加记录：created / status / note / blockers / claim /
  claim_takeover / release / claim_auto_release 都进）、
  `created_at` / `updated_at`。另有 `set_blockers` 更新卡点。
- 工具登记（`tools/ticket_tool.py`，同 timer_tool 口径；
  已接进 `tools/agent_loop.py` 与 `tools/mcp/server.py`）：
  - 读：`list_tasks`、`get_task`——low、不确认、无副作用；
  - 写：`create_task`（参数 title/goal_ref/why 必填）、
    `update_task_status`（claimed 不许直接设）、`add_task_note`
    ——low、不确认、如实标 side_effect_free=False、
    replay_safe=False（只动工单本身、不动业务数据，所以不走
    确认卡）。
  - MCP server 暴露面只放 low＋不确认＋无副作用的工具，写
    工具天然进不去，只有 list_tasks / get_task 会被暴露
    （有定向测试把关）。

## ③ 任务认领锁（claim lock）

并入 `TicketStore`：
- `claim_task(ticket_id, worker_id, ttl_seconds=1800, now=None)`：
  整个判断＋落盘在同一把锁里原子完成。没人认领→成功（open
  自动转 claimed，assignee 记认领人）；本人已认领→续期；
  认领已过期→接管成功，history 记 `claim_takeover` 留痕；
  被别人有效占着→失败，返回占用者与到期时间。终态不可认领。
- `release_task(ticket_id, worker_id)`：只有认领本人能释放；
  认领已过期的僵尸锁任何人可清。释放后 claimed 状态回 open。
- `update_status` 到 done/cancelled 时认领自动释放
  （history 记 `claim_auto_release`）。
- 工具侧另登记了 `claim_task` / `release_task` 两个工具
  （超出任务单列明的 5 个工单工具——锁若没有工具入口，十二/
  贵妃在对话里就用不上；口径同其他写工具：low、不确认、
  side_effect_free=False、不进 MCP 暴露面）。

## 测试

`tests/test_paperclip_borrows_20261202.py`，20 条，全离线、
tmp 目录、考题执行器为脚本替身、无真实模型调用：
- 考题集：agent-reach 示例考题端到端全过＋成绩单落盘可查；
  转正三拦逐条验（无成绩单/没全过/考后改过）；四种检查器
  正反例；执行器抛错只挂一条；考题形状校验。
- 工单：CRUD＋history 顺序、why 必填五种坏形状、状态规则
  （claimed 不许直设、坏状态名、空备注）、跨实例持久化。
- 认领锁：互斥、双实例双线程抢单只许一个成功（Barrier 齐步
  起跑）、TTL 过期接管留痕、释放规则（本人/他人/过期僵尸锁）、
  终态自动释放。
- 工具：登记口径逐项断言、工具层端到端（建单→认领→他人被
  拦→按状态列表→取单）、MCP 暴露面只含两个只读工单工具。

跑测结果：（全套数字以施工报告为准，此处记定向与邻近）
- 定向：20 passed。
- 邻近套件（工具层＋搜索＋技能安全壳＋技能生成＋taskstore
  并发＋agent-reach＋本定向）：226 passed。

## 已知遗留

- 转正检查只出函数、未接线：`memory/skills.py` 的 `promote()`
  还不会自动查成绩单，等后续拍板再接（接线时注意：promote
  现在以人工 approval 为门，考题检查是加一道前置，不替代
  人工点头——追加决定九）。
- 考题 runner 的执行函数目前只有测试替身；接真执行器（让
  十二本人在沙盒里按技能干一遍用例输入）是后续接线的事。
- MCP HTTP 传输仍不拼 Authorization 头（工具层块既有遗留，
  与本块无关）。
- 工单没有推送/提醒出口：状态变化只落盘＋进 history，谁在
  等这张单不会被主动通知——属渠道层，等渠道块一起议。
- 认领 TTL 默认 30 分钟是拍的初始值，长任务靠续期；是否
  按工单类型分档，等真用起来再定。
