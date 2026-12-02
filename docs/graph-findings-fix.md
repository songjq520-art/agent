# 图谱缺陷修复（D1–D5）

分支：`fix/graph-findings`（基于 main `52a611b`）｜日期：2026-12-02
来源清单：`BRANCH_REVIEW_graph_20261202.md` 的 D1–D5（均为 main 现行代码的缺陷）。
口径：只修毛病，不扩建；改动只碰 `memory/graph.py`、`memory/graph_entities.py`，
新增回归测试 `tests/test_graph_findings_fix_20261202.py`（23 条，修前 15 红、修后全绿）。

## D1sync_validity 边有效期判定与边的方向有关

- **毛病**：`sync_validity` 逐端点处理——端点失效就标 invalid_at、端点 current 就无条件清零。一条「已取代—现行」关系边，先处理谁结果跟谁走：正向存的边同步后 invalid_at=None（误判有效），反向存才标失效。失效时间缺失时还写 None，边同样保持「有效」。
- **修法**（`memory/graph.py` 的 `sync_validity` 重写）：整条边一起判，与存储方向无关——任一记忆端点 superseded/deleted，整边失效；全部记忆端点都是 current 才清零；端点含 dormant 或状态未知时不动。失效时间优先用账本事件时间，拿不到退用边自己的 valid_at，再没有写占位常量 `INVALID_TS_UNKNOWN`（新增于 graph.py），总之不写 None。
- **回归测试**：`test_d1_superseded_edge_invalid_regardless_of_direction`、`test_d1_related_edge_invalid_regardless_of_direction`、`test_d1_missing_invalid_ts_still_marks_edge_invalid`、`test_d1_both_current_clears_invalid_at`、`test_d1_dormant_endpoint_blocks_clearing`、`test_d1_dormant_endpoint_not_invalidated`。

## D2 共现边权重在记忆失效后不重算

- **毛病**：共现权重只在 `add_memory` 时按当前有效 mentions 现算；`mark_invalid` 只标边，`sync_validity` 也跳过实体端点——记忆被取代/删除后，它贡献的共现权重长期偏高，直到下一次恰有新记忆连到同一对实体才纠正。
- **修法**：新增 `MemoryGraph._recompute_cooccurrence_for_memory(key)`（实体名单优先用记忆节点记录、否则从 mentions 边推），`mark_invalid` 标完后调用；`sync_validity` 收集有效性变化（及失效端点牵连）的记忆，同步结束后逐个重算。重算逻辑复用现有 `_recompute_cooccurrence`（按现行有效记忆数、上限 5、归零删边），口径不变。复活（revive 回 current）时权重同样自动恢复。
- **回归测试**：`test_d2_cooccurrence_weight_drops_on_mark_invalid`、`test_d2_cooccurrence_edge_removed_when_no_valid_memory_left`、`test_d2_cooccurrence_weight_drops_on_sync_validity`、`test_d2_cooccurrence_weight_restored_on_revive_sync`。

## D3 任意 6 位数字被当基金实体

- **毛病**：`_FUND_CODE_RE = \d{6}` 无条件命中——会议室号 202611、金额 123456 都被抽成基金实体。
- **修法**（`memory/graph_entities.py`）：正则加数字边界（长串数字里的一截不算）；新增语境门槛 `_is_fund_code`，三条任一成立才认：①命中已知基金代码表 `KNOWN_FUND_CODES`（019441/019442/019172/017641/040046/006373/016452，BOOS 持仓与常提的几只）；②原话里出现了基金名；③代码前后 12 字窗口内有基金语境词（基金/代码/定投/申购/赎回/净值/持仓）。
- **回归测试**：`test_d3_room_number_and_amount_are_not_funds`、`test_d3_digits_inside_longer_number_are_not_funds`、`test_d3_known_fund_code_recognized_without_context`、`test_d3_code_with_fund_name_recognized`、`test_d3_unknown_code_with_fund_context_recognized`、`test_d3_unknown_code_without_context_rejected`。

## D4 单字联系人子串误认

- **毛病**：联系人名单纯子串匹配——「李斌」里的「斌」被认成联系人斌，单字名（斌、忱）都有此风险。
- **修法**：新增 `_contact_mentioned(text, name)`——多字名照旧子串认；单字名逐位置检查，前一个字是常见姓氏（`_COMMON_SURNAMES`）的位置跳过（判为更长人名的子串），其余位置出现一次即认。`extract_entities_free` 的联系人循环改走它。
- **回归测试**：`test_d4_single_char_name_inside_longer_name_rejected`、`test_d4_single_char_name_after_surname_rejected`、`test_d4_single_char_name_standalone_recognized`、`test_d4_multi_char_names_still_substring_matched`。

## D5 快照版本号只写不验＋「原话不进图」口径不符

- **选择**：两条都按「改校验/改表述、不动数据」落实。
- 版本号：选「读时校验、不符重建」——`load()` 增加 `payload["version"]!= GRAPH_VERSION` 即返回 False（缺版本号同样拒），调用方原有的「读失败从账本重建」路径接住。理由：快照本来就是可重建的索引，拒读零数据风险；反之静默按新格式读旧快照才会出真问题。
- 原话口径：选「按实际行为改表述」——存储行为不动（短标题仍是原话前 15 字截断）；把文件头与 `_memory_title` 上方注释里「原话不进图」的说法改成与实现一致的「图里不存原话全文；记忆节点 text 是原话前 15 字短标题（就是原话的前 15 字，不是另写的话）」，并注明别按「图里绝无原文」做隐私判断。
- **回归测试**：`test_d5_snapshot_version_mismatch_rejected`、`test_d5_snapshot_missing_version_rejected`、`test_d5_snapshot_current_version_loads`。

## 测试数字（亲跑，解释器.venv/bin/python，工作树无.env、全程 tmp/内存、无真实调用）

| 跑法 | 结果 |
|---|---|
| 定向（新增回归） | **23 passed**（修前 15 failed / 8 passed） |
| 相关套件（回归 + graph2 + sqlite_store + conversation + conversation_summary + decay_validate + memory_tools） | **218 passed，17 skipped** |
| 全套 | **1816 passed，2 failed，57 skipped，2 xfailed** |

全套 2 条失败定性：`tests/test_healthcheck_integration.py::test_proposer_executor_produces_proposal` 与 `::test_models_adapter_probe_uses_chat_ledger`——已在临时 worktree 拿未改动的 main `52a611b` 对照跑，同两条同样红，属基线既有失败，与本次改动无关（healthcheck 集成，与图谱代码无交集）。

## 遗留

- `MemoryGraph.ppr()` 死代码未动（BOOS 未拍板清理，不在本分支范围）。
- D1 的失效时间占位 `INVALID_TS_UNKNOWN` 只在「账本事件时间缺失且边无 valid_at」时才会出现，现行重建路径总有事件时间，属防御性兜底；`edges_at` 按时间点回查时对它按「时间未知」理解，不要拿它比大小（常量旁已注明）。
- D4 的姓氏表是常见姓氏集合：单字名若跟在生僻姓氏后（如「仉斌」）仍可能误认，属启发式边界，已知且接受。
- 本分支未合并、未部署：按老流程等笔记本沙盒测试＋BOOS 点头。
