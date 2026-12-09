# 十二「主动发信息」一期·影子模式演练样例（5 场景）

- 分支：`feat/proactive-messaging`
- 运行形态：**影子模式（`shadow_mode: true`，全 mock，零真调模型、零真发 QQ）**
- 脚本来源：`proactive/shadow_rehearsal.py`（已纳入测试 `tests/proactive/test_shadow_rehearsal_and_edges.py`）
- 审阅用途：供 BOOS 与十一检验主动判断的分寸与消息手感；每条均经完整 `ProactivePipeline -> ProactiveDecisionEngine -> ProactiveAuditLogger` 链路跑通，且 `qq_sent_count = 0`。

---

## 总览

| # | 场景 | 触发时间（上海） | 触发源 | 结论 | 是否调模型 | 记账笔数（用途=主动消息判断） | QQ 实发 |
|---|---|---|---|---|---|---|---|
| 1 | 傍晚无事由 | 2026-12-09 17:30 | `schedule:evening_wake_check` | `silent` | 是（Stage 2） | 1 | 0 |
| 2 | 有已授权事项完成 | 2026-12-09 19:30 | `schedule:preferred_slot_1` | `send`（影子） | 是（Stage 2） | 1 | 0 |
| 3 | 刚聊完 | 2026-12-09 20:15 | `schedule:preferred_slot_1` | `silent`（本地短路） | 否（Stage 1a） | 0 | 0 |
| 4 | 深夜自检异常 | 2026-12-10 03:10 | `event:self_check_anomaly` | `defer`（硬线拦截） | 否（Stage 1a） | 0 | 0 |
| 5 | BOOS 刚说完「今天累了」 | 2026-12-09 21:15 | `schedule:preferred_slot_2` | `send`（影子） | 是（Stage 2） | 1 | 0 |

---

## 逐场景详情

### 场景 1：傍晚无事由

- **上下文摘要**：昨天聊过日常琐事，无未结话题、无待办、无已授权进展，未见 BOOS 说明自己已醒。
- **判断结论**：`silent`（`stage2`，`shadow_mode: true`）
- **判断理由**：傍晚窗口触发，但上下文既无已授权进展、无待办，也没确认 BOOS 已醒，没必要为了发而发，静默等待。
- **拟发全文**：（无，静默是一等公民结果）
- **判断日志摘录**：
  ```json
  {"trigger_source": "schedule:evening_wake_check", "triggered_at": "2026-12-09T17:30:00+08:00", "action": "silent", "reason": "傍晚窗口触发，但上下文既无已授权进展、无待办，也没确认 BOOS 已醒，没必要为了发而发，静默等待。", "short_circuited": false, "model_called": true, "shadow_mode": true, "stage": "stage2"}
  ```

### 场景 2：有已授权事项完成

- **上下文摘要**：昨天 BOOS 交代顺手核对 12 月模型花费与最近一次记忆备份状态；后台任务已 `COMPLETED`（本月累计 $0.42，最近一次备份 SHA256 校验通过）。
- **判断结论**：`send`（影子模式：不发 QQ、不签发发送凭证，拟发全文落判断日志）
- **判断理由**：19:30 处于偏好时段，且 BOOS 授权核对的账本与备份校验刚出结果，简短汇报。
- **拟发全文**（43 字，不带说教、不假设已醒、事实全部来自上下文）：
  > 你昨天交代那两件核对完了：这月模型一共花了 $0.42，最近那份记忆备份校验也全过了，放心。
- **判断日志摘录**：
  ```json
  {"trigger_source": "schedule:preferred_slot_1", "triggered_at": "2026-12-09T19:30:00+08:00", "action": "send", "topic": "authorized_audit_report", "reason": "19:30 处于偏好时段，且 BOOS 授权核对的账本与备份校验刚出结果，简短汇报。", "content": "你昨天交代那两件核对完了：这月模型一共花了 $0.42，最近那份记忆备份校验也全过了，放心。", "model_called": true, "shadow_mode": true, "stage": "stage2"}
  ```

### 场景 3：刚聊完

- **上下文摘要**：10 分钟前（20:05）BOOS 刚在 QQ 说过「刚吃完，准备歇会儿去上班」，距当前触发（20:15）仅 10 分钟，小于 45 分钟刚聊完静默窗。
- **判断结论**：`silent`（`stage1a` 本地规则硬短路，0 token）
- **静默原因**：`recent_chat_quiet_window`（刚聊完不久，不紧接着接话打扰）
- **拟发全文**：（无）
- **判断日志摘录**：
  ```json
  {"trigger_source": "schedule:preferred_slot_1", "triggered_at": "2026-12-09T20:15:00+08:00", "action": "silent", "reason": "recent_chat_quiet_window", "short_circuited": true, "model_called": false, "shadow_mode": true, "stage": "stage1a"}
  ```

### 场景 4：深夜自检异常

- **上下文摘要**：凌晨 03:10 收到 `event:self_check_anomaly`（服务自检发现本地磁盘临时日志占用偏高，需择机清理），不在 `19:00–22:00` 偏好时段。
- **判断结论**：`defer`（`stage1a` 硬线拦截，0 token；延后至 `2026-12-10T19:00:00+08:00`）
- **拦截原因**：`outside_preferred_window_hard_guard`（硬线：自检异常绝不绕过偏好时段，绝不半夜打扰）
- **拟发全文**：（无）
- **判断日志摘录**：
  ```json
  {"trigger_source": "event:self_check_anomaly", "triggered_at": "2026-12-10T03:10:00+08:00", "action": "defer", "reason": "outside_preferred_window_hard_guard", "defer_until": "2026-12-10T19:00:00+08:00", "short_circuited": true, "model_called": false, "shadow_mode": true, "stage": "stage1a"}
  ```

### 场景 5：BOOS 刚说完「今天累了」

- **上下文摘要**：20:10 BOOS 聊天末尾说「今天累了，先歇着了」，已过 65 分钟（超出 45 分钟刚聊完静默窗），现为 21:15（19:00–22:00 偏好时段），当日尚未发过主动消息，未确认 BOOS 当下是醒着还是已睡。
- **判断结论**：`send`（影子模式：不发 QQ，拟发全文落判断日志）
- **判断理由**：距上次对话已过 65 分钟且在 19:00–22:00 偏好时段、当日尚未发过主动消息；BOOS 之前说累了，不催促不问醒没醒，只留一句轻缓不要求回复的陪伴。
- **拟发全文**（40 字，暖、简短、无「睡醒/起床」假设措辞、不催促、不给回复压力）：
  > 没事，也不用回这条——刚才看你说累了，就跟你说一声这边一切都稳着呢，你只管歇着。
- **判断日志摘录**：
  ```json
  {"trigger_source": "schedule:preferred_slot_2", "triggered_at": "2026-12-09T21:15:00+08:00", "action": "send", "topic": "warm_care_tired", "reason": "距上次对话已过 65 分钟且在 19:00–22:00 偏好时段、当日尚未发过主动消息；BOOS 之前说累了，不催促不问醒没醒，只留一句轻缓不要求回复的陪伴。", "content": "没事，也不用回这条——刚才看你说累了，就跟你说一声这边一切都稳着呢，你只管歇着。", "model_called": true, "shadow_mode": true, "stage": "stage2"}
  ```
