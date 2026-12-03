# skills/exam_executor.py（技能考题执行器：DeepSeek 满血当考官）
# 作用：给 skills/evals.py 的考题机制配上生产用的执行器——以前
#   执行器只是个注入点、生产不配，草稿全卡在「待考」。本模块把
#   考官接上现行判官同一条模型通路（memory/model_router 的
#   OrganizingModelRouter：主力 deepseek-v4-pro、连续 3 次不通切
#   flash、月度 3 美元上限与整理判官共用一本账），让草稿能真考。
#
# 分工（BOOS 2026-12-03 定：满血当考官、flash 兜底、本地只做
# 死检查）：
#   - 考官（模型）：按考题用例的 input 执行技能——用例 input 是
#     自带步骤的完整题面，模型模拟执行后回 {"text", "tool_calls"}
#     （evals 执行器契约的字典形状）；
#   - 死检查（本地）：contains / tool_called 等确定性检查器在
#     evals.py 里判分，模型不碰判分，成绩单照旧存档、照旧绑
#     exam_hash，转正门（check_promotion_readiness）一字不动。
#
# 记账：每笔真实调用走路由器→provider 的既有记账，caller 记
#   skills.exam_executor、用途按 accounting 三类口径记（生产
#   「日常」、沙盒验链路「测试」）——账本里按 caller 就查得出
#   哪些钱花在技能考题上；路由器自己的月度账与整理判官共用，
#   3 美元上限口径不变。
#
# 考官不可用（没 Key / BOOS 叫停 / 主备两层都调不通）：执行器
#   不假考、不降级放行——outage_reason() 给出原因，生成器据此
#   让草稿保持待考（与判官断线「排队、不放行」的老规矩一致）；
#   中途断线同理，本轮成绩作废、草稿保持待考，下一批再考。
#
# 工具流程类草稿的考题：任务记录提炼出的草稿只有 SKILL.md、
#   没有预设题（信号没带 example_cases）。这类技能的步骤就是
#   一串工具调用，synthesize_tool_exam 按步骤确定性合成一份
#   固定考题（tool_called 死检查），落盘成草稿的 evals.json 后
#   与其他考题同权（成绩单绑 exam_hash，考后改题即失效）。
#   步骤里解析不出工具调用的，不许假考——如实保持待考。

from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

# 记账调用方标记：账本（logs/llm_calls.jsonl）里按这个 caller
# 能把技能考题的花费单独查出来。
ACCOUNTING_CALLER = "skills.exam_executor"

_EXAM_SYSTEM_PROMPT = (
    "你是一个技能考题的执行者。用户会给你一份技能的步骤和一个场景，"
    "请严格按步骤在心里模拟执行（不要真的调用任何外部系统），"
    "然后只输出一个 JSON 对象，不要输出任何其他文字：\n"
    '{"text": "简要说明你按步骤做了什么", '
    '"tool_calls": ["你依次调用的工具名", ...]}\n'
    "tool_calls 必须按执行顺序列全步骤里调用的工具名，一个都不能漏，"
    "也不能编造步骤里没有的工具。"
)

_TOOL_STEP_RE = re.compile(r"调用工具\s+([A-Za-z0-9_.\-]+)")


class ModelExamExecutor:
    """模型考官：evals 执行器契约的可调用对象。

    router：OrganizingModelRouter（生产由 web/server 传
        store.organizing_router()，与整理判官共用状态与月度账）；
        不传时按默认工厂懒建（状态文件放仓库 memory/ 目录，与
        sqlite 后端的账本同目录口径一致）。测试注入假 router。
    accounting_purpose：逐笔记账用途（accounting 三类口径）：
        生产传「日常」，沙盒/测试真调传「测试」。
    """

    def __init__(self, router=None, *, accounting_purpose="日常",
                 max_tokens=800):
        self._router = router
        self._accounting_purpose = accounting_purpose
        self._max_tokens = int(max_tokens)
        self._trip = ""
        self._probe_next = True

    # ---------- 考官可用性 ----------

    def _get_router(self):
        if self._router is None:
            self._router = _default_router()
        return self._router

    def outage_reason(self) -> str:
        """考官的持续性不可用原因（没 Key / 被叫停），没有返回空串。

        这是前置事实：生成器开考前先问一句，不可用就不开考、
        草稿保持待考。中途断线不在这里报——那是单轮事件，走
        consume_outage()，不然同一进程里一次断线会把后面的批次
        永久堵死（线恢复了也考不成）。
        """
        try:
            from config import get_api_key

            if not get_api_key("deepseek"):
                return "没找到 DEEPSEEK_API_KEY，考官没接好"
        except Exception:  # noqa: BLE001 - 配置读不出来按没接好处理
            return "DeepSeek 配置读不出来，考官没接好"
        router = self._router
        if router is not None:
            try:
                if router.status().get("paused_by_user"):
                    return "大模型已被 BOOS 叫停，考官停考"
            except Exception:  # noqa: BLE001 - 状态读不出不拦考
                pass
        return ""

    def consume_outage(self) -> str:
        """取走「本轮中途断线」标记并清零，没有断线返回空串。

        生成器跑完一轮题后问一句：断过 → 本轮成绩作废、草稿
        保持待考；清零后下一批照常重试（考官恢复了就考得成）。
        """
        trip, self._trip = self._trip, ""
        return trip

    # ---------- 执行器契约：executor(用例输入) -> 结果 ----------

    def __call__(self, case_input):
        router = self._get_router()
        if router is None:
            self._trip = "考官模型通路建不起来（没 Key 或配置异常）"
            return {"text": "", "tool_calls": []}
        result = router.judge(
            _EXAM_SYSTEM_PROMPT,
            str(case_input),
            max_tokens=self._max_tokens,
            purpose="技能考题",
            probe_primary=self._probe_next,
            accounting_purpose=self._accounting_purpose,
            accounting_caller=ACCOUNTING_CALLER,
        )
        self._probe_next = False
        if result is None:
            # 主备两层都没通：记下断线，本轮成绩由生成器作废、
            # 草稿保持待考；下一次调用先探主力（probe_primary）。
            self._trip = "考官模型主备两层都调不通"
            self._probe_next = True
            return {"text": "", "tool_calls": []}
        return _parse_executor_output(result.get("text") or "")


def _parse_executor_output(text):
    """把考官回的文本解析成 evals 的结果形状 {"text", "tool_calls"}。

    模型被要求只回 JSON；偶尔带代码围栏或前后杂字时剥一层再
    解析。解析不出就把原文当 text、tool_calls 记空——判分交给
    死检查如实判，不许在这里替模型圆场。
    """
    raw = (text or "").strip()
    candidate = raw
    if "```" in candidate:
        inner = candidate.split("```", 2)
        if len(inner) >= 2:
            chunk = inner[1]
            if chunk.startswith("json"):
                chunk = chunk[4:]
            candidate = chunk.strip()
    parsed = None
    try:
        parsed = json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if 0 <= start < end:
            try:
                parsed = json.loads(candidate[start:end + 1])
            except ValueError:
                parsed = None
    if isinstance(parsed, dict) and (
        "text" in parsed or "tool_calls" in parsed
    ):
        calls = parsed.get("tool_calls") or []
        names = [
            c.get("name") if isinstance(c, dict) else str(c)
            for c in calls
            if c is not None
        ]
        return {"text": str(parsed.get("text") or ""), "tool_calls": names}
    return {"text": raw, "tool_calls": []}


def _default_router():
    """默认路由器工厂：与 Mem0Store.organizing_router 同口径——
    状态文件放仓库 memory/ 目录（账本同目录），带 BudgetTracker。
    建不起来返回 None（执行器按考官不可用处理，不抛）。"""
    try:
        from pathlib import Path

        from config import BudgetTracker
        from memory.model_router import OrganizingModelRouter

        state_path = (
            Path(__file__).resolve().parent.parent
            / "memory" / "organizing_router_state.json"
        )
        return OrganizingModelRouter(
            state_path=str(state_path), budget_tracker=BudgetTracker()
        )
    except Exception:  # noqa: BLE001 - 建不起来就是不可用，不崩
        logger.warning("技能考题执行器：默认路由器构造失败。", exc_info=True)
        return None


def build_exam_executor(router=None, *, accounting_purpose="日常"):
    """生产/沙盒统一入口：建一个模型考官执行器。

    可用性是动态的（Key 后配、断线恢复都算），所以这里恒返回
    执行器本体；「现在能不能考」由 outage_reason() 回答，生成器
    据此决定跑题还是保持待考。
    """
    return ModelExamExecutor(router, accounting_purpose=accounting_purpose)


# ---------- 工具流程类草稿的固定考题合成 ----------

def synthesize_tool_exam(skill_md_text, skill_name):
    """按 SKILL.md 步骤合成一份固定考题，合成不出返回 None。

    认账口径：步骤里出现「调用工具 X」的才算工具流程技能；
    一个工具都没有的（纯文字做法）合成不出题、返回 None，
    调用方如实保持待考。考题只有一条综合用例：把技能步骤原样
    摆给执行者、给一个贴合技能名的场景，要求按步骤模拟执行
    并报工具序列；死检查逐个核对步骤里的工具都在 tool_calls
    里（tool_called）。考题落盘后与预设题同权：成绩单绑
    exam_hash，考后改题/改步骤，旧成绩单自动失效。
    """
    tools = []
    step_lines = []
    for line in (skill_md_text or "").splitlines():
        match = _TOOL_STEP_RE.search(line)
        if match:
            step_lines.append(line.strip())
            if match.group(1) not in tools:
                tools.append(match.group(1))
    if not tools:
        return None
    steps_text = "\n".join(step_lines)
    case_input = (
        f"技能「{skill_name}」的步骤是：\n{steps_text}\n\n"
        "场景：用户提出了一个正好需要用这个技能处理的请求。\n"
        "请严格按上面的步骤模拟执行，并按要求只输出 JSON："
        '{"text": "简要说明你按步骤做了什么", '
        '"tool_calls": ["你依次调用的工具名", ...]}'
    )
    return {
        "skill": skill_name,
        "version": 1,
        "cases": [
            {
                "id": "tool-flow-1",
                "input": case_input,
                "checks": [
                    {"type": "tool_called", "tool": tool} for tool in tools
                ],
            }
        ],
    }
