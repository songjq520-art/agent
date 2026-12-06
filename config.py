# config.py（项目配置模块）
# 作用：所有配置集中在这里，不要把配置分散到各个文件里。
# 原理：其他模块（main.py、router.py、providers/muse.py）都从这里读配置，
#       以后改模型、改预算、换主控，只改这一个文件。
# 关系：config.py 是“总开关”，main.py 启动时先读它，router.py 按它分配模型。

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path


def load_env_file(env_path=None):
    """读取 .env 文件（环境变量文件），只用 Python 自带库，不加 dotenv 依赖。

    参数 env_path：.env 文件路径，不传时默认读 config.py 同目录下的 .env。
    解析规则：忽略空行和以 # 开头的注释行；支持可选的 "export " 前缀；
    按第一个 = 分割键和值；值去掉首尾空格，并去掉一层单引号或双引号；
    用 os.environ.setdefault 写入，不覆盖已有的环境变量。
    文件不存在时什么也不做，不报错。
    """
    path = Path(env_path) if env_path else Path(__file__).parent / ".env"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


# 程序启动时自动读取项目根目录的 .env 文件（如果有的话）。
load_env_file()

# ---------- 模型配置 ----------
# MODEL_CONFIG（模型配置）：每个模型一个条目。
#   model：官方模型名；enabled：是否启用；base_url：接口地址；
#   price：每百万 Token 的价格（美元），仅用于本地记账，以官方定价页为准。
#   注意：gpt / gemini / grok 的 model 先留空（None），不要猜测官方模型名，
#         等真正接入时再按官方文档填写。
MODEL_CONFIG = {
    "muse": {
        "model": "muse-spark-1.3",  # Muse Spark 1.3，官方推荐新工作使用
        "enabled": True,  # 已启用，作为工作模型保留
        "base_url": "https://api.meta.ai/v1",  # Meta Model API 官方地址
        # 以下价格是 Muse Spark 1.3 Standard mode（标准模式）的官方价格
        # （2026-11-05 核实，以官方定价页为准）。
        # 注意：Contributor 版（贡献者模式）价格不同（输入 $0.10、缓存输入 $0.002、
        # 输出 $0.20），本项目不用 Contributor，只用 Standard mode。
        "price_input_per_1m": 1.25,   # 每百万普通输入 Token $1.25
        "price_output_per_1m": 4.25,  # 每百万输出 Token $4.25
        "price_cached_input_per_1m": 0.15,  # 每百万缓存输入 Token $0.15
    },
    "deepseek": {
        # DeepSeek V4.1 Flash：Provider 没指定模型时的兜底默认。
        # 注意别误读成「聊天默认走 Flash」——聊天主路由由
        # tools/model_router.py 按难易分：难问题走下面的
        # deepseek-v4-pro、日常才走 Flash，生产多数轮次实际用 Pro。
        "model": "deepseek-flash",
        "enabled": True,  # 已启用
        "base_url": "https://api.deepseek.com",  # DeepSeek 官方地址（OpenAI 兼容格式）
        # 以下价格是 DeepSeek 闲时（Off-peak）价
        # （2026-11-06 核实，以 DeepSeek 官方定价页为准）。
        # 注意：高峰时段（北京时间周一至周五 09:00–12:00、14:00–18:00）
        # 价格是闲时的 2 倍，本地按闲时价记账，高峰时实际成本可能高于
        # 本地记录，实际费用以 DeepSeek 官方后台为准。
        "price_input_per_1m": 0.15,   # 每百万普通输入 Token $0.15（闲时）
        "price_output_per_1m": 0.60,  # 每百万输出 Token $0.60（闲时）
        "price_cached_input_per_1m": 0.003,  # 每百万缓存输入 Token $0.003（闲时）
        # 切换到 Pro 模型时用的名字和价格（约 Flash 的 4 倍，闲时价）。
        # 切换方法：建 DeepSeekProvider 时传 model="deepseek-v4-pro"，
        # 或在 config.py 里把上面 "model" 一行改成 "deepseek-v4-pro"。
        "model_pro": "deepseek-v4-pro",  # DeepSeek V4 Pro
        "price_input_per_1m_pro": 0.66,   # 每百万普通输入 Token $0.66（闲时）
        "price_output_per_1m_pro": 1.98,  # 每百万输出 Token $1.98（闲时）
        "price_cached_input_per_1m_pro": 0.022,  # 每百万缓存输入 Token $0.022（闲时）
    },
    "gpt": {
        "model": None,  # 未来主控，待接入，模型名按官方文档填写
        "enabled": False,
        "base_url": None,
        "price_input_per_1m": None,
        "price_output_per_1m": None,
        "price_cached_input_per_1m": None,
    },
    "gemini": {
        "model": None,  # 待接入
        "enabled": False,
        "base_url": None,
        "price_input_per_1m": None,
        "price_output_per_1m": None,
        "price_cached_input_per_1m": None,
    },
    "grok": {
        "model": None,  # 待接入
        "enabled": False,
        "base_url": None,
        "price_input_per_1m": None,
        "price_output_per_1m": None,
        "price_cached_input_per_1m": None,
    },
}

# DEFAULT_MODEL（默认模型）：没有特别指定时用哪个模型。
DEFAULT_MODEL = "deepseek"

# CONTROLLER（主控模型）：负责理解任务、制定计划、协调其他模型。
# DeepSeek 是第一任主控候选（见 PROJECT_PRINCIPLES.md），负责任务分配、
# 模型调度、信息传递、总结。这只是一个“角色名”，不是写死在代码里的控制逻辑。
# 以后想换主控（例如换成 GPT），只改这一行，其他模块不用重写。
# GPT 是远期主控候选，目前不接入。
CONTROLLER = "deepseek"  # 第一任主控

# SEMANTIC_JUDGE（语义判官配置，2026-11-22 混合法，BOOS 定）：
#   程序判不定的记忆语义问题（推不出槽位的偏好、纠正候选分不清等）
#   问大模型判官。判官是“判官”不是“主控”：什么情况下问、问不问，
#   由十二本地程序按程序算出的触发条件决定（见
#   memory/sqlite_store.py 的 _needs_semantic_judge），模型只负责判。
#   provider / model 都能换：改这里（或环境变量 SHIER_JUDGE_PROVIDER /
#   SHIER_JUDGE_MODEL）就能换模型，不用改判断代码；现在只有 deepseek
#   接上了（默认 deepseek-flash，便宜又快），gpt / gemini / grok
#   接上后（MODEL_CONFIG 里 enabled=True、model 填好、Key 到位）
#   在这里改个值就能切过去。没接好的模型会被判官分发层拒绝，
#   调用方按程序 fallback 走，不崩。
SEMANTIC_JUDGE = {
    "provider": os.environ.get("SHIER_JUDGE_PROVIDER", "deepseek"),
    "model": os.environ.get("SHIER_JUDGE_MODEL", "deepseek-flash"),
    # 单次判断的输出上限（Token）：判官只回一行 JSON，300 足够，
    # 也把输出成本封顶（flash 输出 $0.60/M，300 Token 约 $0.0002）。
    "max_tokens": 300,
}

# ORGANIZING_JUDGE（整理记忆判官的主备配置，2026-12-01 工具层块
# 顺带项：原来写死在 memory/model_router.py 的模块常量，搬到这里
# 集中管，行为与默认值与原来严格一致）：
#   primary_model：主力判官（默认 deepseek-v4-pro，满血版）；
#   fallback_model：备选第一层（默认 deepseek-flash），主力连续
#     failures_to_fallback 次调不通就切过去；
#   monthly_cap_usd：每月大模型花费上限（默认 3 美元，超了只提醒、
#     不断服务，BOOS 2026-11-19 定）。
#   换模型改这里或设环境变量，不用改 model_router.py 的判断代码。
#   取值校验（letter36 评审 F18）：环境变量显式设了坏值——模型名
#     为空、failures_to_fallback < 1、monthly_cap_usd 非正数或
#     NaN/inf、数字写成非数字——直接抛 ValueError 明确报错，
#     不许静默带病运行（空模型让路由恒失败、阈值 0 让主力一次
#     失败就被跳过、NaN 上限让“花超了”比较恒 False、超预算
#     提醒永不触发）。没设环境变量时用默认值，行为与原来一致。
def _organizing_judge_config():
    def _int_env(name, default):
        raw = os.environ.get(name, "")
        if not raw.strip():
            return default
        try:
            return int(raw)
        except ValueError:
            raise ValueError(
                f"环境变量 {name} 必须是整数，现在是 {raw!r}。"
            ) from None

    def _float_env(name, default):
        raw = os.environ.get(name, "")
        if not raw.strip():
            return default
        try:
            return float(raw)
        except ValueError:
            raise ValueError(
                f"环境变量 {name} 必须是数字，现在是 {raw!r}。"
            ) from None

    def _model_env(name, default):
        value = os.environ.get(name, default).strip()
        if not value:
            raise ValueError(f"环境变量 {name} 是空的——模型名不许为空。")
        return value

    failures_to_fallback = _int_env("SHIER_ORGANIZER_FAILURES_TO_FALLBACK", 3)
    if failures_to_fallback < 1:
        raise ValueError(
            "环境变量 SHIER_ORGANIZER_FAILURES_TO_FALLBACK 必须 ≥ 1，"
            f"现在是 {failures_to_fallback}。"
        )
    monthly_cap_usd = _float_env("SHIER_ORGANIZER_MONTHLY_CAP_USD", 3.0)
    if not math.isfinite(monthly_cap_usd) or monthly_cap_usd <= 0:
        raise ValueError(
            "环境变量 SHIER_ORGANIZER_MONTHLY_CAP_USD 必须是正数，"
            f"现在是 {monthly_cap_usd}。"
        )
    return {
        "primary_model": _model_env(
            "SHIER_ORGANIZER_PRIMARY_MODEL", "deepseek-v4-pro"
        ),
        "fallback_model": _model_env(
            "SHIER_ORGANIZER_FALLBACK_MODEL", "deepseek-flash"
        ),
        "failures_to_fallback": failures_to_fallback,
        "monthly_cap_usd": monthly_cap_usd,
    }


ORGANIZING_JUDGE = _organizing_judge_config()

# ---------- 预算配置 ----------
MONTHLY_BUDGET_USD = 5.0  # 每月工具账本预算：5 美元（BOOS 2026-11-11 定：只算工具的钱）
BUDGET_WARN_RATIO = 1.0  # 到预算 100%（$5）时才提醒，永不自动停（BOOS 2026-11-08 定）
# USD_CNY_RATE（美元兑人民币汇率）：显示和汇报一律用人民币（BOOS 2026-11-11 定）。
# 2026-11-11 实查约 1 美元 = 6.67 人民币，$5 工具预算显示为约 ¥33.35。
# 汇率会动，这里只是一个显示用的换算数，不参与美元记账；汇率明显变了就改这里。
USD_CNY_RATE = 6.67
# TOOL_BUDGET_CAP_CNY：$5 工具预算按上面汇率换算的人民币数（显示用）。
# MAX_OUTPUT_TOKENS（输出上限，单位 Token）：一次回答最多输出 4096 Token。
# 2026-11-13 从 2048 放到 4096（BOOS 批准，原则同步改）：长回答、长代码
# 不再被拦腰截断；平时短回答用不上这个上限，多花的钱只在长回答上。
# 这个值既是调用前费用预估用的输出量，也是请求里实际传给 API 的
# max_tokens 上限；输出成本上限 = 4096/1e6*4.25 美元。
# 注意：预估仍是粗略估算，不能保证单次请求绝对不超支。
MAX_OUTPUT_TOKENS = 4096
# 提醒：这是 Agent 自身的限制，不代表服务商账单的绝对上限，
#       还要关注各模型官方后台的消费情况（Muse 看 Meta 后台，DeepSeek 看 DeepSeek 后台）。

# Token / 成本记录开关
RECORD_USAGE = True  # 是否记录每次调用的 Token 和成本


def get_api_key(provider: str):
    """从环境变量读取 API Key（接口密钥）。

    参数 provider：模型名。Muse 优先读官方变量名 MODEL_API_KEY，
    没有再读旧名 MUSE_API_KEY（兼容用）；DeepSeek 读官方变量名
    DEEPSEEK_API_KEY（DeepSeek 官方文档示例用的就是这个名字）；
    其他模型仍按 {PROVIDER}_API_KEY 读。
    原理：只用 os.environ.get（读环境变量），绝不把 Key 写进代码里。
    """
    if provider == "muse":
        # 官方变量名优先，旧名兼容：两个都填时以 MODEL_API_KEY 为准。
        return os.environ.get("MODEL_API_KEY") or os.environ.get("MUSE_API_KEY")
    env_name = f"{provider.upper()}_API_KEY"
    return os.environ.get(env_name)


def get_model_status():
    """返回每个模型的状态：是否启用、有无 Key、模型名。

    供 main.py 启动时检查和展示，不做任何真实调用。
    """
    status = {}
    for name, cfg in MODEL_CONFIG.items():
        status[name] = {
            "model": cfg["model"],
            "enabled": cfg["enabled"],
            "has_api_key": bool(get_api_key(name)),
        }
    return status


def _write_llm_ledger(**kwargs):
    """把一笔大模型调用转写到持久账本（accounting.py 的 llm_calls.jsonl）。

    BudgetTracker 的逐笔 records 只留最近 500 笔、还随月份清零，逐笔
    账要靠 accounting 的 append-only 账本才一笔不丢（见 accounting.py
    文件头）。这是旁路记账：accounting 导入失败或写失败都只打印提醒，
    绝不影响 BudgetTracker 原有的返回值与行为；漏记的笔会在月度
    自对账时以「总额对不上」的形式被发现。
    """
    try:
        import accounting

        accounting.record_call(**kwargs)
    except Exception as exc:  # 旁路记账坏了也不能连累预算账
        print(f"【记账提醒】持久账本转写失败：{exc}。预算账不受影响，月度对账会发现差额。")


class BudgetTracker:
    """预算跟踪器（简单版，不要过度设计）。

    作用：分两个账本记本月成本——工具账本（tool）和聊天账本（chat）；
    工具账本到 5 美元（100%）提醒一次，永不自动停；聊天账本只记数、
    不设限、不提醒（BOOS 2026-11-11 定）。只有预算文件损坏时才拦住
    付费调用（BOOS 2026-11-08 定的新规矩）。
    按轮次算账（BOOS 2026-11-11 定）：一轮对话里调了工具，从第一次
    发工具请求到最后回答，整轮的输入和输出都算工具账本；没调工具的
    整轮算聊天账本；记忆提取算聊天账本。调用方在记账时传 ledger 参数
    打标签（"tool" 或 "chat"，默认 "chat"）。
    原理：累计成本存在本地文件 logs/budget_usage.json（JSON 格式），
          这个文件会被 .gitignore 忽略，不上传到 GitHub。
          文件里还有 month（月份，YYYY-MM）、unknown_cost（成本未知标记）、
          cost_by_model（按模型小计，例如 {"deepseek-flash": 0.01}）、
          tool_cost_usd / chat_cost_usd（两账本小计）和 records
          （每笔记录：时间、模型、账本、task_id、trace_id、Token 数、
          成本，最新 500 笔）字段，跨月时累计和小计一起自动重置为 0，
          但 unknown_cost 不会因跨月自动清除——只有人工核对过官方后台
          后才能清除（见 clear_unknown_cost）。
          提醒只看工具账本 tool_cost_usd，小计只是明细。
          旧文件（2026-11-11 分账之前混着记的）没有两账本字段时不算损坏，
          两账本从 0 开始，旧的总数 total_cost_usd 原样保留、不追溯拆分。
    注意：cost 为 None（模型没返回 usage，成本未知）时，不计入累计，不编造，
          但会把 unknown_cost 标记为 True 并提醒，不拦后续调用，等人工核对。
          推理 Token 已含在 completion_tokens 里，按输出价算一次就行，
          不要重复加（见 providers/deepseek.py）。
    安全规则：预算文件损坏、无法解析或关键字段缺失时，不会自动初始化为
          正常可调用状态，而是进入安全暂停状态（corrupted=True），
          原损坏文件会被保留、不被覆盖，只能人工检查修复后才能恢复。
    限制：本地预算只能记账和提醒，不能保证单次请求绝对不超支，
          实际费用以各模型官方后台为准
          （Muse 看 Meta 后台，DeepSeek 看 DeepSeek 后台）。
    人民币显示：记账一律用美元（服务商收美元），显示时按 USD_CNY_RATE
          换算成人民币（见 to_cny / budget_summary_cny）。
    """

    def __init__(self, file_path=None):
        # 默认存在项目根目录下的 logs/budget_usage.json
        self.file_path = Path(file_path) if file_path else Path(__file__).parent / "logs" / "budget_usage.json"
        self.total_cost_usd = 0.0
        self.tool_cost_usd = 0.0  # 工具账本：工具循环 + 工具相关翻译
        self.chat_cost_usd = 0.0  # 聊天账本：平时聊天 + 记忆提取（不设限）
        self.records = []  # 每笔记录（最新 500 笔），见 add_cost
        self.month = self.current_month()
        self.unknown_cost = False  # 是否有一次调用的成本未知（没返回 usage）
        self.cost_by_model = {}  # 按模型小计：{"deepseek-flash": 0.01}，只作明细，封顶只看总数
        self.corrupted = False  # 预算文件是否损坏/异常，损坏时暂停付费调用
        self.corruption_reason = ""  # 损坏原因，中文简短说明
        self._load()

    def current_month(self):
        """当前月份，格式 YYYY-MM，例如 2026-11。用于每月预算重置。"""
        return datetime.now().strftime("%Y-%m")

    def _check_month_rollover(self):
        """检查是否跨过自然月：是就只重置当月累计成本，并保存。

        安全规则：跨月只重置 total_cost_usd 和 month，绝对不清除
        unknown_cost（成本未知标记）。例如 11 月发生了一笔无法确定成本的
        调用，12 月不能因为月份变化就自动清除标记——必须等人工核对过
        官方后台的实际消费后，才能调用 clear_unknown_cost() 清除。
        按模型小计（cost_by_model）也是按月算的，跨月时和总数一起清零。
        每次判断预算或记账前都先调用它，所以程序一直运行、跨过自然月时
        也能重置，不只是在启动时检查一次。
        安全规则：预算文件损坏时直接返回，不重置、不保存、不清除任何状态。
        """
        if self.corrupted:
            return
        if self.month != self.current_month():
            self.total_cost_usd = 0.0
            self.tool_cost_usd = 0.0
            self.chat_cost_usd = 0.0
            self.cost_by_model = {}
            self.records = []
            # 注意：这里故意不碰 self.unknown_cost，保留未核对的未知成本标记。
            self.month = self.current_month()
            self._save()

    def _enter_corrupted(self, reason, total_cost_usd=0.0, month=None):
        """进入预算文件损坏的安全暂停状态。

        参数 reason：损坏原因（中文）；total_cost_usd：能读到的累计值，
        读不到时为 0，但不要把它当成可信值去调用；month：能读到的合法月份，
        读不到时为当前月，仅作显示。
        安全规则：只改内存状态，绝对不调用 _save() 覆盖原损坏文件；
        unknown_cost 设为 True，暂停后续付费调用。
        """
        self.corrupted = True
        self.corruption_reason = reason
        self.total_cost_usd = float(total_cost_usd)
        self.month = month or self.current_month()
        self.unknown_cost = True

    def _load(self):
        """从本地文件读出之前累计的成本，文件不存在就从 0 开始。

        关键字段（三个缺一不可，类型不对也算损坏）：
          month：YYYY-MM 格式字符串，月份 01-12；
          total_cost_usd：数字（int/float，不能是 bool/字符串）；
          unknown_cost：bool。
        cost_by_model（按模型小计）是可选字段：旧文件没有它时不算损坏，
        默认空字典；但如果写了却不是合法的“模型名 → 非负有限数字”字典，
        也算损坏，进入安全暂停状态。
        损坏、无法解析或关键字段缺失时，进入安全暂停状态（corrupted=True），
        原文件会被保留、不被覆盖，只能人工检查修复后才能恢复。
        旧文件缺少 month 字段时，也按关键字段缺失处理，不再“保留累计、
        只补月份并保存”。
        """
        if not self.file_path.exists():
            # 文件不存在是正常情况（第一次运行），从 0 开始。
            return
        try:
            raw_text = self.file_path.read_text(encoding="utf-8")
        except OSError:
            self._enter_corrupted("预算文件无法读取")
            return
        try:
            data = json.loads(raw_text)
        except ValueError:
            self._enter_corrupted("预算文件无法解析为 JSON")
            return
        if not isinstance(data, dict):
            self._enter_corrupted("预算文件内容不是 JSON 对象")
            return
        # 先保留能读到的值（仅作显示，不作为可信累计去调用）。
        raw_total = data.get("total_cost_usd")
        raw_month = data.get("month")
        # total_cost_usd 必须是有限数字：拒绝 bool、NaN、Infinity 和负数。
        total_is_valid = (
            isinstance(raw_total, (int, float))
            and not isinstance(raw_total, bool)
            and math.isfinite(raw_total)
            and raw_total >= 0
        )
        keep_total = raw_total if total_is_valid else 0.0
        keep_month = raw_month if isinstance(raw_month, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", raw_month) else None
        # 逐个检查关键字段，缺失或类型不对都算损坏。
        problems = []
        if not keep_month:
            problems.append("缺少 month 字段")
        if not total_is_valid:
            problems.append("total_cost_usd 非法（必须是大于或等于 0 的有限数字）")
        if not isinstance(data.get("unknown_cost"), bool):
            problems.append("缺少 unknown_cost 字段")
        # cost_by_model 是可选字段：没有时默认空字典；写了但格式不对也算损坏。
        raw_breakdown = data.get("cost_by_model", {})
        breakdown = {}
        if not isinstance(raw_breakdown, dict):
            problems.append("cost_by_model 不是 JSON 对象")
        else:
            for name, value in raw_breakdown.items():
                if not isinstance(name, str) or not (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    and value >= 0
                ):
                    problems.append("cost_by_model 里有非法值")
                    break
            else:
                breakdown = {name: float(value) for name, value in raw_breakdown.items()}
        # 两账本小计是可选字段（分账是 2026-11-11 新加的，旧文件没有）：
        # 没有时默认 0；写了但格式不对也算损坏。
        ledger_values = {}
        for key in ("tool_cost_usd", "chat_cost_usd"):
            raw_value = data.get(key, 0.0)
            if not (
                isinstance(raw_value, (int, float))
                and not isinstance(raw_value, bool)
                and math.isfinite(raw_value)
                and raw_value >= 0
            ):
                problems.append(f"{key} 非法（必须是大于或等于 0 的有限数字）")
            else:
                ledger_values[key] = float(raw_value)
        # 每笔记录是可选字段：没有时默认空列表；不是列表、或里面有非字典项也算损坏。
        raw_records = data.get("records", [])
        records = []
        if not isinstance(raw_records, list):
            problems.append("records 不是 JSON 数组")
        elif any(not isinstance(item, dict) for item in raw_records):
            problems.append("records 里有非对象项")
        else:
            records = raw_records[-500:]
        if problems:
            self._enter_corrupted(
                "预算文件" + "、".join(problems) + "或字段类型不对",
                total_cost_usd=keep_total,
                month=keep_month,
            )
            return
        self.total_cost_usd = float(raw_total)
        self.unknown_cost = bool(data["unknown_cost"])
        self.month = raw_month
        self.cost_by_model = breakdown
        self.tool_cost_usd = ledger_values.get("tool_cost_usd", 0.0)
        self.chat_cost_usd = ledger_values.get("chat_cost_usd", 0.0)
        self.records = records
        self._check_month_rollover()

    def _save(self):
        """把累计成本、月份和未知成本标记写回本地文件。

        安全保护：预算文件损坏时直接返回、不写文件，保证原损坏文件不被覆盖。
        """
        if self.corrupted:
            return
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.file_path.write_text(
            json.dumps(
                {
                    "month": self.month,
                    "total_cost_usd": round(self.total_cost_usd, 6),
                    "tool_cost_usd": round(self.tool_cost_usd, 6),
                    "chat_cost_usd": round(self.chat_cost_usd, 6),
                    "unknown_cost": self.unknown_cost,
                    "cost_by_model": {
                        name: round(value, 6) for name, value in self.cost_by_model.items()
                    },
                    "records": self.records[-500:],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def mark_unknown_cost(self, provider="", model="", purpose="日常", caller=""):
        """标记一次调用成本未知：只记标记、打印一次提醒，不拦后续调用，
        等人工核对过官方后台的实际消费后，再调 clear_unknown_cost() 清除。

        参数 provider / model / purpose / caller（可选）：这次未知调用
        是谁、哪个模型、什么用途、哪个调用方，转写到持久账本时用
        （见 _write_llm_ledger）；旧调用不传也能跑，记空字符串。
        预算文件损坏时不写文件（_save() 本身也会拦截），直接返回，
        持久账本也不写（损坏状态下不落任何账）。
        """
        if self.corrupted:
            return
        self._check_month_rollover()
        self.unknown_cost = True
        self._save()
        print("提醒：本次调用成本未知（模型没有返回 usage），请去官方后台核对实际消费。")
        _write_llm_ledger(
            provider=provider,
            model=model,
            cost_usd=None,
            purpose=purpose,
            caller=caller,
            status="unknown_cost",
        )

    def clear_unknown_cost(self):
        """清除未知成本标记：只有人工核对过官方后台的实际消费后才能调用。

        注意：这只是清除未知成本标记，不会补记那次未知调用的实际成本，
        那次成本请以官方后台为准，人工记下。
        安全规则：预算文件损坏时不允许通过代码清除，必须先人工检查并修复
        预算文件，否则会把未知成本标记悄悄清除。
        """
        if self.corrupted:
            raise RuntimeError("预算文件已损坏，不能通过代码清除，请先人工检查并修复预算文件")
        self._check_month_rollover()
        self.unknown_cost = False
        self._save()

    def add_cost(self, cost_usd, model=None, ledger="chat", task_id=None, trace_id=None, usage=None, estimated=False, purpose="日常", caller="", provider=""):
        """记一笔成本。cost 为 None 时不记，返回当前累计。

        参数 model：这次调用用的模型名（例如 "deepseek-flash"），
        传了就同时记到该模型的小计里；不传时只记总数（兼容旧调用）。
        参数 ledger：记到哪个账本，"tool"（工具循环 + 工具相关翻译）
        或 "chat"（平时聊天 + 记忆提取），默认 "chat"——普通聊天和
        记忆提取都是聊天账本；工具循环里每一轮都要显式传 ledger="tool"。
        参数 task_id / trace_id：这次调用属于哪个任务、哪次循环，
        用来把模型请求、工具请求、授权、执行结果和费用串起来查；
        没有时记空字符串。参数 usage：模型返回的 usage 字典
        （prompt_tokens / completion_tokens / cached_tokens），
        有就记进每笔记录里；没有（成本未知）时不记 Token 数。
        参数 estimated：True 表示这笔是估算（没有真实 usage），
        不能伪装成精确金额。
        参数 purpose / caller / provider（可选）：这笔调用的用途
        （"日常"/"测试"/"探针"）、调用方标识、服务商名，只用于转写
        持久账本（见 _write_llm_ledger），不影响预算账本身。
        注意：提醒只看工具账本 tool_cost_usd，小计只是明细；总数和
        小计之和可能不一致（例如直接调 add_cost 没传模型时），以总数为准。
        到 5 美元（100%）时打印一次提醒（只在工具账本刚跨过 5 美元那次打印，
        之后不再重复），不拦后续调用——请你自己决定是否继续。
        预算文件损坏时不记账、不写文件，直接返回当前累计（仅作显示）。
        """
        if self.corrupted:
            return self.total_cost_usd
        if ledger not in ("tool", "chat"):
            raise ValueError(f"未知的账本：{ledger}，只认 'tool'（工具）或 'chat'（聊天）。")
        self._check_month_rollover()
        if cost_usd is None:
            return self.total_cost_usd
        amount = float(cost_usd)
        was_below_tool_budget = self.tool_cost_usd < MONTHLY_BUDGET_USD
        self.total_cost_usd += amount
        if ledger == "tool":
            self.tool_cost_usd += amount
        else:
            self.chat_cost_usd += amount
        if model:
            self.cost_by_model[model] = self.cost_by_model.get(model, 0.0) + amount
        usage = usage or {}
        self.records.append(
            {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "model": model or "",
                "ledger": ledger,
                "task_id": task_id or "",
                "trace_id": trace_id or "",
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "cached_tokens": int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                ),
                "cost_usd": round(amount, 6),
                "estimated": bool(estimated),
            }
        )
        self.records = self.records[-500:]
        self._save()
        if (
            ledger == "tool"
            and was_below_tool_budget
            and self.tool_cost_usd >= MONTHLY_BUDGET_USD
        ):
            print("提醒：本月工具调用已花到 5 美元（100%），请你自己决定是否继续。")
        # 预算账记完后，把同一笔转写到持久账本（一笔不丢，见
        # _write_llm_ledger）；转写失败不影响上面的记账结果。
        _write_llm_ledger(
            provider=provider,
            model=model or "",
            cost_usd=amount,
            usage=usage,
            purpose=purpose,
            caller=caller,
            ledger_book=ledger,
            task_id=task_id or "",
            trace_id=trace_id or "",
            status="estimated" if estimated else "ok",
            estimated=bool(estimated),
        )
        return self.total_cost_usd

    def cost_for_ledger(self, ledger):
        """某账本本月累计成本（美元），"tool" 或 "chat"。"""
        if ledger not in ("tool", "chat"):
            raise ValueError(f"未知的账本：{ledger}，只认 'tool'（工具）或 'chat'（聊天）。")
        self._check_month_rollover()
        return self.tool_cost_usd if ledger == "tool" else self.chat_cost_usd

    def ledger_breakdown(self):
        """本月两账本的成本小计，返回一份副本（改它不影响内部记录）。"""
        self._check_month_rollover()
        return {"tool": self.tool_cost_usd, "chat": self.chat_cost_usd}

    def recent_records(self, limit=100):
        """最近 limit 笔费用记录（按时间顺序，最新的在最后），返回副本。"""
        self._check_month_rollover()
        return [dict(item) for item in self.records[-limit:]]

    def cost_for_model(self, model):
        """某模型本月累计成本（美元），没记过为 0。"""
        self._check_month_rollover()
        return self.cost_by_model.get(model, 0.0)

    def model_breakdown(self):
        """本月按模型分的成本小计，返回一份副本（改它不影响内部记录）。"""
        self._check_month_rollover()
        return dict(self.cost_by_model)

    def warn_threshold_usd(self):
        """提醒线：工具账本预算的 100%，即 $5。"""
        return MONTHLY_BUDGET_USD * BUDGET_WARN_RATIO

    def is_over_budget(self):
        """是否已达到或超过预算上限——只看工具账本（BOOS 2026-11-11 定：
        $5 只算工具的钱，聊天账本不设限）。超了也只提醒，不拦调用。"""
        self._check_month_rollover()
        return self.tool_cost_usd >= MONTHLY_BUDGET_USD

    def is_over_warn(self):
        """是否已达到提醒线（100%，即 $5）——只看工具账本。"""
        self._check_month_rollover()
        return self.tool_cost_usd >= self.warn_threshold_usd()

    def remaining_usd(self):
        """工具账本本月剩余预算（美元），已超支时为负数。"""
        self._check_month_rollover()
        return MONTHLY_BUDGET_USD - self.tool_cost_usd

    def to_cny(self, usd_amount):
        """美元换算成人民币（显示用），按 USD_CNY_RATE；结果保留两位小数。"""
        return round(float(usd_amount) * USD_CNY_RATE, 2)

    def tool_budget_cap_cny(self):
        """工具预算上限换算成人民币（显示用）：$5 ≈ ¥33.35。"""
        return round(MONTHLY_BUDGET_USD * USD_CNY_RATE, 2)

    def budget_summary_cny(self):
        """本月预算摘要（人民币，显示用）：两账本、总数、上限、汇率。"""
        self._check_month_rollover()
        return {
            "tool_cost_cny": self.to_cny(self.tool_cost_usd),
            "chat_cost_cny": self.to_cny(self.chat_cost_usd),
            "total_cost_cny": self.to_cny(self.total_cost_usd),
            "tool_budget_cap_cny": self.tool_budget_cap_cny(),
            "usd_cny_rate": USD_CNY_RATE,
        }

    def estimate_input_tokens(self, prompt_text):
        """粗略估算输入 Token 数（不是真实分词，只是调用前预估用）。

        中文低估问题：原来按 len(prompt)/4 估算，10000 个汉字会被估成
        2500 Token，实际可能接近 10000 Token，成本低估约 4 倍。
        现在分开算：ASCII 字符（英文、数字、标点，ord<128）按 4 个字符
        1 个 Token；非 ASCII 字符（中文等）按每个字符 1.5 个 Token 向上取整，
        中文按 1.5 倍留余量，宁可高估、不要低估。
        """
        text = str(prompt_text or "")
        ascii_count = sum(1 for ch in text if ord(ch) < 128)
        non_ascii_count = len(text) - ascii_count
        return math.ceil(ascii_count / 4 + non_ascii_count * 1.5)

    def estimate_cost(self, prompt_text, provider="muse", model=None):
        """调用前预估本次成本（美元），只用于调用前参考，不再用于请求前拦截
        （新规矩：到 $5 提醒，永不自动停）。

        预估方法：输入 Token 用 estimate_input_tokens() 估算；
        输出按 MAX_OUTPUT_TOKENS（4096 Token）估算，这个值同时是请求里
        实际传给 API 的 max_tokens 上限，所以输出量不再是
        凭空假设；缓存按 0 算（最保守，即全部输入按普通价算）。
        参数 provider：按哪个模型的价格估算；model：DeepSeek 时可指定
        "deepseek-v4-pro"（按 Pro 价算），不指定时按 deepseek-flash 算。
        默认 provider="muse"：保持已有行为和已有测试不变，调用方应显式
        传自己的 provider，不要依赖默认值。
        注意：DeepSeek 按闲时价估算，高峰时段实际价格是闲时的 2 倍，
        预估可能低于高峰时的实际成本，实际费用以官方后台为准。
        """
        prompt_tokens = self.estimate_input_tokens(prompt_text)
        cfg = MODEL_CONFIG.get(provider)
        if cfg is None:
            raise ValueError(f"未知的模型：{provider}")
        if provider == "deepseek" and model == cfg.get("model_pro"):
            price_in = cfg["price_input_per_1m_pro"]
            price_out = cfg["price_output_per_1m_pro"]
        else:
            price_in = cfg["price_input_per_1m"]
            price_out = cfg["price_output_per_1m"]
        if price_in is None or price_out is None:
            raise RuntimeError(f"模型 {provider} 未配置价格，无法预估成本")
        return (
            prompt_tokens / 1_000_000 * price_in
            + MAX_OUTPUT_TOKENS / 1_000_000 * price_out
        )

    def can_afford_estimated(self, prompt_text, provider="muse", model=None):
        """预估成本是否在剩余预算内（仅作参考；新规矩下调用方不再用它在请求前拦截）。"""
        return self.estimate_cost(prompt_text, provider=provider, model=model) <= self.remaining_usd()

    def status_reason(self, provider="muse"):
        """返回提醒文案：预算文件损坏、未知成本未核对、或已到预算上限时
        返回提醒原因；其他情况返回空字符串。

        注意：新规矩下只有预算文件损坏才会拦住付费调用；未知成本和
        超预算只提醒、不拦（见 can_call）。这里的文案只是提醒口径，
        供调用方在需要时展示，不再出现“暂停/已停止”。
        参数 provider：用于在“未知成本”提示里写对官方后台（Muse 看 Meta
        后台，DeepSeek 看 DeepSeek 后台）；默认 "muse"，保持已有行为不变。
        """
        backend = {"muse": "Meta", "deepseek": "DeepSeek"}.get(provider, "官方")
        if self.corrupted:
            return (
                f"预算记录异常：{self.corruption_reason}，"
                "请人工检查 logs/budget_usage.json 后再恢复"
            )
        if self.unknown_cost:
            return f"提醒：有未核对的未知成本，请核对{backend}官方后台后再清除标记。"
        if self.is_over_budget():
            return "提醒：本月工具调用已花到 5 美元（100%），请你自己决定是否继续。"
        return ""

    def can_call(self):
        """是否允许继续付费调用：只有预算文件损坏时才不允许。

        超预算、有未核对的未知成本时也不拦，只提醒（BOOS 定的新规矩：
        到 $5 提醒，永不自动停）。损坏时一律返回 False。"""
        self._check_month_rollover()
        return not self.corrupted
