# memory/correction_inbox.py（纠正闭环·捕获与待提炼清单，人格层第 3 件，2026-12-08）
#
# 方案第三节③的机制部分：
#   捕获靠程序：用户 在 QQ/网页里对十二表达不满（啰嗦、没接住话、
#   语气不对、纠正事实、嫌它老确认、说了重话），那一轮自动被标
#   出来，攒进这个待提炼清单（JSONL 落盘，可查、可跨重启）。
#   提炼靠审阅方（人工步）：审阅方读清单（list_pending / manage.py
#   corrections），把不满译成规矩、经 persona_shell 的追加通道
#   入壳；译不准的标 needs_ask（待问）攒着问 用户。
#   十二自己不许碰这个清单给自己写规矩——本模块没有任何让对话
#   主链路改状态的入口，状态流转只给审阅方（审阅方/用户）用。
#
# 识别口径：规则短语表，宁可漏、不可滥——清单是给人审的，漏了
# 审阅方在日志里还能捞，滥了会把正常聊天当不满、攒一堆噪声。
# 分类只是给审阅方审阅时分个轻重，判错分类不影响捕获本身。

import json
import logging
import os
import threading
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

# 分类常量（清单条目的 category 字段只认这几个值）。
TOO_LONG = "too_long"                # 啰嗦、太长
MISSED_CONTEXT = "missed_context"    # 没接住上文、答非所问
TONE = "tone"                        # 语气、态度、说教
FACT_CORRECTION = "fact_correction"  # 纠正事实
OVER_CONFIRM = "over_confirm"        # 嫌确认太多
DISSATISFIED = "dissatisfied"        # 重话、明确不满
ALL_CATEGORIES = (
    TOO_LONG, MISSED_CONTEXT, TONE, FACT_CORRECTION, OVER_CONFIRM, DISSATISFIED,
)

# 条目状态：pending（待提炼）→ refined（已提炼入壳，带 rule_id）/
# needs_ask（拿不准，待问 用户）/ dismissed（审阅方审过、不是不满）。
STATUS_PENDING = "pending"
STATUS_REFINED = "refined"
STATUS_NEEDS_ASK = "needs_ask"
STATUS_DISMISSED = "dismissed"
ALL_STATUSES = (STATUS_PENDING, STATUS_REFINED, STATUS_NEEDS_ASK, STATUS_DISMISSED)

# 短语表（按优先级从上往下匹配，先命中先算）：确认过度和啰嗦是
# 用户 骂得最具体的，先认；事实纠正的「不对/应该是」最泛，放
# 后面兜底，避免把「不对，别问了」误分到事实纠正去。
_PHRASES = (
    (OVER_CONFIRM, (
        "别问了", "不要再问", "别老问", "别再问了", "不用确认",
        "别确认了", "直接做", "问这么多",
    )),
    (TOO_LONG, (
        "啰嗦", "太长了", "说太多了", "话太多", "别说这么多",
        "长篇大论", "简短点", "说重点", "废话太多",
    )),
    (MISSED_CONTEXT, (
        "答非所问", "没接住", "没听懂", "不是这个意思",
        "我不是这个意思", "驴唇不对马嘴", "没接上", "接不上话",
    )),
    (TONE, (
        "语气", "态度", "太冷了", "冷冰冰", "生硬", "说教",
        "别教育我", "公文腔", "像个机器人", "跟个机器人",
    )),
    (FACT_CORRECTION, (
        "你说错了", "说错了", "记错了", "你记错了", "搞错了",
        "不对，应该是", "应该是", "其实是", "我说的是",
        "纠正一下", "更正一下",
    )),
    (DISSATISFIED, (
        "你怎么又", "又来了", "烦死了", "真没用", "太差了", "很失望",
    )),
)


def detect_dissatisfaction(text):
    """判一句话是不是 用户 在对十二表达不满：命中返回分类，没命中返回 None。

    纯规则、纯本地，内部复用 tools.response_tact 的共享识别口径。
    注意和「心情不好」分清：他说「烦。」/「有点无聊」是他自己的状态，
    不是对十二不满——只认带明确指向的说法。
    """
    s = (text or "").strip()
    if len(s) < 2:
        return None
    try:
        from tools.response_tact import detect_dissatisfaction_category

        return detect_dissatisfaction_category(s)
    except Exception:
        for category, phrases in _PHRASES:
            if any(p in s for p in phrases):
                return category
        return None


def default_inbox_path(environ=None):
    """清单默认落盘位置：仓库根 data/persona/correction_inbox.jsonl。

    环境变量 SHIER_CORRECTION_INBOX 可改道（测试/迁移用）。
    """
    env = os.environ if environ is None else environ
    override = (env.get("SHIER_CORRECTION_INBOX") or "").strip()
    if override:
        return Path(override)
    from memory.persona_shell import default_shell_path

    return default_shell_path().parent / "data" / "persona" / "correction_inbox.jsonl"


def _now_ts():
    try:
        from memory.timeutil import _now_iso

        return _now_iso()
    except Exception:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()


class CorrectionInbox:
    """待提炼清单（JSONL 落盘）：追加写入、状态流转重写整文件。

    文件不大（一条不满一行），重写整文件换状态简单可靠；进程内
    一把锁护住追加/重写不打架（和 ChatState 的串行口径一致，
    本机单人用，不追求高并发）。
    """

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    # ---------- 读 ----------

    def list_entries(self, status=None):
        """读全部条目（可按状态筛），按落盘顺序。文件不在返回空列表。"""
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                logger.warning("纠正清单有一行坏数据，跳过：%r", line[:80])
                continue
            if status is None or entry.get("status") == status:
                entries.append(entry)
        return entries

    def list_pending(self):
        """待提炼的条目（审阅方审阅的主入口）。"""
        return self.list_entries(status=STATUS_PENDING)

    def count_pending(self):
        return len(self.list_pending())

    # ---------- 写 ----------

    def append(self, *, conversation_key, channel, user_text,
               prev_assistant_text, category):
        """攒一条待提炼记录，返回落盘的条目（含 id 和 status=pending）。"""
        entry = {
            "id": uuid.uuid4().hex[:12],
            "ts": _now_ts(),
            "conversation_key": conversation_key,
            "channel": channel,
            "user_text": user_text,
            "prev_assistant_text": prev_assistant_text,
            "category": category,
            "status": STATUS_PENDING,
            "note": None,
            "rule_id": None,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def set_status(self, entry_id, status, note=None, rule_id=None):
        """改一条的状态（审阅方审阅时用）：refined 时带上入壳的 rule_id，
        needs_ask 时带上拿不准的 note。找不到 id 抛 KeyError。"""
        if status not in ALL_STATUSES:
            raise ValueError(f"不认的清单状态：{status!r}")
        with self._lock:
            entries = self.list_entries()
            found = None
            for entry in entries:
                if entry.get("id") == entry_id:
                    found = entry
                    entry["status"] = status
                    if note is not None:
                        entry["note"] = note
                    if rule_id is not None:
                        entry["rule_id"] = rule_id
                    entry["status_ts"] = _now_ts()
            if found is None:
                raise KeyError(f"清单里没有这条：{entry_id}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            tmp.replace(self.path)
            return found
