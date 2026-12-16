# tools/turn_trace.py（分寸第一期 T1：透视单——旁路 JSONL，只记骨架+ID）
#
# 设计口径：
#   - 旁路落盘，每轮一条 JSONL，只记决策骨架与 ID；
#   - 严格字段白名单：用户原话、回复原文、记忆原文、Prompt、工具参数、
#     密钥等一律剥掉，不进文件；
#   - 默认保留 30 天（prune_turn_traces 只删过期行）；
#   - 写盘失败只记日志、静默降级，绝不抛到聊天主链；
#   - 模型与记忆检索器永久不可见（本模块不被 Prompt / 检索引入）。

from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import threading

logger = logging.getLogger(__name__)

DEFAULT_KEEP_DAYS = 30

ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "turn_id",
    "ts",
    "channel",
    "session_key_hash",
    "turn_kind",
    "persona_mode",
    "scene",
    "scene_confidence",
    "scene_reasons",
    "recalled_memories",
    "provider",
    "model",
    "memory_actions",
    "correction_kind",
    "correction_category",
    "correction_captured",
    "session_tact_codes",
    "reply_len",
    "tools_used",
    "cost_usd",
    "duration_ms",
    "degraded_codes",
})

_VALID_MEMORY_ACTIONS = frozenset(
    {"store", "drop", "hold", "supersede", "conflict_pending"}
)
_WRITE_LOCK = threading.Lock()


def _now_utc():
    return datetime.now(timezone.utc)


def _now_iso():
    return _now_utc().isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_iso(ts):
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def hash_session_key(session_key):
    """把会话键做单向短哈希，透视单只留匿名会话关联，不留原键明文。"""
    raw = (session_key or "").strip()
    if not raw:
        return None
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def default_trace_path(environ=None):
    """透视单默认路径：仓库根 data/traces/turn_traces.jsonl（可经环境变量改道）。"""
    env = os.environ if environ is None else environ
    override = (env.get("SHIER_TURN_TRACE_PATH") or "").strip()
    if override:
        return Path(override)
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "data" / "traces" / "turn_traces.jsonl"


def _clean_str(val, max_len=64):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        return s[:max_len] if s else None
    return None


def _clean_float(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return round(float(val), 6)


def _clean_int(val):
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def _clean_code_list(items, max_items=16, max_len=64):
    if not isinstance(items, (list, tuple)):
        return []
    out = []
    for item in items:
        s = _clean_str(item, max_len=max_len)
        if s is not None:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _clean_recalled(items):
    if not isinstance(items, (list, tuple)):
        return []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        mid = _clean_str(item.get("id"), max_len=96)
        score = _clean_float(item.get("score"))
        injected = bool(item.get("injected", True))
        out.append({
            "id": mid,
            "score": score,
            "injected": injected,
        })
    return out


def _clean_memory_actions(items):
    if not isinstance(items, (list, tuple)):
        return []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        action = _clean_str(item.get("action"), max_len=16)
        if action not in _VALID_MEMORY_ACTIONS:
            continue
        out.append({
            "action": action,
            "category": _clean_str(item.get("category"), max_len=48),
            "id": _clean_str(item.get("id"), max_len=96),
            "question_id": _clean_str(item.get("question_id"), max_len=96),
            "reason_code": _clean_str(item.get("reason_code"), max_len=48),
        })
    return out


def _clean_tools(items):
    if not isinstance(items, (list, tuple)):
        return []
    out = []
    for item in items:
        if isinstance(item, str):
            name = _clean_str(item, max_len=64)
        elif isinstance(item, dict):
            name = _clean_str(item.get("name") or item.get("tool"), max_len=64)
        else:
            name = None
        if name is not None:
            out.append(name)
    return out


def sanitize_turn_trace(record):
    """按严格白名单清洗一条透视记录，剥掉任何原文/提示词/参数/密钥字段。"""
    if not isinstance(record, dict):
        return {}
    clean = {}
    for key in ALLOWED_TOP_LEVEL_KEYS:
        if key not in record:
            continue
        val = record[key]
        if key in (
            "turn_id", "ts", "channel", "session_key_hash",
            "turn_kind", "persona_mode", "scene", "scene_confidence",
            "provider", "model", "correction_kind", "correction_category",
        ):
            clean[key] = _clean_str(val, max_len=96)
        elif key in ("scene_reasons", "session_tact_codes", "degraded_codes"):
            clean[key] = _clean_code_list(val)
        elif key == "recalled_memories":
            clean[key] = _clean_recalled(val)
        elif key == "memory_actions":
            clean[key] = _clean_memory_actions(val)
        elif key == "tools_used":
            clean[key] = _clean_tools(val)
        elif key == "correction_captured":
            clean[key] = bool(val)
        elif key == "reply_len":
            clean[key] = _clean_int(val)
        elif key in ("cost_usd", "duration_ms"):
            clean[key] = _clean_float(val)
    return clean


def build_memory_actions_from_receipt(receipt):
    """从 save_turn 回执抽取只含动作/类别/ID 的结构化列表（剥掉全部原文）。"""
    if not isinstance(receipt, dict):
        return []
    actions = []
    # 2026-12-11 假住所：最危险的纠正/冲突落行不能再漏记——
    # SUPERSEDE 与 CONFLICT_PENDING 和 ADD 一样进透视（仍只记
    # 动作/类别/ID，不带原文）。
    _event_actions = {
        "ADD": ("store", "stored"),
        "SUPERSEDE": ("supersede", "superseded"),
        "CONFLICT_PENDING": ("conflict_pending", "conflict_pending"),
    }
    _result_ids = set()
    _result_qids = set()
    for item in receipt.get("results") or []:
        if not isinstance(item, dict):
            continue
        event = (item.get("event") or "").upper()
        if event in _event_actions:
            action, reason_code = _event_actions[event]
            mid = _clean_str(item.get("id"), max_len=96)
            if mid:
                _result_ids.add(mid)
            _qid = _clean_str(item.get("question_id"), max_len=96)
            if _qid:
                _result_qids.add(_qid)
            actions.append({
                "action": action,
                "category": _clean_str(item.get("category"), max_len=48) or "memory",
                "id": mid,
                "question_id": _clean_str(item.get("question_id"), max_len=96),
                "reason_code": reason_code,
            })
    # 直路纠正（第一次 correct_memory 就落行）只在 receipt.correction
    # 里、results 没有它：按状态补记，已在 results 里的不重复。
    correction = receipt.get("correction")
    if isinstance(correction, dict):
        _status_actions = {
            "updated": ("supersede", "superseded"),
            "pending_question": ("conflict_pending", "conflict_pending"),
        }
        mapped = _status_actions.get(correction.get("status"))
        mid = _clean_str(correction.get("memory_id"), max_len=96)
        qid = _clean_str(correction.get("question_id"), max_len=96)
        # 现行 pending_question 都带新行 memory_id，但透视不许把
        # 可观测性押在这个字段上：只有 question_id 也照样记。
        if (mapped and (mid or qid)
                and (not mid or mid not in _result_ids)
                and (mid or qid not in _result_qids)):
            actions.append({
                "action": mapped[0],
                "category": "memory",
                "id": mid,
                "question_id": qid,
                "reason_code": mapped[1],
            })
    for item in receipt.get("held") or []:
        if not isinstance(item, dict):
            continue
        actions.append({
            "action": "hold",
            "category": _clean_str(item.get("intake_category"), max_len=48) or "ambiguous",
            "id": None,
            "question_id": _clean_str(item.get("question_id"), max_len=96),
            "reason_code": "held",
        })
    for item in receipt.get("dropped") or []:
        if not isinstance(item, dict):
            continue
        actions.append({
            "action": "drop",
            "category": _clean_str(item.get("intake_category"), max_len=48) or "filtered",
            "id": None,
            "question_id": None,
            "reason_code": _clean_str(item.get("reason_code"), max_len=48) or "dropped",
        })
    return actions


def build_memory_action_from_tool_result(tool_name, result):
    """从工具路 add_memory 返回抽取只含动作/类别/ID 的结构化记录（绝不带原文）。"""
    if tool_name != "add_memory" or not isinstance(result, dict):
        return None
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    status = _clean_str(data.get("status"), max_len=24)
    if not status:
        if result.get("ok") is True:
            status = "stored"
        else:
            return None
    if status == "stored":
        return {
            "action": "store",
            "category": "tool_add_memory",
            "id": _clean_str(data.get("memory_id"), max_len=96),
            "question_id": None,
            "reason_code": "tool_duplicate" if data.get("duplicate") else "tool_stored",
        }
    if status == "held":
        return {
            "action": "hold",
            "category": _clean_str(data.get("intake_category"), max_len=48) or "ambiguous",
            "id": None,
            "question_id": _clean_str(data.get("question_id"), max_len=96),
            "reason_code": "tool_held",
        }
    if status == "dropped":
        return {
            "action": "drop",
            "category": _clean_str(data.get("intake_category"), max_len=48) or "filtered",
            "id": None,
            "question_id": None,
            "reason_code": "tool_dropped",
        }
    if status == "sensitive":
        return {
            "action": "drop",
            "category": "sensitive",
            "id": None,
            "question_id": None,
            "reason_code": "tool_sensitive",
        }
    return None


def append_turn_trace(record, *, path=None):
    """追加一条白名单清洗后的透视单（JSONL）。写失败只记日志不抛异常。"""
    try:
        clean = sanitize_turn_trace(record)
        if not clean.get("ts"):
            clean["ts"] = _now_iso()
        target = Path(path) if path is not None else default_trace_path()
        line = json.dumps(clean, ensure_ascii=False) + "\n"
        with _WRITE_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return True
    except Exception:
        logger.warning("透视单写入失败，静默降级不拦聊天。", exc_info=True)
        return False


def prune_turn_traces(*, keep_days=DEFAULT_KEEP_DAYS, path=None, now=None):
    """删除超过 keep_days 天的透视行，返回删除条数；文件不存在或失败返回 0。"""
    try:
        target = Path(path) if path is not None else default_trace_path()
        if not target.exists() or not target.is_file():
            return 0
        ref_now = now if isinstance(now, datetime) else _now_utc()
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        cutoff = ref_now - timedelta(days=max(0, int(keep_days)))
        with _WRITE_LOCK:
            lines = target.read_text(encoding="utf-8").splitlines()
            kept = []
            removed = 0
            for raw in lines:
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    entry = json.loads(stripped)
                except ValueError:
                    kept.append(stripped)
                    continue
                dt = _parse_iso(entry.get("ts") if isinstance(entry, dict) else None)
                if dt is not None and dt < cutoff:
                    removed += 1
                else:
                    kept.append(stripped)
            if removed > 0:
                tmp = target.with_name(f".{target.name}.tmp")
                content = ("\n".join(kept) + "\n") if kept else ""
                tmp.write_text(content, encoding="utf-8")
                os.replace(tmp, target)
            return removed
    except Exception:
        logger.warning("透视单过期清理失败。", exc_info=True)
        return 0
