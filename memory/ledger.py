# memory/ledger.py（事件账本：只追加、不修改，原话逐字存）
# 最终方案（2026-11-13 晚 BOOS 定稿）的做法层：DeepSeek 的账本 +
# 投影过滤，mem0 只当可丢弃的语义索引。
#
# 账本是家、筛子是门、备份是保险：
#   - 账本（memory_events.jsonl）：每行一个事件 JSON，只追加不改。
#     先写账本、再写 mem0 索引；记账本中间关服务器也不怕——一行写完
#     才算数，写一半没结尾的、重启认出来扔掉，账本还是整的；索引坏了
#     从账本重建（见 Mem0Store.reconcile_ledger_index）。
#   - 筛子（project_and_filter，纯函数）：检索回来之后再过滤，被取代的、
#     睡着的、删了的默认不给；问“以前”时才放出来，并标“这是以前的”。
#   - 兜底（find_in_ledger）：mem0 里找不够，直接翻账本原话按关键词找。
#
# 事件类型（BOOS 定了 6 种，都是记忆本身的状态变化）：
#   add（新记一条，带原话逐字 + 写时的整份 metadata）、supersede
#   （旧的被新说法取代，旧 id 标上，原话留着）、dormant（30 天没人找
#   只打标沉底）、revive（沉底的被用上、回到原话态）、delete（真删了，
#   只等 BOOS 亲口说）、promote（一次性经历出现够 3 个不同天、晋升成
#   稳定事实）。揣摩人心又加了一种（2026-11-16，见 memory/inference.py）：
#   inference（猜到了 BOOS 心里想什么，带猜了什么、凭什么、把握、层、
#   状态 pending/confirmed/deleted；确认/否认是同一类型的新事件，
#   按 key 折叠、最新状态赢）。另外两种是机器用的，不是记忆事实：
#   relate（两条记忆的关系记录，见 memory/relations.py）、snapshot
#   （一年压缩一次的快照标记，见 compact_ledger）。
#
# 序号：每行带 seq，严格递增；启动时对序号（verify_ledger 查缺口，
# reconcile 时按 key 补索引）。“add”事件没有 mem0 id（写账本时索引
# 还没建出来），用 key（原话 + created_at 的哈希）当稳定键——对账、
# 去重、重建都按 key 认，不靠 id。
#
# 快照压缩（BOOS 21:54 定）：账本一年以后压缩一次，每年压一次；压缩
# 是把算好的状态存成快照、原话都在快照里，压完就不用删了。compact_ledger
# 把当前状态写进 memory_events_snapshot.json（带校验和），账本截断
# 到只剩一行 snapshot 标记，序号照旧往下走，不断档。

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path

from memory.keywords import _extract_keywords, _keyword_weight
from memory.timeutil import _now_iso

# 账本事件类型：6 种记忆事实 + 推断 + 2 种机器标记。
LEDGER_EVENT_ADD = "add"
LEDGER_EVENT_SUPERSEDE = "supersede"
LEDGER_EVENT_DORMANT = "dormant"
LEDGER_EVENT_REVIVE = "revive"
LEDGER_EVENT_DELETE = "delete"
LEDGER_EVENT_PROMOTE = "promote"
LEDGER_EVENT_INFERENCE = "inference"
LEDGER_EVENT_RELATE = "relate"
LEDGER_EVENT_SNAPSHOT = "snapshot"
LEDGER_EVENT_TOUCH = "touch"
# R-7（2026-11-24）：补槽位标事件——槽位标以前只写 SQLite 索引，
# 对账重建缺失行时无从恢复；记一笔 slot 事件（带 memory_id/key 和
# slot），重建时按它把标带回来。只是索引提示，不改变记忆状态，
# resolve_state 不处理它（状态层不认这个类型，无副作用）。
LEDGER_EVENT_SLOT = "slot"
# 图谱二期（2026-11-24）：图边事件——同义词边的新增/作废、关系边的
# 显式作废都记这一笔（边进账本：谁提的、凭什么、什么时候连的、
# 什么时候废的，全可追溯）。事件形状：action=add/invalidate、
# kind（synonym 或四种关系之一）、entity_a/entity_b（同义词边的两个
# 实体名）或 from_key/to_key（关系边的两个记忆 key）、scope（同义词
# 边的作用域）、provenance（来源）、evidence（放行证据）、
# valid_at/invalid_at、reason（作废理由）。resolve_state 只把它们
# 折成 graph_edges 列表供建图重放，不改变任何记忆状态。
LEDGER_EVENT_GRAPH_EDGE = "graph_edge"
# 技能自动生成（2026-11-25，四件套第 4 块）：技能状态变更事件——
# 提案/生成/补丁/试用/打回/转正/淘汰/恢复都记这一笔（事件形状：
# action、skill_id、version、from_state/to_state、before_hash/
# after_hash（正文内容哈希，只证一致不证对错）、reason、evidence、
# actor）。resolve_state 只把它们折成 skill_events 列表供回溯，
# 不改变任何记忆状态。遥测是高频计数，留在技能自己的 usage
# 日志里，不灌主账本。
LEDGER_EVENT_SKILL = "skill"
LEDGER_EVENT_TYPES = (
    LEDGER_EVENT_ADD,
    LEDGER_EVENT_SUPERSEDE,
    LEDGER_EVENT_DORMANT,
    LEDGER_EVENT_REVIVE,
    LEDGER_EVENT_DELETE,
    LEDGER_EVENT_PROMOTE,
    LEDGER_EVENT_INFERENCE,
    LEDGER_EVENT_RELATE,
    LEDGER_EVENT_SNAPSHOT,
    LEDGER_EVENT_TOUCH,
    LEDGER_EVENT_SLOT,
    LEDGER_EVENT_GRAPH_EDGE,
    LEDGER_EVENT_SKILL,
)

# 账本里的状态名（resolve_state 的 by_id 值里 "state" 字段的取值）。
LEDGER_STATE_CURRENT = "current"
LEDGER_STATE_SUPERSEDED = "superseded"
LEDGER_STATE_DORMANT = "dormant"
LEDGER_STATE_DELETED = "deleted"

# 账本兜底关键词的命中线，和 mem0_store.KEYWORD_MIN_WEIGHT 同值（2）——
# 账本里翻出来的和检索里关键词补充信号的标准一致，不各说各话。
LEDGER_KEYWORD_MIN_WEIGHT = 2

SNAPSHOT_VERSION = 1


def ledger_event_key(text, created_at):
    """一条“add”事件的稳定键：原话 + created_at 的哈希。

    写账本时 mem0 id 还没建出来，key 就是这条记忆在账本里的身份——
    对账（reconcile）、去重、重建都按 key 认。同一句话在不同时间
    各记一次时，created_at 不同、key 也不同，不会串。"""
    payload = f"{text or ''}\n{created_at or ''}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_lines(path):
    """读账本文件：返回 (完整行列表, 末尾有没有没写完的残行）。

    一行写完才算数：文件末尾没换行符的那行就是写一半断掉的（记账本
    中间关了服务器），不算事件，调用方修掉它（见 repair_ledger）。
    文件不存在按空账本算（刚启用，还没记过）。"""
    path = Path(path)
    if not path.exists():
        return [], False
    raw = path.read_bytes()
    if not raw:
        return [], False
    text = raw.decode("utf-8", errors="replace")
    lines = text.split("\n")
    truncated = False
    if lines and lines[-1] != "":
        # 最后一行没换行符：写一半的残行。
        truncated = True
        lines = lines[:-1]
    return [line for line in lines if line.strip()], truncated


def read_events(path):
    """读出账本里的全部事件（按 seq 排好序）。

    返回 (events, info)：events 是事件字典列表；info 是
    {"truncated": 末尾有没有写一半的残行, "bad_lines": 解析不出的
    行数}。坏行（JSON 解析不出）跳过、不拦路，但记在 info 里——
    账本坏了一行不能把整本账都判死刑，也不能悄悄当没看见。
    """
    lines, truncated = _read_lines(path)
    events = []
    bad_lines = 0
    for line in lines:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            bad_lines += 1
            continue
        if not isinstance(event, dict) or event.get("type") not in LEDGER_EVENT_TYPES:
            bad_lines += 1
            continue
        events.append(event)
    events.sort(key=lambda e: e.get("seq") if isinstance(e.get("seq"), int) else 0)
    return events, {"truncated": truncated, "bad_lines": bad_lines}


def _atomic_write_text(path, content):
    """写唯一临时文件 + flush + os.fsync + os.replace 原子替换（P0-6）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _invalidate_last_seq_cache(path):
    """失效指定账本路径的进程内 seq 缓存（重写/截断后调用，P0-6）。"""
    key = str(Path(path))
    with _LAST_SEQ_CACHE_LOCK:
        _LAST_SEQ_CACHE.pop(key, None)
        _LAST_SEQ_CACHE.pop(str(path), None)


def _is_nonneg_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_snapshot_schema(payload):
    """校验快照字典的必需字段与类型，防空快照/残缺字典混过校验（P0-6 B2）。"""
    if not isinstance(payload, dict):
        raise ValueError("快照文件不是字典。")
    version = payload.get("version")
    if not (isinstance(version, int) and not isinstance(version, bool) and version >= 1):
        raise ValueError("快照缺少合法 version 字段。")
    if not _is_nonneg_int(payload.get("snapshot_seq")):
        raise ValueError("快照缺少合法 snapshot_seq 字段。")
    for dict_key in ("by_id", "key_states", "id_to_key", "inferences"):
        if not isinstance(payload.get(dict_key), dict):
            raise ValueError(f"快照缺少合法字典字段：{dict_key}")
    for list_key in ("adds", "relations"):
        if not isinstance(payload.get(list_key), list):
            raise ValueError(f"快照缺少合法列表字段：{list_key}")
    for opt_list_key in ("graph_edges", "skill_events"):
        if opt_list_key in payload and not isinstance(payload.get(opt_list_key), list):
            raise ValueError(f"快照字段类型非法：{opt_list_key}")
    checksum = payload.get("checksum")
    if not isinstance(checksum, str) or not checksum:
        raise ValueError("快照缺少校验和。")
    body = {key: value for key, value in payload.items() if key != "checksum"}
    if checksum != snapshot_checksum(body):
        raise ValueError("快照校验和对不上，快照可能坏了。")


def _snapshot_state_matches(state, snapshot):
    """核对折叠态核心状态字段是否与既有快照一致（用于 B1 首次压缩中断后校验）。"""
    for key in (
        "by_id",
        "adds",
        "relations",
        "graph_edges",
        "skill_events",
        "key_states",
        "id_to_key",
        "inferences",
    ):
        default = [] if key in ("adds", "relations", "graph_edges", "skill_events") else {}
        if (state.get(key) or default) != (snapshot.get(key) or default):
            return False
    return True


def verify_ledger(path, snapshot_path=None):
    """查账本：序号缺没缺、最后一行写没写完、有没有坏行、标记与快照是否一致。

    返回 {"ok", "events", "seq_max", "gaps", "truncated", "bad_lines"}。
    ok 只在“序号连续、没残行、没坏行，且存在 snapshot 标记时已提供 snapshot_path
    并通过标记-快照真校验（位置唯一、seq 连续、快照 schema/checksum/seq 一致）”
    时为 True（P0-6 B2）。
    """
    events, info = read_events(path)
    seqs = [
        e["seq"]
        for e in events
        if isinstance(e.get("seq"), int) and not isinstance(e.get("seq"), bool)
    ]
    gaps = []
    snapshot_ok = True
    markers = [e for e in events if e.get("type") == LEDGER_EVENT_SNAPSHOT]
    if seqs:
        seq_max = max(seqs)
        start_seq = 1
        if markers:
            first = events[0]
            m_snap_seq = first.get("snapshot_seq")
            m_checksum = first.get("snapshot_checksum")
            if (
                len(markers) != 1
                or first is not markers[0]
                or not _is_nonneg_int(m_snap_seq)
                or first.get("seq") != m_snap_seq + 1
                or not isinstance(m_checksum, str)
                or not m_checksum
            ):
                snapshot_ok = False
            else:
                start_seq = m_snap_seq + 1
                if snapshot_path is None:
                    snapshot_ok = False
                else:
                    try:
                        snap = read_snapshot(snapshot_path)
                        if (
                            snap is None
                            or not _is_nonneg_int(snap.get("snapshot_seq"))
                            or snap.get("snapshot_seq") != m_snap_seq
                            or snap.get("checksum") != m_checksum
                        ):
                            snapshot_ok = False
                    except Exception:
                        snapshot_ok = False
        if min(seqs) < start_seq or len(set(seqs)) != len(seqs):
            snapshot_ok = False
        expected = set(range(start_seq, seq_max + 1))
        gaps = sorted(expected - set(seqs))
    else:
        seq_max = 0
        if markers:
            snapshot_ok = False
    return {
        "ok": (
            not gaps
            and not info["truncated"]
            and info["bad_lines"] == 0
            and snapshot_ok
        ),
        "events": len(events),
        "seq_max": seq_max,
        "gaps": gaps,
        "truncated": info["truncated"],
        "bad_lines": info["bad_lines"],
    }


def _repair_ledger_unlocked(path):
    """repair_ledger 的无锁内部实现（调用方须已持有 _APPEND_LOCK，P0-6）。"""
    path = Path(path)
    lines, truncated = _read_lines(path)
    if not truncated:
        return {"repaired": False, "dropped": 0}
    dropped = 1
    _atomic_write_text(
        path, "\n".join(lines) + ("\n" if lines else "")
    )
    _invalidate_last_seq_cache(path)
    return {"repaired": True, "dropped": dropped}


def repair_ledger(path):
    """修账本：扔掉末尾写一半的残行（没结尾的那行不算数）。

    只动残行，别的行原样不动；修完返回 {"repaired", "dropped"}。
    坏行（JSON 解析不出的整行）不自动修——那可能是写坏了，也可能是
    人为改的，自动扔了就死无对证，留给 BOOS 定。
    """
    with _APPEND_LOCK:
        return _repair_ledger_unlocked(path)


# append 序号缓存（A+B 第 5 包·杂项 5，2026-12-06）：以前每次
# append 都全量读账本、逐行解析取 max seq，账本越长越慢。改成
# 进程内缓存 last_seq：首次全量读一遍校准，之后 append 只写一行
# 并递增。缓存按 (last_seq, 文件字节数）记——每次取号前先 stat
# 文件，字节数和缓存对不上（外部写入方改过、repair/compact 重写
# 过、别的进程写过）就重新全量校准，不靠旧缓存撞号；字节数恰好
# 相同但内容被换掉的病态情况不在此列（账本写入方都是 append 或
# 整文件替换，字节数必变）。多进程同时写同一本账时，各进程靠
# 字节数自检在下一次 append 前校准；同一时刻的并发写仍靠调用方
# 原有的锁口径（如 sqlite_store 的 _ledger_lock），本缓存不改它。
_LAST_SEQ_CACHE = {}
_LAST_SEQ_CACHE_LOCK = threading.Lock()
# append 串行锁：「取号 + 写行」必须是原子段，否则两个线程会取到
# 同一个 seq。调用方传了自己的锁也再过这把（获取顺序恒为
# 调用方锁 → 本锁；本锁是叶子锁，持锁期间不获取任何别的锁）。
_APPEND_LOCK = threading.Lock()


def _scan_last_seq(path):
    """全量读一遍账本取最大 seq（校准用；口径和老的 append 一致：
    解析不出的行跳过、只认整数 seq）。"""
    lines, _truncated = _read_lines(path)
    last_seq = 0
    for line in lines:
        try:
            parsed = json.loads(line)
        except (ValueError, TypeError):
            continue
        parsed_seq = parsed.get("seq") if isinstance(parsed, dict) else None
        if isinstance(parsed_seq, int) and not isinstance(parsed_seq, bool):
            last_seq = max(last_seq, parsed_seq)
    return last_seq


def _cached_last_seq(path):
    """取账本当前最大 seq：缓存的文件字节数与现状一致才用缓存，
    不一致就全量校准并刷新缓存。"""
    key = str(path)
    try:
        size = Path(path).stat().st_size
    except OSError:
        size = -1
    with _LAST_SEQ_CACHE_LOCK:
        entry = _LAST_SEQ_CACHE.get(key)
    if entry is not None and entry[1] == size:
        return entry[0]
    last_seq = _scan_last_seq(path)
    with _LAST_SEQ_CACHE_LOCK:
        _LAST_SEQ_CACHE[key] = (last_seq, size)
    return last_seq


def _note_appended(path, seq):
    """append 成功后刷新缓存（seq 取大、字节数按写完后的文件重 stat）。"""
    key = str(path)
    try:
        size = Path(path).stat().st_size
    except OSError:
        return
    with _LAST_SEQ_CACHE_LOCK:
        entry = _LAST_SEQ_CACHE.get(key)
        base = entry[0] if entry is not None else 0
        _LAST_SEQ_CACHE[key] = (max(base, seq), size)


def append_event(path, event, lock=None, seq=None):
    """往账本追加一个事件（原子写：写完 + 刷盘才算数）。

    event 里不用带 seq：这里按账本当前最大 seq + 1 自动编（最大
    seq 走进程内缓存，见 _cached_last_seq；缓存与文件对不上时
    先全量校准），调用方只填 type 和业务字段（memory_id /
    text / meta / 原因）。
    seq 只有恢复（restore_from_backup）时才显式传——备份里的事件按
    原序号写回来，顺序和序号空间都不变；平时别传，自动编才不会撞号。
    type 不在 LEDGER_EVENT_TYPES 里时抛 ValueError——账本里不许出现
    没名没姓的事件类型，错了早点炸、别等查账时才发现。
    返回带 seq 的事件（原字典的拷贝，调用方传进来的那份不动）。
    写失败时抛 OSError，不吞掉——先写账本再写索引，账本写不进去，
    索引那步也别写（调用方 Mem0Store._ledger_append 会记日志、但
    不让这次写记忆静默“成功”）。
    """
    if not isinstance(event, dict) or event.get("type") not in LEDGER_EVENT_TYPES:
        raise ValueError(f"账本事件类型不对：{(event or {}).get('type')!r}。")
    if seq is not None and (not isinstance(seq, int) or isinstance(seq, bool) or seq < 1):
        raise ValueError(f"账本序号不对：{seq!r}。")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _do_append():
        record = dict(event)
        if seq is not None:
            record["seq"] = seq
        else:
            # 序号从进程内缓存取（见 _cached_last_seq）：缓存与
            # 文件对不上时它自己会先全量校准，不再每次全量读。
            record["seq"] = _cached_last_seq(path) + 1
        record.setdefault("ts", _now_iso())
        line = json.dumps(record, ensure_ascii=False)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        _note_appended(path, record["seq"])
        return record

    def _append_serialized():
        with _APPEND_LOCK:
            return _do_append()

    if lock is not None:
        with lock:
            return _append_serialized()
    return _append_serialized()


def resolve_state(events, snapshot=None):
    """把一串账本事件折叠成当前状态（纯函数，不读库、不写库）。

    snapshot：compact_ledger 写过的快照（见 read_snapshot），有就先
    以它为底子、再折叠快照之后的新事件；没有就从空开始。
    返回 {"by_id": {mem0_id: {"state", ...}}, "adds": [add 事件的
    原话档案，按 seq 排], "relations": [关系记录], "key_states":
    {add 的 key: "current"/"superseded"/"dormant"/"deleted"},
    "id_to_key": {mem0_id: 当前原话的 key}, "inferences": {推断的 key:
    {"key", "text", "evidence", "confidence", "confidence_text",
    "layer", "mode", "status", "seq", "created_at", "partial"}，按 key 认},
    "seq_max": 最大序号,
    "snapshot_seq": 快照截止到的序号（没有快照就是 None）}。
    折叠规则（只认账本，不猜）：
      - add：进原话档案（key/text/meta/seq），不碰 by_id——写账本时
        mem0 id 还没建出来，id 要靠对账（reconcile）认；key 标 current；
      - inference：按 key 认一条推断——第一次出现时建档案（猜了什么 /
        凭什么 / 把握 / 层 / 路子 / 状态，缺的字段按空字符串 / pending
        补）；同一 key 再出现时只更新状态（和带过来的字段），原话、
        凭据这些不重写——确认/否认就是同一 key 的新事件，最新状态赢；
      - supersede：supersedes_id 和 memory_id 不同时，旧 id 标
        superseded（原话留着，档案里还有）；同一 id 时是原地纠正，
        状态还是 current，旧话记一条 history。两种都把旧原话的 key
        标 superseded（key 在事件里，没带时按 id_to_key 找）；新原话
        的 key（current_key，有就带）标 current，id 指向新 key；
      - dormant：标 dormant（delete_due 一起带上）；原话的 key 也标
        dormant（key 在事件里，没带时按 id_to_key 找）；
      - revive：回 current，清掉 dormant/delete_due；原话的 key 也
        回 current（key 在事件里，没带时按 id_to_key 找）；
      - delete：标 deleted；原话的 key 也标 deleted；
      - promote：kind 记 stable，状态不动；
      - touch：检索真用上了（2026-11-24 3a）——只记每个 id 的最后
        使用时间（last_touched，取事件 ts，最新赢），不改状态；
        对账重建时按它恢复 last_used_at（快照不带这个字段，压缩后
        丢了只是时间退回 add 时的值，不丢记忆）；
      - relate：进 relations 列表（双向都认）；
      - snapshot：只记 snapshot_seq，不改状态（状态在快照文件里）。
    key_states 是给“按原话认”的流程用的：检索兜底和对账认的都是
    key（原话 + created_at 的哈希），不是 id——id 只在索引里有意义，
    账本里的原话没有 id。没有 key 记录的 add（老事件、或事件没带
    key）默认当 current：账本没说它有问题，就别擅自把它当旧的。
    """
    by_id = {}
    adds = []
    relations = []
    graph_edges = []
    skill_events = []
    key_states = {}
    id_to_key = {}
    inferences = {}
    last_touched = {}
    seq_max = 0
    snapshot_seq = None
    snap_cutoff = None
    if snapshot is not None:
        snapshot_seq = snapshot.get("snapshot_seq")
        for mem_id, entry in (snapshot.get("by_id") or {}).items():
            by_id[mem_id] = dict(entry)
        for entry in snapshot.get("adds") or []:
            adds.append(dict(entry))
        for entry in snapshot.get("relations") or []:
            relations.append(dict(entry))
        for entry in snapshot.get("graph_edges") or []:
            graph_edges.append(dict(entry))
        for entry in snapshot.get("skill_events") or []:
            skill_events.append(dict(entry))
        for key, state in (snapshot.get("key_states") or {}).items():
            key_states[key] = state
        for mem_id, key in (snapshot.get("id_to_key") or {}).items():
            id_to_key[mem_id] = key
        for key, entry in (snapshot.get("inferences") or {}).items():
            inferences[key] = dict(entry)
        for _tid, _ts in (snapshot.get("last_touched") or {}).items():
            last_touched[_tid] = _ts
        if _is_nonneg_int(snapshot_seq):
            seq_max = snapshot_seq
            snap_cutoff = snapshot_seq
    for event in events or []:
        raw_seq = event.get("seq")
        has_int_seq = isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
        if snap_cutoff is not None and has_int_seq and raw_seq <= snap_cutoff:
            # P0-6 B1：已归档进快照的 seq 不重复折叠，保证两写间崩溃后重试幂等。
            continue
        seq = raw_seq if has_int_seq else 0
        seq_max = max(seq_max, seq)
        etype = event.get("type")
        mem_id = event.get("memory_id")
        key = event.get("key")
        if etype == LEDGER_EVENT_ADD:
            adds.append(
                {
                    "key": event.get("key"),
                    "text": event.get("text") or "",
                    "meta": dict(event.get("meta") or {}),
                    "seq": seq,
                }
            )
            if key:
                key_states[key] = LEDGER_STATE_CURRENT
        elif etype == LEDGER_EVENT_INFERENCE:
            # 推断按 key 认：第一次出现建档案，之后同一 key 的事件只
            # 更新状态（确认/否认就记一笔同 key 的新事件，最新状态赢）。
            if key:
                record = inferences.get(key)
                if record is None:
                    record = {
                        "key": key,
                        "text": event.get("text") or "",
                        "evidence": event.get("evidence") or "",
                        "confidence": event.get("confidence") or "low",
                        "confidence_text": event.get("confidence_text") or "我只是猜的",
                        "layer": event.get("layer") or "induction",
                        "mode": event.get("mode") or "spot",
                        "status": event.get("status") or "pending",
                        "seq": seq,
                        "created_at": event.get("created_at") or "",
                        # 部分确认（“差不多”“对了一半”）：只认了，没全认。
                        # 建档案时默认 False，确认那一笔事件带了 True 才变 True。
                        "partial": bool(event.get("partial")),
                    }
                    inferences[key] = record
                else:
                    for field in (
                        "text",
                        "evidence",
                        "confidence",
                        "confidence_text",
                        "layer",
                        "mode",
                        "status",
                        "partial",
                    ):
                        if event.get(field):
                            record[field] = event.get(field)
                    record["seq"] = seq
        elif etype == LEDGER_EVENT_SUPERSEDE:
            old_id = event.get("supersedes_id")
            if old_id and old_id != mem_id:
                by_id[old_id] = {
                    "state": LEDGER_STATE_SUPERSEDED,
                    "superseded_by": mem_id,
                    "seq": seq,
                }
            elif mem_id:
                entry = by_id.setdefault(mem_id, {"state": LEDGER_STATE_CURRENT})
                entry.setdefault("history", []).append(
                    {
                        "type": "supersede",
                        "old_text": event.get("old_text") or "",
                        "seq": seq,
                    }
                )
            old_key = key or id_to_key.get(old_id or mem_id)
            if old_key:
                key_states[old_key] = LEDGER_STATE_SUPERSEDED
            current_key = event.get("current_key")
            if current_key:
                key_states[current_key] = LEDGER_STATE_CURRENT
                if mem_id:
                    id_to_key[mem_id] = current_key
        elif etype == LEDGER_EVENT_DORMANT:
            if mem_id:
                by_id[mem_id] = {
                    "state": LEDGER_STATE_DORMANT,
                    "delete_due": bool(event.get("delete_due")),
                    "seq": seq,
                }
            dormant_key = key or id_to_key.get(mem_id)
            if dormant_key:
                key_states[dormant_key] = LEDGER_STATE_DORMANT
                if mem_id:
                    id_to_key[mem_id] = dormant_key
        elif etype == LEDGER_EVENT_REVIVE:
            if mem_id:
                by_id[mem_id] = {"state": LEDGER_STATE_CURRENT, "seq": seq}
            revive_key = key or id_to_key.get(mem_id)
            if revive_key:
                key_states[revive_key] = LEDGER_STATE_CURRENT
                if mem_id:
                    id_to_key[mem_id] = revive_key
        elif etype == LEDGER_EVENT_DELETE:
            if mem_id:
                by_id[mem_id] = {"state": LEDGER_STATE_DELETED, "seq": seq}
            delete_key = key or id_to_key.get(mem_id)
            if delete_key:
                key_states[delete_key] = LEDGER_STATE_DELETED
        elif etype == LEDGER_EVENT_PROMOTE:
            if mem_id:
                entry = by_id.setdefault(mem_id, {"state": LEDGER_STATE_CURRENT})
                entry["kind"] = "stable"
                entry["promoted"] = True
                entry["seq"] = seq
            if key and mem_id:
                id_to_key[mem_id] = key
        elif etype == LEDGER_EVENT_RELATE:
            relations.append(
                {
                    "memory_id": mem_id,
                    "related_id": event.get("related_id"),
                    "relation": event.get("relation"),
                    "note": event.get("note") or "",
                    "seq": seq,
                }
            )
        elif etype == LEDGER_EVENT_GRAPH_EDGE:
            graph_edges.append(
                {
                    "action": event.get("action") or "add",
                    "kind": event.get("kind") or "",
                    "entity_a": event.get("entity_a"),
                    "entity_b": event.get("entity_b"),
                    "from_key": event.get("from_key"),
                    "to_key": event.get("to_key"),
                    "scope": event.get("scope"),
                    "provenance": event.get("provenance") or "",
                    "evidence": event.get("evidence") or "",
                    "valid_at": event.get("valid_at"),
                    "invalid_at": event.get("invalid_at"),
                    "reason": event.get("reason") or "",
                    "seq": seq,
                }
            )
        elif etype == LEDGER_EVENT_SKILL:
            skill_events.append(
                {
                    "action": event.get("action") or "",
                    "skill_id": event.get("skill_id"),
                    "version": event.get("version"),
                    "from_state": event.get("from_state"),
                    "to_state": event.get("to_state"),
                    "before_hash": event.get("before_hash"),
                    "after_hash": event.get("after_hash"),
                    "reason": event.get("reason") or "",
                    "evidence": event.get("evidence") or {},
                    "actor": event.get("actor") or "",
                    "proposal_id": event.get("proposal_id"),
                    "seq": seq,
                }
            )
        elif etype == LEDGER_EVENT_TOUCH:
            _touch_ts = event.get("ts")
            if _touch_ts:
                for _tid in event.get("memory_ids") or []:
                    if _tid and _touch_ts >= str(last_touched.get(_tid) or ""):
                        last_touched[_tid] = _touch_ts
                if key and _touch_ts >= str(last_touched.get(key) or ""):
                    last_touched[key] = _touch_ts
        elif etype == LEDGER_EVENT_SNAPSHOT:
            snapshot_seq = event.get("snapshot_seq")
    return {
        "by_id": by_id,
        "adds": adds,
        "relations": relations,
        "graph_edges": graph_edges,
        "skill_events": skill_events,
        "key_states": key_states,
        "id_to_key": id_to_key,
        "inferences": inferences,
        "last_touched": last_touched,
        "seq_max": seq_max,
        "snapshot_seq": snapshot_seq,
    }


def project_and_filter(items, state, include_history=False):
    """筛子：检索回来之后再过滤（纯函数）。

    默认只放“当前”的：被取代的（superseded）、删了的（deleted）
    不给；问“以前”时（include_history=True）才放出来，并标
    is_history=True 和 history_state（“这是以前的”）。
    已作废的（voided）永远不给：作废不是“以前”，问“以前”也不放
    出来（Bug 1，2026-11-20）——作废的玩笑原话不能再被当成事实注入。
    睡着的（dormant）不屏蔽：它是衰减的标签（30 天没人找），不是
    “不是当前了”——衰减分支的定法是权重只管排位、不管能不能搜到，
    睡着的照常能搜到、被用上就唤醒；筛子把它屏蔽掉就和衰减分支
    打架了（test_dormant_memory_searchable_and_woken_on_use）。
    账本里没记录的，退到 mem0 metadata 上的标记（superseded）——
    老记忆在账本启用之前就被标过，不能因为账本没记就放出来；
    metadata 上的 dormant 同样不屏蔽（同上）。
    返回的新列表里每项都是原字典的拷贝，不动输入。
    """
    by_id = (state or {}).get("by_id") or {}
    key_states = (state or {}).get("key_states") or {}
    out = []
    for item in items or []:
        mem_id = (item or {}).get("id")
        entry = by_id.get(mem_id) if mem_id else None
        ledger_state = (entry or {}).get("state") if entry else None
        meta = (item or {}).get("metadata") or {}
        if ledger_state is None:
            if meta.get("superseded") is True:
                ledger_state = LEDGER_STATE_SUPERSEDED
            else:
                # id 查不着时再按 key 查（key = 原话 + created_at 的哈希，
                # 见 ledger_event_key）：图上找回来的记忆没有 mem0 id
                # （id=None，账本档案里的原话），by_id 永远查不着它——
                # 不按 key 查，筛子就认不出它是被取代/删了的，问“以前”
                # 时 is_history 会错标成 False。图是索引不是账本，筛子
                # 的口径还是账本说了算，这里只是多一条查法。
                try:
                    item_key = ledger_event_key(
                        (item or {}).get("text") or "",
                        meta.get("created_at"),
                    )
                except Exception:
                    item_key = None
                if item_key:
                    ledger_state = key_states.get(item_key)
        if meta.get("voided") is True:
            # Bug 1（2026-11-20）：已作废的玩笑记忆永远不返回——作废
            # 不是“以前”，问“以前”也不放出来；作废的原话不能再被
            # 当成事实注入。账本里没有 voided 状态（void_joke_memory
            # 只写 Chroma metadata），这里只认 metadata 上的标记。
            continue
        if ledger_state in (
            LEDGER_STATE_SUPERSEDED,
            LEDGER_STATE_DELETED,
        ):
            if not include_history:
                continue
            kept = dict(item)
            kept["is_history"] = True
            kept["history_state"] = ledger_state
            out.append(kept)
        else:
            kept = dict(item)
            kept["is_history"] = False
            out.append(kept)
    return out


def find_in_ledger(events, query, top_k=5, exclude_keys=None):
    """账本兜底：mem0 里找不够，直接翻账本原话按关键词找（纯函数）。

    只翻 "add" 事件的原话（原话逐字存，提炼句不在账本里）；按关键词
    权重排，命中线和检索里的关键词补充信号一致（≥2）。exclude_keys
    是已经在检索结果里的 key，翻出来的不重复给。
    返回 [{"key", "text", "score", "seq", "meta"}]，score 是关键词
    权重（不是语义分，调用方别把它和语义分放一起比）。
    """
    keywords = _extract_keywords(query)
    if not keywords:
        return []
    excluded = set(exclude_keys or [])
    scored = []
    for event in events or []:
        if event.get("type") != LEDGER_EVENT_ADD:
            continue
        key = event.get("key")
        if key in excluded:
            continue
        text = event.get("text") or ""
        if not text:
            continue
        weight, _matched = _keyword_weight(text, keywords)
        if weight >= LEDGER_KEYWORD_MIN_WEIGHT:
            scored.append(
                {
                    "key": key,
                    "text": text,
                    "score": weight,
                    "seq": event.get("seq") if isinstance(event.get("seq"), int) else 0,
                    "meta": dict(event.get("meta") or {}),
                }
            )
    scored.sort(key=lambda entry: (entry["score"], entry["seq"]), reverse=True)
    return scored[:top_k]


def snapshot_checksum(payload):
    """快照内容的校验和：除 checksum 本身外的字段按固定顺序拼起来算。
    备份也要验快照（见 memory/backup.py），所以公开出来。"""
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()





def _write_snapshot_with_checksum(
    path, state, seq_max, parent_snapshot_seq=None, parent_checksum=None
):
    """内部原子写快照并返回 (路径字符串, checksum)。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SNAPSHOT_VERSION,
        "snapshot_seq": seq_max,
        "created_at": _now_iso(),
        "by_id": (state or {}).get("by_id") or {},
        "adds": (state or {}).get("adds") or [],
        "relations": (state or {}).get("relations") or [],
        "graph_edges": (state or {}).get("graph_edges") or [],
        "skill_events": (state or {}).get("skill_events") or [],
        "key_states": (state or {}).get("key_states") or {},
        "id_to_key": (state or {}).get("id_to_key") or {},
        "inferences": (state or {}).get("inferences") or {},
    }
    if parent_checksum is not None:
        payload["parent_snapshot_seq"] = parent_snapshot_seq
        payload["parent_checksum"] = parent_checksum
    checksum = snapshot_checksum(payload)
    payload["checksum"] = checksum
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return str(path), checksum


def write_snapshot(path, state, seq_max):
    """把算好的状态写成快照（原子写：临时文件 + 替换）。

    快照里有：截止序号 snapshot_seq、by_id 状态、全部原话档案 adds、
    关系 relations、原话状态 key_states、id 到原话的映射 id_to_key、
    推断档案 inferences、写快照的时间；最后附 checksum，读的时候验。
    原话都在快照里——压完账本截断了，快照就是档案。
    返回快照文件路径（字符串）。"""
    path_str, _checksum = _write_snapshot_with_checksum(path, state, seq_max)
    return path_str


def read_snapshot(path):
    """读快照并验 schema 与校验和：对不上就抛 ValueError，不悄悄认一个空/坏快照。

    文件不存在返回 None（还没压过快照）。"""
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    _validate_snapshot_schema(payload)
    return payload


def write_snapshot_raw(path, payload):
    """把一份现成的快照字典原样写到文件（恢复时用）。

    先验校验和：对不上就抛 ValueError，不把坏快照写回去。
    原子写（临时文件 + 替换）。返回文件路径（字符串）。"""
    if not isinstance(payload, dict):
        raise ValueError("快照不是字典。")
    checksum = payload.get("checksum")
    body = {key: value for key, value in payload.items() if key != "checksum"}
    if checksum != snapshot_checksum(body):
        raise ValueError("快照校验和对不上，快照可能坏了。")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return str(path)


def load_ledger_state(ledger_path, snapshot_path):
    """读整本账：快照（有的话）打底，再折叠快照之后的新事件。

    返回 resolve_state 的结果。快照读坏了抛 ValueError——坏快照
    不能当底子，调用方要先修快照（从账本重算一份）再继续。
    """
    events, _info = read_events(ledger_path)
    snapshot = None
    if any(e.get("type") == LEDGER_EVENT_SNAPSHOT for e in events):
        snapshot = read_snapshot(snapshot_path)
    state = resolve_state(events, snapshot=snapshot)
    if _info.get("bad_lines") or _info.get("truncated"):
        # 账本残缺（补修 H3 复查 F2）：折叠态是残缺投影，
        # 如实标注 ledger_doubtful。这里不抛——修复/对账
        # 路径要能读坏账才能修；下定案的消费方（受控入口
        # 三态读、各类核对）另有 fail-closed 口径，不许静
        # 默把残缺折叠当完整账本用。
        state = dict(state)
        state["ledger_doubtful"] = True
    return state


def compact_ledger(ledger_path, snapshot_path):
    """一年压缩一次：把账本压成快照（原话都在快照里），账本截断。

    步骤（P0-6 B1/B2/B4）：
    在 _APPEND_LOCK 保护下先只读验账本（拒坏行、拒缺口、验标记-快照一致性，
    失败前不修残行、不写快照、不截断原账本）→ 识别并幂等恢复两写间崩溃态
    （跳过 seq <= snapshot_seq，不重复历史）→ 修末尾残行 → 折叠合并当前状态 →
    fsync 原子写快照（带校验和与父快照链）→ 账本 fsync 原子重写成带
    snapshot_checksum 的单行 snapshot 标记 → 刷新进程内 seq 缓存。
    返回 {"snapshot_path", "snapshot_seq", "events_archived", "truncated"}。
    """
    ledger_path = Path(ledger_path)
    snapshot_path = Path(snapshot_path)
    with _APPEND_LOCK:
        events, _info = read_events(ledger_path)
        if _info.get("bad_lines"):
            # 坏行是解析不出的整行事件：压进快照等于静默丢事
            # 件、还把账本截成一行无从恢复——拒绝压缩，留给
            # 人工处置（补修 H3 复查 F2）。
            raise ValueError(
                "账本有坏行（%s 行），拒绝压缩" % _info.get("bad_lines")
            )
        markers = [e for e in events if e.get("type") == LEDGER_EVENT_SNAPSHOT]
        if len(markers) > 1:
            raise ValueError("账本存在多个 snapshot 标记，拒绝压缩。")
        if len(markers) == 1 and events[0] is not markers[0]:
            raise ValueError("snapshot 标记不在账本首条，拒绝压缩。")
        marker = markers[0] if markers else None
        if marker is not None:
            m_snap_seq = marker.get("snapshot_seq")
            m_checksum = marker.get("snapshot_checksum")
            if (
                not _is_nonneg_int(m_snap_seq)
                or marker.get("seq") != m_snap_seq + 1
                or not isinstance(m_checksum, str)
                or not m_checksum
            ):
                raise ValueError("snapshot 标记非法或缺少校验和，拒绝压缩。")

        # B4：压缩前验账本序号缺口，有缺口立即拒绝且不截断、不丢缺账证据。
        start_seq = (marker["snapshot_seq"] + 1) if marker is not None else 1
        seqs = [
            e["seq"]
            for e in events
            if isinstance(e.get("seq"), int) and not isinstance(e.get("seq"), bool)
        ]
        if len(seqs) != len(events):
            raise ValueError("账本存在缺少有效整数 seq 的事件，拒绝压缩。")
        if len(set(seqs)) != len(seqs):
            raise ValueError("账本存在重复 seq，拒绝压缩。")
        if seqs:
            if min(seqs) < start_seq:
                raise ValueError(
                    "账本存在早于基线序号 %s 的事件，拒绝压缩。" % start_seq
                )
            expected = set(range(start_seq, max(seqs) + 1))
            gaps = sorted(expected - set(seqs))
            if gaps:
                raise ValueError("账本存在序号缺口（%s），拒绝压缩。" % gaps)

        # B2 + B1：真校验标记与既有快照一致性，同时识别两写间崩溃后的合法重试。
        existing_snapshot = None
        parent_snapshot_seq = None
        parent_checksum = None
        max_event_seq = max(seqs) if seqs else 0
        if marker is not None or snapshot_path.exists():
            # 若已有快照校验和/结构损坏，read_snapshot 直接抛 ValueError 终止，绝不覆盖。
            existing_snapshot = read_snapshot(snapshot_path)
            if marker is not None and existing_snapshot is None:
                raise ValueError("账本含 snapshot 标记但快照文件缺失，拒绝压缩。")
            if marker is not None:
                m_seq = marker["snapshot_seq"]
                m_cs = marker["snapshot_checksum"]
                s_seq = existing_snapshot["snapshot_seq"]
                s_cs = existing_snapshot["checksum"]
                if s_seq == m_seq and s_cs == m_cs:
                    parent_snapshot_seq = s_seq
                    parent_checksum = s_cs
                elif (
                    s_seq > m_seq
                    and s_seq <= max_event_seq
                    and existing_snapshot.get("parent_snapshot_seq") == m_seq
                    and existing_snapshot.get("parent_checksum") == m_cs
                ):
                    # B1：上一次二次压缩在写完快照后、重写账本前崩溃，保留父链继续恢复。
                    parent_snapshot_seq = m_seq
                    parent_checksum = m_cs
                else:
                    raise ValueError("账本 snapshot 标记与快照文件不一致，拒绝压缩。")
            else:
                s_seq = existing_snapshot["snapshot_seq"]
                if s_seq > max_event_seq:
                    raise ValueError(
                        "无 snapshot 标记但既有快照 seq 超出账本范围，拒绝压缩。"
                    )
                prefix_events = [e for e in events if e["seq"] <= s_seq]
                prefix_state = resolve_state(prefix_events)
                if not _snapshot_state_matches(prefix_state, existing_snapshot):
                    raise ValueError(
                        "无 snapshot 标记且既有快照与账本前缀不一致，拒绝压缩。"
                    )

        # 全部前置校验通过后才修末尾残行、写快照、重写账本。
        repaired = _repair_ledger_unlocked(ledger_path)
        state = resolve_state(events, snapshot=existing_snapshot)
        seq_max = state["seq_max"]
        _snap_path_str, snap_checksum = _write_snapshot_with_checksum(
            snapshot_path,
            state,
            seq_max,
            parent_snapshot_seq=parent_snapshot_seq,
            parent_checksum=parent_checksum,
        )
        new_marker = {
            "type": LEDGER_EVENT_SNAPSHOT,
            "snapshot_seq": seq_max,
            "snapshot_checksum": snap_checksum,
            "seq": seq_max + 1,
            "ts": _now_iso(),
        }
        _atomic_write_text(
            ledger_path, json.dumps(new_marker, ensure_ascii=False) + "\n"
        )
        _invalidate_last_seq_cache(ledger_path)
    return {
        "snapshot_path": str(snapshot_path),
        "snapshot_seq": seq_max,
        "events_archived": len(events),
        "truncated": repaired["repaired"],
    }
