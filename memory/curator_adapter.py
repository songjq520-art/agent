"""整理员对接适配层（立项 G1 字段映射，2026-11-27）。

把外部评审侧整理员协议（host_review.Proposal / review_proposal 的
current / curator.Candidate / correction_receipt 证据形状）映射到
宿主真实口：H1 统一受控入口（submit_controlled_proposal）的提案
与回执、H4 持锁快照（take_stable_snapshot）的行视图、core_cap /
provenance 的权威分类与可信度口径。映射表与口径说明见
g1_field_mapping_20261127.md（目标 workspace 存档）。

本层只做字段转换与证据拼装：不执行、不签发授权、不改评估
判定。执行接线（G2）在这层之上组装 H1 提案并提交；开关与
门禁全在 H1/H2 既有口里，本层不许绕。
"""

import copy

from memory import core_cap as _core_cap
from memory import provenance as _provenance

# 整理员对接口径版本：方案/契约口径变更时升版。提案侧与现状侧
# 都由本层盖同一常量——口径一变，两边版本对不上即挂起（有意
# 设计，见映射表第一节）。
POLICY_VERSION = "curator-policy-20261124-v1"

# 她侧 assess 认的判官状态合法集；集外值透传后由她侧归
# hold_judge_unknown，本层不替她改判（映射表第三节）。
JUDGE_STATUSES = frozenset({
    "valid", "unreachable", "budget_exhausted",
    "malformed_or_timeout", "uncertain",
})


def host_protected(store, meta):
    """protected 回调的宿主权威实现：唯一核心保护谓词。"""
    return bool(store._is_core_protected_row(meta or {}))


def host_classify(meta, live=True):
    """classify 回调的宿主权威实现：core_cap 统一分类口径。"""
    return _core_cap.classify(meta or {}, live=live)


def _classify_or_none(meta, live):
    try:
        return _core_cap.classify(meta or {}, live=live)
    except Exception:
        return None


def build_proposal_fields(row):
    """H4 快照行 → 她侧 Proposal 字段（dict，键与 dataclass 同名）。

    宿主只有一个版本戳（正文＋完整 metadata＋user_confirmed 的
    哈希）：content_version 与 protection_version 同绑这一戳——
    保护信息就在 metadata 里，保护一变戳必变，双绑比双戳分离
    更严，不构成字段缺失（映射表第一节）。
    """
    version = row.get("version")
    return {
        "memory_id": row.get("memory_id") or row.get("id"),
        "content_version": version,
        "protection_version": version,
        "policy_version": POLICY_VERSION,
    }


class PendingQuestionsUnavailable(RuntimeError):
    """待问读取失败：状态未知，不许冒充「无待问」（互查 F1）。"""


def pending_memory_ids(store):
    """当前有未答待问的 memory_id 集合（pending_classification 用）。

    读取失败抛 PendingQuestionsUnavailable——「读不到」是未知，
    不是「确定没有」。旧实现吞异常返回空集，把未知洗成无待
    问、评估门随之失效（外部评审互查 F1，2026-11-27）；调用方必须
    显式处理未知，不许默认放行。
    """
    try:
        questions = store.list_pending_questions()
    except Exception as exc:
        raise PendingQuestionsUnavailable(
            "pending questions unreadable: %r" % (exc,)) from exc
    ids = set()
    for q in questions or []:
        if isinstance(q, dict) and q.get("memory_id"):
            ids.add(q["memory_id"])
    return ids


def _protection_resolved(store, memory_id):
    """逐条保护核实（互查 F2）：只认宿主 H5 核对函数的正面结论。

    口径来源：store.verify_protection_migration（立项 H5 保护
    迁移证据的核对口，以账本为准）——迁移过的行查当场证据与
    账本档位链、投影是否一致；从未迁移的行查出生档（账本 ADD
    口径）与投影是否一致。核对函数缺失、抛错、行不存在或任一
    项对不上，一律 False（未核实），朝安全侧倒。core_cap 的
    classify 只做分类（成员/档位/座位），算得出分类不等于保
    护身份已核实——旧口径拿它充数，被互查 F2 否掉。
    """
    if not memory_id:
        return False
    verify = getattr(store, "verify_protection_migration", None)
    if verify is None:
        return False
    try:
        out = verify(memory_id=memory_id)
    except Exception:
        return False
    return isinstance(out, dict) and out.get("ok") is True


def build_current(store, row, *, pending_ids=None):
    """H4 快照行 → review_proposal 的 current（现状）dict。

    每个键都由宿主现行口径现算，不许调用方手填（映射表第二
    节）。两项证据口径（外部评审互查 F1/F2，2026-11-27 修）：
      - protection_resolved：逐条走 H5 核对函数
        verify_protection_migration 的正面结论（见
        _protection_resolved），不再拿 classify 算得出充数；
      - pending_classification：待问读取失败＝未知，未知按
        「有待问」落 True 并另置 pending_unknown=True 显式标
        记，不许把读不到洗成确定无待问。
    """
    meta = row.get("meta") or {}
    live = bool(row.get("live"))
    memory_id = row.get("memory_id") or row.get("id")
    pending_unknown = False
    if pending_ids is None:
        try:
            pending_ids = pending_memory_ids(store)
        except PendingQuestionsUnavailable:
            pending_ids = set()
            pending_unknown = True
    current = build_proposal_fields(row)
    current.update({
        "live": live,
        "protection_resolved": _protection_resolved(store, memory_id),
        "readonly_projection": bool(meta.get("persona_projection")),
        "pending_classification": (
            pending_unknown or memory_id in pending_ids),
        "pending_unknown": pending_unknown,
        "metadata": copy.deepcopy(meta),
    })
    return current


def build_candidate_fields(row, *, judge_status="uncertain"):
    """H4 快照行 → curator.Candidate 字段（dict，键与 dataclass 同名）。"""
    meta = row.get("meta") or {}
    live = bool(row.get("live"))
    classification = _classify_or_none(meta, live) or {}
    tier = classification.get("protection_tier")
    try:
        rank = _provenance._credibility_rank(meta)
    except Exception:
        rank = _provenance.CREDIBILITY_UNCONFIRMED
    fields = build_proposal_fields(row)
    fields.update({
        "core": classification.get("member") is True,
        "protection": "ordinary" if tier is None else tier,
        "source_verified": rank >= _provenance.CREDIBILITY_USER,
        "judge_status": (
            judge_status if isinstance(judge_status, str) and judge_status
            else "uncertain"
        ),
    })
    return fields


def h1_proposal(fields, *, action="demote", reason="",
                instruction_source=None, idempotency_key=None,
                params=None, session=None):
    """她侧提案字段 → H1 submit_controlled_proposal 的提案 dict。

    expected_version 绑提案的 content_version（即宿主戳）。
    instruction_source / idempotency_key / session 是执行层
    供给，不从她侧协议字段推导、本层不伪造（映射表第四节）；
    缺幂等键时如实留 None——H1 会以 missing 口径拒绝，朝安全
    侧倒。
    """
    proposal = {
        "action": action,
        "memory_id": fields.get("memory_id"),
        "reason": reason,
        "instruction_source": instruction_source,
        "idempotency_key": idempotency_key,
        "expected_version": fields.get("content_version"),
    }
    if params is not None:
        proposal["params"] = params
    if session is not None:
        proposal["session"] = session
    return proposal


def receipt_summary(receipt):
    """H1 回执 → 她侧记录用的归一摘要（原回执整份另行留档）。"""
    receipt = receipt or {}
    status = receipt.get("status")
    return {
        "status": status,
        "executed": status == "executed" and receipt.get("ok") is True,
        "shadow": status == "shadow",
        "refused": status == "refused",
        "duplicate": bool(receipt.get("duplicate")),
        "reason": receipt.get("reason"),
        "question_id": receipt.get("question_id"),
        "version_before": receipt.get("version_before"),
        "version_after": receipt.get("version_after"),
    }


def correction_evidence(store, receipt, *, turn_id):
    """当轮纠正回执 → correction_receipt 的三件证据（拼装）。

    返回 (receipt_dict, old_row_dict, new_row_dict)。新旧关联
    的宿主证据在账本折叠里：ledger_state()["by_id"][旧行] =
    {state: "superseded", superseded_by: 新行, seq: 顶替事件
    序号}——顶替事件本身一条同时点名新旧两行（事件 key=旧行、
    memory_id=新行），它的 seq 即三方共用的 event_id，写作
    "ledger-seq:<seq>"（映射表第五节）。折叠里查不到这条关联
    时如实留 None，她侧判 incomplete，朝安全侧倒。

    回查口径（外部评审互查 F5，2026-11-27 修；残留同水位绑定同
    日补）：旧行是否真被顶替、新行是否真活，必须回到同一份
    稳定快照里按真实状态确认——旧行在快照里 state 须为
    superseded 且非活行，新行在同一快照里须为活行；账本折叠
    与快照任一对不上（如折叠说已顶替、快照里旧行还活着），
    old_row 如实报未顶替、她侧判 incomplete，不许只凭折叠合
    成 superseded=True 报完成。账本读或快照读失败时对应证据
    留空，同样朝 incomplete 倒。

    事件同源绑定（F5 残留）：顶替事件是另读一次 ledger_state
    拿的，它的 seq 必须落在快照自带的账本水位（快照
    ledger_seq＝冻结时刻 seq_max）之内——水位之后的事件属
    于快照之后的未来时刻，证明不了「快照里这两行状态就是
    这条事件造成的」，不许拼进本份证据。快照没带可用水位
    （宿主不提供同刻水位）时无从绑定，事件一律不认、降格
    incomplete，不许跨时刻拼装。
    """
    receipt = receipt or {}
    new_id = receipt.get("memory_id")
    evidence_receipt = {
        "turn_id": turn_id,
        "status": receipt.get("status"),
        "old_id": None,
        "new_id": new_id,
        "event_id": None,
    }
    old_row = {}
    new_row = {}
    if not new_id:
        return evidence_receipt, old_row, new_row
    # 同一份稳定快照：新旧两行的真实状态＋账本水位同源同刻读齐。
    try:
        snap = store.take_stable_snapshot()
        rows = snap.get("rows") or {}
        watermark = snap.get("ledger_seq")
    except Exception:
        rows = {}
        watermark = None
    if not isinstance(watermark, int) or isinstance(watermark, bool):
        watermark = None
    try:
        by_id = (store.ledger_state() or {}).get("by_id") or {}
    except Exception:
        by_id = {}
    candidates = []
    for mid, folded in by_id.items():
        if (isinstance(folded, dict)
                and folded.get("state") == "superseded"
                and folded.get("superseded_by") == new_id):
            candidates.append((mid, folded.get("seq")))
    # 候选事件逐条验：seq 须为整数、落在快照水位内，且它点名
    # 的新旧两行与快照里两行状态一致（旧行已顶替非活、新行
    # 活）。全过才算同源同刻的证据；一条都不过 → 未确认。
    old_id = None
    event_id = None
    confirmed = False
    snap_new = rows.get(new_id)
    for mid, seq in candidates:
        if old_id is None:
            old_id = mid
        if watermark is None:
            continue
        if not isinstance(seq, int) or isinstance(seq, bool):
            continue
        if seq > watermark:
            continue
        snap_old = rows.get(mid)
        if not (isinstance(snap_old, dict)
                and snap_old.get("state") == "superseded"
                and not snap_old.get("live")):
            continue
        if not (isinstance(snap_new, dict) and snap_new.get("live")):
            continue
        old_id = mid
        event_id = "ledger-seq:%s" % seq
        confirmed = True
        break
    evidence_receipt["old_id"] = old_id
    evidence_receipt["event_id"] = event_id
    if old_id is not None:
        old_row = {
            "id": old_id,
            "superseded": bool(confirmed),
            "superseded_by": new_id if confirmed else None,
            "event_id": event_id,
        }
    new_snap = rows.get(new_id)
    if new_snap is not None:
        new_meta = new_snap.get("meta") or {}
        new_row = {
            "id": new_id,
            "live": bool(new_snap.get("live")),
            "turn_id": new_meta.get("turn_id"),
            "event_id": event_id,
        }
    return evidence_receipt, old_row, new_row
