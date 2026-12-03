# memory/derivation.py（派生链索引 + 审计优先名单 + 进核心依据链校验）
# 坏种子根治（2026-12-03，BOOS 拍板四点全过）的核心件：
# 一颗坏种子（记错了却被当事实存进核心的记忆）最可怕的不是它本身，
# 是它沿“进核心 → 钉住不纠 → 自主传播 → 无人察觉”四环滚成链。
# 本模块给这条链装上三样东西：
#   1. 派生索引（投影）：谁生了谁——add 事件的 derived_from、supersede
#      的新旧指针、inference 的 basis_keys、技能 source_chain 的 L1
#      证据，四路并成一张正反向都可查的表。索引是投影（和 SQLite /
#      图谱同级），随时可按账本重建，账本仍是唯一真相。
#   2. 影响面清单：一颗种子被标坏时，一句话列出它全部下游（记忆 /
#      技能 / 图谱边），清理流水线（在 sqlite_store 里）照单执行。
#   3. 审计优先名单：按下行扇出加权——被下游引用得越多、错了越伤
#      的事实，越优先推给 BOOS 抽审（环 2/环 4 的名单）。
#
# 向后兼容（方案定死）：老事件没有 derived_from 字段 → 按根节点/未知
# 处理，不回填、不改写（账本只加不改）。老数据之间的派生关系查不到，
# 影响面清单对老根条目明标“已知范围”，不假装全。
# 技能侧（2026-12-03 新 main 复核）：结晶技能的 source_chain L1 refs
# 是记忆 key，能对上的并入索引；对不上的（做法层引用、autogen 草稿
# 的 source_ids 是 task id 不是记忆 key）原样记 unresolved_refs，
# 不猜、不补。

from memory import ledger as _ledger
from memory.money_slots import KNOWN_SLOTS
from memory.provenance import _credibility_rank

# 派生方式（derived_from[].via 的取值）：推断固化 / 对话摘要 / 整理员
# 产出 / 技能结晶 / 人工标注；另有索引内部并入的三种：supersede
# （取代链）、inference_basis（推断依据）、crystallize（技能证据链）。
VIA_INFERENCE = "inference"
VIA_SUMMARY = "summary"
VIA_CURATOR = "curator"
VIA_CRYSTALLIZE = "crystallize"
VIA_MANUAL = "manual"
VIA_SUPERSEDE = "supersede"
VIA_INFERENCE_BASIS = "inference_basis"

# 审计名单里核心/钉死身份的加权（环 2/4：越重要审得越勤）。
_AUDIT_CORE_BONUS = 3
_AUDIT_PINNED_BONUS = 5

# 隔离不占核心座、与 superseded 同口径——那是 core_cap 走
# resolve_state 状态计数的既有行为，本模块不重复实现。


def normalize_derived_from(raw):
    """把 derived_from 规整成 [{"key": ..., "via": ...}]（纯函数）。

    接受三种形状：["key", ...]（via 缺省 manual）、[{"key","via"}]、
    None/其他（返回 []）。重复 key 只留第一条；空 key 丢掉。
    """
    out = []
    seen = set()
    if not isinstance(raw, (list, tuple)):
        return out
    for entry in raw:
        if isinstance(entry, str):
            key, via = entry, VIA_MANUAL
        elif isinstance(entry, dict):
            key = entry.get("key")
            via = entry.get("via") or VIA_MANUAL
        else:
            continue
        if not key or not isinstance(key, str) or key in seen:
            continue
        seen.add(key)
        out.append({"key": key, "via": via})
    return out


def _skill_node(skill_id):
    return f"skill:{skill_id}"


class DerivationIndex:
    """派生索引（投影）：key → 父/子关系，正反向都可查。

    节点三类：记忆 key（账本 add 的 key）、技能节点（"skill:<id>"）、
    推断 key（inference 事件的 key——推断本身不是记忆，但它是下游
    产物，扇出计数要算它）。构建只读账本事件与技能记录，不写任何
    东西；坏了重算，不单独备份。
    """

    def __init__(self):
        self.parents = {}    # node -> [{"key": 父, "via": ...}]
        self.children = {}   # key -> [{"node": 子, "via": ...}]
        self.known_keys = set()       # 账本里真实存在的记忆 key
        self.skill_nodes = set()      # "skill:<id>"
        self.inference_nodes = set()  # inference 的 key
        self.unresolved_refs = []     # [{"skill_id", "ref"}]
        self.graph_edges = []         # 当前有效的图谱边（已净掉作废）

    def _add_edge(self, parent_key, child_node, via):
        if not parent_key or not child_node or parent_key == child_node:
            return
        self.parents.setdefault(child_node, [])
        if not any(p["key"] == parent_key for p in self.parents[child_node]):
            self.parents[child_node].append({"key": parent_key, "via": via})
        self.children.setdefault(parent_key, [])
        if not any(c["node"] == child_node for c in self.children[parent_key]):
            self.children[parent_key].append({"node": child_node, "via": via})

    def node_kind(self, node):
        if node in self.skill_nodes:
            return "skill"
        if node in self.inference_nodes:
            return "inference"
        return "memory"

    def children_of(self, key):
        """一个 key 的全部下游（带每条的派生路径），BFS 展开、防环。

        返回 [{"node", "kind", "via", "path": [key, ..., node]}]，
        按路径长度、再按 node 排序，结果确定性可复核。
        """
        out = []
        seen = {key}
        queue = [(key, [key])]
        while queue:
            current, path = queue.pop(0)
            for edge in self.children.get(current) or []:
                node = edge["node"]
                if node in seen:
                    continue
                seen.add(node)
                node_path = path + [node]
                out.append(
                    {
                        "node": node,
                        "kind": self.node_kind(node),
                        "via": edge["via"],
                        "path": node_path,
                    }
                )
                queue.append((node, node_path))
        out.sort(key=lambda e: (len(e["path"]), str(e["node"])))
        return out

    def parents_of(self, node):
        return list(self.parents.get(node) or [])

    def fanout(self, key):
        """下游总数（审计名单排序用）：下游越多、错了越伤。"""
        return len(self.children_of(key))


def _active_graph_edges(state):
    """把账本折叠出的 graph_edges 按 seq 重放成“当前有效边”。

    add 建边、invalidate 净掉同身份的边——身份口径与
    MemoryGraph.rebuild_from_events + invalidate_edge 一致：关系边
    按 kind+from/to 认；同义词边按实体对认，作废事件带 scope 时
    只废同作用域的那条、不带 scope 时废该实体对第一条还有效的边
    （store.void_graph_edge 写的作废事件就不带 scope）。这里只算
    清单、不建图。
    """
    active = {}

    def pair_of(edge):
        return frozenset(
            [edge.get("entity_a") or "", edge.get("entity_b") or ""]
        )

    for edge in sorted(
        (state or {}).get("graph_edges") or [],
        key=lambda e: e.get("seq") or 0,
    ):
        if (edge.get("kind") or "") == "synonym":
            if (edge.get("action") or "add") == "invalidate":
                scope = edge.get("scope")
                target = None
                for ident in active:
                    if ident[0] != "synonym" or ident[1] != pair_of(edge):
                        continue
                    if scope is not None and ident[2] != scope:
                        continue
                    target = ident
                    break
                if target is not None:
                    active.pop(target, None)
            else:
                active[("synonym", pair_of(edge), edge.get("scope"))] = dict(
                    edge
                )
            continue
        ident = (edge.get("kind") or "", edge.get("from_key"), edge.get("to_key"))
        if (edge.get("action") or "add") == "invalidate":
            active.pop(ident, None)
        else:
            active[ident] = dict(edge)
    return list(active.values())


def build_index(events, state=None, skill_records=None):
    """从账本事件（+技能记录）构建派生索引（纯读，不写）。

    events：账本事件列表（read_events 的输出）；state：resolve_state
    的结果，没传就现折。skill_records：SkillRegistry.list_skills()
    的记录列表（带 source_chain），没传就不并技能边——调用方要算
    技能下游时必须传，漏传只会少算技能一类，清单里如实如此。
    """
    if state is None:
        state = _ledger.resolve_state(events)
    index = DerivationIndex()
    adds = (state or {}).get("adds") or []
    index.known_keys = {a.get("key") for a in adds if a.get("key")}
    # 1) add 的 derived_from：子 = 这条 add，父 = derived_from 里的 key。
    for entry in adds:
        child = entry.get("key")
        if not child:
            continue
        for parent in normalize_derived_from(entry.get("derived_from")):
            index._add_edge(parent["key"], child, parent["via"])
    # 2) supersede 取代链：旧 key → 新 key（事件形状见 _supersede_row）。
    id_to_key = (state or {}).get("id_to_key") or {}
    for event in events or []:
        if event.get("type") != _ledger.LEDGER_EVENT_SUPERSEDE:
            continue
        old_key = event.get("key") or id_to_key.get(event.get("supersedes_id"))
        new_key = event.get("current_key") or id_to_key.get(
            event.get("memory_id")
        )
        if old_key and new_key:
            index._add_edge(old_key, new_key, VIA_SUPERSEDE)
    # 3) inference 的 basis_keys：依据记忆 → 推断（推断是下游产物）。
    for inf_key, record in ((state or {}).get("inferences") or {}).items():
        index.inference_nodes.add(inf_key)
        for basis in record.get("basis_keys") or []:
            index._add_edge(basis, inf_key, VIA_INFERENCE_BASIS)
    # 4) 技能 source_chain 的 L1 refs：能对上记忆 key 的并入，
    #    对不上的记 unresolved_refs（不猜、不补）。
    for record in skill_records or []:
        skill_id = record.get("skill_id")
        if not skill_id:
            continue
        node = _skill_node(skill_id)
        index.skill_nodes.add(node)
        chain = record.get("source_chain") or {}
        l1_refs = []
        for level in chain.get("levels") or []:
            if isinstance(level, dict) and level.get("level") == "L1":
                l1_refs = list(level.get("refs") or [])
        for ref in l1_refs:
            # refs 的形状不统一：结晶证据有 {"id": ...} 字典形，也有
            # 纯字符串形——都先抽出候选 key 再比对；抽不出的记
            # unresolved（原样留痕），不猜、不补、不许字典进集合
            # 查询把整条索引构建打崩。
            if isinstance(ref, str):
                candidate = ref
            elif isinstance(ref, dict):
                candidate = ref.get("id") or ref.get("key")
            else:
                candidate = None
            if candidate and candidate in index.known_keys:
                index._add_edge(candidate, node, VIA_CRYSTALLIZE)
            else:
                index.unresolved_refs.append(
                    {"skill_id": skill_id, "ref": ref}
                )
    index.graph_edges = _active_graph_edges(state)
    return index


def impact_list(index, state, root_key):
    """一颗种子的影响面清单（只生成、不执行）。

    分三类列清：记忆（带派生路径与当前状态/保护档）、技能、图谱
    关系边；对照组（无关系的东西）天然不在单内。根条目是老数据
    （add 事件没记 derived_from 字段）时，清单头带 scope_note 明标
    “已知范围”——老数据之间没记的派生查不到，不假装全。
    """
    adds_by_key = {}
    for entry in (state or {}).get("adds") or []:
        if entry.get("key"):
            adds_by_key[entry["key"]] = entry
    key_states = (state or {}).get("key_states") or {}
    downstream = index.children_of(root_key)
    memories = []
    skills = []
    affected_keys = {root_key}
    for item in downstream:
        node = item["node"]
        if item["kind"] == "skill":
            skills.append(
                {
                    "skill_id": node.split(":", 1)[1],
                    "node": node,
                    "path": item["path"],
                }
            )
            continue
        if item["kind"] != "memory":
            continue
        affected_keys.add(node)
        record = adds_by_key.get(node) or {}
        meta = record.get("meta") or {}
        memories.append(
            {
                "key": node,
                "text": record.get("text") or "",
                "state": key_states.get(node),
                "protection_tier": meta.get("protection_tier"),
                "path": item["path"],
                "via": item["via"],
            }
        )
    edges = []
    for edge in index.graph_edges:
        hit = None
        if edge.get("from_key") in affected_keys:
            hit = edge.get("from_key")
        elif edge.get("to_key") in affected_keys:
            hit = edge.get("to_key")
        else:
            blob = f"{edge.get('provenance') or ''}\n{edge.get('evidence') or ''}"
            for key in affected_keys:
                if key and key in blob:
                    hit = key
                    break
        if hit is not None:
            edges.append(dict(edge, matched_key=hit))
    root_record = adds_by_key.get(root_key) or {}
    scope_note = None
    if root_record and root_record.get("derived_from") is None:
        scope_note = (
            "已知范围：根条目是派生记录上线前写入的老数据，它与同期"
            "老数据之间没记的派生关系查不到——本清单只含账本里有据"
            "可查的下游，不假装全。"
        )
    return {
        "root": root_key,
        "root_text": root_record.get("text") or "",
        "memories": memories,
        "skills": skills,
        "graph_edges": edges,
        "scope_note": scope_note,
        "counts": {
            "memories": len(memories),
            "skills": len(skills),
            "graph_edges": len(edges),
            "total": len(memories) + len(skills) + len(edges),
        },
    }


def check_core_admission(meta, derived_from, known_keys):
    """进核心的依据链硬校验（环 1，纯函数）。返回 (ok, reasons)。

    只加校验、不改判官口径：
      - 断头：derived_from 里指的父 key 在账本里不存在 → 不放行；
      - 缺失：显式要进受保护档（protection_tier 为 pinned /
        temp_pinned）的条目，若不是 BOOS 亲口的根陈述、又拿不出
        任何依据指针 → 不放行；
      - BOOS 亲口直述的新记忆是根节点（derived_from 缺省），放行。
    拦下不等于丢弃——调用方挂待问等 BOOS 裁（见 sqlite_store）。
    """
    meta = meta or {}
    parents = normalize_derived_from(derived_from)
    reasons = []
    for parent in parents:
        if parent["key"] not in (known_keys or set()):
            reasons.append(
                f"依据链断头：父记忆 {parent['key']} 在账本里不存在，"
                "凭什么进核心说不清，先挂待问。"
            )
    tier = meta.get("protection_tier")
    is_root_statement = (
        meta.get("source") == "user" and meta.get("user_confirmed") is True
    )
    if tier in ("pinned", "temp_pinned") and not is_root_statement and not parents:
        reasons.append(
            "要进受保护档却拿不出依据指针（derived_from 为空）："
            "非亲口根陈述进核心必须带齐依据链，先挂待问。"
        )
    return (len(reasons) == 0), reasons


def audit_priority_list(index, state, limit=20):
    """审计优先名单（环 2/4）：越重要、错了越伤的事实越靠前。

    分数 = 下游扇出 ×2 +（3 − 可信度级别）+ 核心加权 + 钉死加权；
    只排当前态（current）的记忆——被取代/删除/隔离的已不在信任区，
    不占抽审名额。名单只读派生索引与账本折叠态，不新增判断口径。
    返回 [{"key", "text", "fanout", "score", "reasons"}]，同分按
    key 排序，结果确定性可复核。
    """
    adds_by_key = {}
    for entry in (state or {}).get("adds") or []:
        if entry.get("key"):
            adds_by_key[entry["key"]] = entry
    key_states = (state or {}).get("key_states") or {}
    scored = []
    for key, record in adds_by_key.items():
        if key_states.get(key) not in (None, _ledger.LEDGER_STATE_CURRENT):
            continue
        meta = dict(record.get("meta") or {})
        fanout = index.fanout(key)
        rank = _credibility_rank(
            {
                "source": meta.get("source"),
                "user_confirmed": meta.get("user_confirmed"),
                "confidence": meta.get("confidence"),
                "slot": meta.get("slot"),
            }
        )
        score = fanout * 2 + (3 - rank)
        reasons = [f"下游 {fanout} 件"]
        if _is_core_like(meta):
            score += _AUDIT_CORE_BONUS
            reasons.append("核心记忆")
        if meta.get("protection_tier") in ("pinned", "temp_pinned"):
            score += _AUDIT_PINNED_BONUS
            reasons.append("钉死/受保护")
        if rank <= 1:
            reasons.append("可信度级别低")
        scored.append(
            {
                "key": key,
                "text": record.get("text") or "",
                "fanout": fanout,
                "score": score,
                "reasons": reasons,
            }
        )
    scored.sort(key=lambda e: (-e["score"], str(e["key"])))
    return scored[:limit]


def _is_core_like(meta):
    """核心身份的粗判（只给审计加权用，判定口径仍以 provenance 为准）。

    已知槽位、或 BOOS 亲口确认——与 _is_core_memory 同源信号，这里
    只读 meta 原始字段，不引第二套判定。
    """
    if meta.get("slot") in KNOWN_SLOTS:
        return True
    return meta.get("source") == "user" and meta.get("user_confirmed") is True
