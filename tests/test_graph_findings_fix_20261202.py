# tests/test_graph_findings_fix_20261202.py（图谱现行缺陷 D1–D5 回归）
#
# 对应复查清单 BRANCH_REVIEW_graph_20261202.md 的 D1–D5（均存续在
# main 现行代码里）。每条先有能复现的测试，修前红、修后绿：
#   D1 sync_validity 边有效期判定与边的方向有关；
#   D2 记忆失效后共现边权重不重算、长期偏高；
#   D3 任意 6 位数字被当基金实体；
#   D4 单字联系人子串误认（“李斌”认成联系人“斌”）；
#   D5 快照版本号只写不验。

import json

from memory import ledger as _ledger
from memory.graph import (
    EDGE_COOCCURS,
    GRAPH_VERSION,
    INVALID_TS_UNKNOWN,
    MemoryGraph,
    entity_node_id,
)
from memory.graph_entities import extract_entities_free

T1 = "2026-11-01T00:00:00+08:00"
T2 = "2026-11-10T00:00:00+08:00"


def _two_mem_graph(edge_from, edge_to, kind="related"):
    """两条记忆 + 一条关系边，边的存储方向由参数定。"""
    g = MemoryGraph()
    g.add_memory("kOld", "旧的一条记忆", [("妈妈", "person")],
                 valid_at=T1, source_seq=1)
    g.add_memory("kNew", "新的一条记忆", [("姐姐", "person")],
                 valid_at=T1, source_seq=2)
    assert g.add_relation(edge_from, edge_to, kind) is True
    return g


def _relation_edge(g):
    return next(e for e in g.edges if e["kind"] in ("related", "supersede"))


def _cooccur_weight(g, name_a, name_b):
    pair = {entity_node_id(name_a), entity_node_id(name_b)}
    for e in g.edges:
        if e["kind"] == EDGE_COOCCURS and {e["from"], e["to"]} == pair:
            return e.get("weight")
    return None


# ---------- D1：sync_validity 与方向无关 ----------

def test_d1_superseded_edge_invalid_regardless_of_direction():
    """同一逻辑状态（旧的被取代、新的现行），边正着存反着存，
    同步后都必须标失效，且失效时间一致。"""
    states = {
        "kOld": _ledger.LEDGER_STATE_SUPERSEDED,
        "kNew": _ledger.LEDGER_STATE_CURRENT,
    }
    results = []
    for edge_from, edge_to in (("kOld", "kNew"), ("kNew", "kOld")):
        g = _two_mem_graph(edge_from, edge_to, kind="supersede")
        g.sync_validity(states, {"kOld": T2})
        results.append(_relation_edge(g)["invalid_at"])
    assert results == [T2, T2]


def test_d1_related_edge_invalid_regardless_of_direction():
    states = {
        "kOld": _ledger.LEDGER_STATE_DELETED,
        "kNew": _ledger.LEDGER_STATE_CURRENT,
    }
    for edge_from, edge_to in (("kOld", "kNew"), ("kNew", "kOld")):
        g = _two_mem_graph(edge_from, edge_to, kind="related")
        g.sync_validity(states, {"kOld": T2})
        assert _relation_edge(g)["invalid_at"] == T2


def test_d1_missing_invalid_ts_still_marks_edge_invalid():
    """失效时间缺失时也不能把边留成“有效”（旧实现写 None）。"""
    g = _two_mem_graph("kOld", "kNew", kind="supersede")
    g.sync_validity(
        {"kOld": _ledger.LEDGER_STATE_SUPERSEDED,
         "kNew": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert _relation_edge(g)["invalid_at"]


def test_d1_both_current_clears_invalid_at():
    """两端都现行（revive 回来）才清零——这一头不能丢。"""
    g = _two_mem_graph("kOld", "kNew")
    edge = _relation_edge(g)
    edge["invalid_at"] = T2
    g.sync_validity(
        {"kOld": _ledger.LEDGER_STATE_CURRENT,
         "kNew": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert edge["invalid_at"] is None


def test_d1_dormant_endpoint_blocks_clearing():
    """一端 dormant（只是衰减标签）、一端 current：不清零、不标失效，
    保持原样（只有两端都 current 才清零）。"""
    g = _two_mem_graph("kOld", "kNew")
    edge = _relation_edge(g)
    edge["invalid_at"] = T2
    g.sync_validity(
        {"kOld": _ledger.LEDGER_STATE_DORMANT,
         "kNew": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert edge["invalid_at"] == T2


def test_d1_dormant_endpoint_not_invalidated():
    g = _two_mem_graph("kOld", "kNew")
    g.sync_validity(
        {"kOld": _ledger.LEDGER_STATE_DORMANT,
         "kNew": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert _relation_edge(g)["invalid_at"] is None


# ---------- D2：失效后共现权重重算 ----------

def _cooccur_graph():
    g = MemoryGraph()
    g.add_memory("kA", "妈妈喝咖啡", [("妈妈", "person"), ("咖啡", "thing")],
                 valid_at=T1, source_seq=1)
    g.add_memory("kB", "姐姐喝咖啡", [("姐姐", "person"), ("咖啡", "thing")],
                 valid_at=T1, source_seq=2)
    g.add_memory("kC", "妈妈又喝咖啡", [("妈妈", "person"), ("咖啡", "thing")],
                 valid_at=T1, source_seq=3)
    return g


def test_d2_cooccurrence_weight_drops_on_mark_invalid():
    g = _cooccur_graph()
    assert _cooccur_weight(g, "妈妈", "咖啡") == 2
    g.mark_invalid("kA", T2)
    assert _cooccur_weight(g, "妈妈", "咖啡") == 1


def test_d2_cooccurrence_edge_removed_when_no_valid_memory_left():
    g = _cooccur_graph()
    g.mark_invalid("kA", T2)
    g.mark_invalid("kC", T2)
    assert _cooccur_weight(g, "妈妈", "咖啡") is None


def test_d2_cooccurrence_weight_drops_on_sync_validity():
    g = _cooccur_graph()
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_SUPERSEDED,
         "kB": _ledger.LEDGER_STATE_CURRENT,
         "kC": _ledger.LEDGER_STATE_CURRENT},
        {"kA": T2},
    )
    assert _cooccur_weight(g, "妈妈", "咖啡") == 1


def test_d2_cooccurrence_weight_restored_on_revive_sync():
    g = _cooccur_graph()
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_SUPERSEDED,
         "kB": _ledger.LEDGER_STATE_CURRENT,
         "kC": _ledger.LEDGER_STATE_CURRENT},
        {"kA": T2},
    )
    assert _cooccur_weight(g, "妈妈", "咖啡") == 1
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_CURRENT,
         "kB": _ledger.LEDGER_STATE_CURRENT,
         "kC": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert _cooccur_weight(g, "妈妈", "咖啡") == 2


# ---------- D3：6 位数字要有基金语境才认 ----------

def test_d3_room_number_and_amount_are_not_funds():
    found = extract_entities_free("我预订了202611号会议室，花了123456")
    assert ("202611", "fund") not in found
    assert ("123456", "fund") not in found


def test_d3_digits_inside_longer_number_are_not_funds():
    found = extract_entities_free("卡号是10194410，别记错了")
    assert not any(kind == "fund" for _name, kind in found)


def test_d3_known_fund_code_recognized_without_context():
    found = extract_entities_free("019441今天跌了")
    assert ("019441", "fund") in found


def test_d3_code_with_fund_name_recognized():
    found = extract_entities_free("每天定投5块买万家纳指019441")
    assert ("万家纳指", "fund") in found
    assert ("019441", "fund") in found


def test_d3_unknown_code_with_fund_context_recognized():
    found = extract_entities_free("新基金的代码是999999，可以申购了")
    assert ("999999", "fund") in found


def test_d3_unknown_code_without_context_rejected():
    found = extract_entities_free("订单号999999已经发货了")
    assert ("999999", "fund") not in found


# ---------- D4：单字联系人不许作为更长人名的子串命中 ----------

def test_d4_single_char_name_inside_longer_name_rejected():
    found = extract_entities_free("公司新来的李斌人不错")
    assert ("斌", "person") not in found


def test_d4_single_char_name_after_surname_rejected():
    found = extract_entities_free("王忱也来了")
    assert ("忱", "person") not in found


def test_d4_single_char_name_standalone_recognized():
    assert ("斌", "person") in extract_entities_free("斌今天给我发消息了")
    assert ("斌", "person") in extract_entities_free("给斌续上火花")
    assert ("忱", "person") in extract_entities_free("忱回我消息了")


def test_d4_multi_char_names_still_substring_matched():
    assert ("彭幺儿", "person") in extract_entities_free("彭幺儿回了个表情")
    assert ("罗雪榛", "person") in extract_entities_free("我跟罗雪榛说过了")
    assert ("阿彬", "person") in extract_entities_free("阿彬的火花最高")


# ---------- D5：快照版本号要校验 ----------

def test_d5_snapshot_version_mismatch_rejected(tmp_path):
    path = tmp_path / "graph_snapshot.json"
    g = MemoryGraph(path)
    g.add_memory("kA", "妈妈喝咖啡", [("妈妈", "person")],
                 valid_at=T1, source_seq=1)
    assert g.save() is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = GRAPH_VERSION + 999
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    g2 = MemoryGraph(path)
    assert g2.load() is False
    assert g2.nodes == {}


def test_d5_snapshot_missing_version_rejected(tmp_path):
    path = tmp_path / "graph_snapshot.json"
    g = MemoryGraph(path)
    g.add_memory("kA", "妈妈喝咖啡", [("妈妈", "person")],
                 valid_at=T1, source_seq=1)
    assert g.save() is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["version"]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    g2 = MemoryGraph(path)
    assert g2.load() is False


def test_d5_snapshot_current_version_loads(tmp_path):
    path = tmp_path / "graph_snapshot.json"
    g = MemoryGraph(path)
    g.add_memory("kA", "妈妈喝咖啡", [("妈妈", "person")],
                 valid_at=T1, source_seq=1)
    assert g.save() is True
    g2 = MemoryGraph(path)
    assert g2.load() is True
    assert set(g2.nodes) == set(g.nodes)


# ---------- D1 残留：占位失效时间在 edges_at 里的口径 ----------

def test_d1_unknown_invalid_ts_excluded_at_any_time():
    """失效时间不明（占位）时，边在任何时间点回查都不算成立。

    占位串 'unknown' 参与字符串比较恒大于 ISO 时间，旧口径会把
    死边在所有时间点判活；且旧兜底拿 valid_at 冒充失效时间，
    会让边在自己的有效期内就从回查里消失。两个毛病一起钉死：
    没事件时间就只许写占位，且占位边在 edges_at 里恒不成立。
    """
    g = _two_mem_graph("kOld", "kNew", kind="supersede")
    states = {
        "kOld": _ledger.LEDGER_STATE_SUPERSEDED,
        "kNew": _ledger.LEDGER_STATE_CURRENT,
    }
    g.sync_validity(states)  # 不给 invalid_ts_by_key，走占位
    edge = _relation_edge(g)
    assert edge["invalid_at"] == INVALID_TS_UNKNOWN
    for when in (T1, T2, "2027-01-01T00:00:00+08:00"):
        assert all(e["kind"] != "supersede" for e in g.edges_at(when))


def test_d1_edges_at_real_invalid_ts_window():
    """有真实失效时间时，时间点回查在窗口内成立、窗口外不成立。"""
    g = _two_mem_graph("kOld", "kNew", kind="supersede")
    states = {
        "kOld": _ledger.LEDGER_STATE_SUPERSEDED,
        "kNew": _ledger.LEDGER_STATE_CURRENT,
    }
    g.sync_validity(states, invalid_ts_by_key={"kOld": T2})
    assert any(e["kind"] == "supersede" for e in g.edges_at(T1))
    assert all(e["kind"] != "supersede" for e in g.edges_at(T2))
