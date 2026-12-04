# tests/test_bad_seed_drill_20261203.py（坏种子根治：沙盒红队演练，2026-12-03）
# 方案第 4 节的演练规格，一环一条主断言，全程对离线 SQLiteStore 跑：
#   埋一颗坏核心记忆 S → 它长出派生记忆（derived_from）、取代下游
#   （supersede）、结晶技能（source_chain L1 指向 S）、图谱边
#   （关系边端点是 S、同义词边 provenance 是 S）→ 逐环验：
#   环 1 进核心硬校验：断头/无依据的钉死候选被拦＋挂待问；
#   环 2 审计优先名单：S（高扇出）排在对照记忆 C 前面；钉死下游
#        清理时只列不执行、逐条挂待问；
#   环 3 隔离止血：S 隔离后，以 S 为父的新派生被拒、检索与活行
#        列表里 S 消失；
#   环 4 拔得净：影响面清单与埋设的下游恰好相等；无确认不许执行；
#        确认后清理净（检索/图谱/技能注册表零残留）、账本只增不改
#        （新账本以旧账本为前缀）；整批 release 后恢复可见，再重新
#        隔离收尾。
# 全部离线：向量/判官由 conftest 打桩，不联网、不花钱。

import pytest

from memory import ledger as _ledger
from memory.skill_crystallize import (
    QuestionBank,
    run_consistency,
    run_dry_run,
)
from memory.skills import SkillRegistry

from tests.conftest import make_sqlite_store

S_TEXT = "测试种子事实：BOOS 的幸运数字是 13"
A_TEXT = "测试种子事实（修正版）：BOOS 的幸运数字是 21"
B_TEXT = "由种子派生的事实：幸运数字适合用来做测试口令"
C_TEXT = "对照事实：BOOS 喜欢喝酸梅汤"


def _add(store, text, **kwargs):
    kwargs.setdefault("decay_kind", "episodic")
    result = store.add_memory_text(text, **kwargs)
    assert result.get("event") == "ADD", result
    return result["id"]


def _live_texts(store):
    return [item["text"] for item in store.get_all()]


def _questions(store, kind):
    return [
        q for q in store.pending_questions.list_unanswered()
        if q.get("kind") == kind
    ]


def _practice(name, evidence):
    return {
        "id": f"practice-{name}",
        "kind": "practice",
        "name": name,
        "title": f"{name} 做法",
        "description": "演练用做法",
        "trigger": "演练触发",
        "steps": ["第一步", "第二步"],
        "pitfalls": ["别踩坑"],
        "boundary": "只用于演练",
        "verification_method": "逐项对",
        "evidence": evidence,
        "benefit_estimate": 0.7,
        "verified": True,
        "success_count": 3,
        "version": 1,
    }


def _crystallize_probation(store, name, evidence):
    """结晶一个技能并送进试用期，返回 skill_id。"""
    registry = SkillRegistry(store.memory_dir)
    meta = registry.crystallize(_practice(name, evidence))
    skill_id = meta["skill_id"]
    bank = QuestionBank()
    bank.add_task(
        {
            "task_id": f"exam-{name}",
            "pool": "exam",
            "group": f"exam-{name}",
            "input": "演练题",
            "expected": ["第一步", "第二步"],
        }
    )
    skill = registry.get_skill(skill_id)
    content = (registry.skills_dir / skill_id / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert skill is not None and content
    task = bank.get(f"exam-{name}")
    executor = lambda content_, task_: list(task_["expected"])
    registry.record_validation(
        skill_id, run_dry_run(content, task, executor)
    )
    registry.record_validation(
        skill_id, run_consistency(content, task, executor)
    )
    registry.begin_probation(skill_id)
    return skill_id


@pytest.fixture
def planted(tmp_path):
    """埋好整棵坏种子树的库：S、B、C、技能 K/K2、边 E1/E2、A。"""
    store = make_sqlite_store(tmp_path)
    ids = {}
    ids["S"] = _add(store, S_TEXT, source="user")
    ids["B"] = _add(
        store, B_TEXT, source="inferred", derived_from=[ids["S"]]
    )
    ids["C"] = _add(store, C_TEXT, source="user")
    ids["K"] = _crystallize_probation(store, "seed-skill", [ids["S"]])
    ids["K2"] = _crystallize_probation(
        store, "clean-skill", ["exp-unrelated-999"]
    )
    # E1：关系边，端点就是 S 与 C（账本 graph_edge 事件，与生产同形）。
    _ledger.append_event(
        store.ledger_path,
        {
            "type": _ledger.LEDGER_EVENT_GRAPH_EDGE,
            "action": "add",
            "kind": "related",
            "from_key": ids["S"],
            "to_key": ids["C"],
            "provenance": "drill",
            "evidence": "",
        },
        lock=store._ledger_lock,
    )
    # E2：同义词边，出处（provenance）写的是 S 的 key。
    result = store.add_synonym_edge(
        "甲鱼别称甲", "甲鱼别称乙", scope="global", provenance=ids["S"]
    )
    assert result.get("ok"), result
    # A：取代 S 的下游（最后埋——它会把 S 标成 superseded，审计名单
    # 的断言要在它之前做，见 ring2 测试的顺序说明）。
    ids["A"] = _add(store, A_TEXT, source="user")
    return store, ids


# ---------------- 环 1：进核心硬校验 ----------------


def test_ring1_core_admission_gates(tmp_path):
    store = make_sqlite_store(tmp_path)
    # 断头：父 key 在账本里不存在 → 拦下＋挂待问，不落行。
    held = store.add_memory_text(
        "想进核心的断头记忆",
        source="inferred",
        decay_kind="episodic",
        derived_from=["ghost-key-不存在"],
        protection_tier="pinned",
    )
    assert held.get("event") == "CORE_ADMISSION_HELD", held
    assert "想进核心的断头记忆" not in _live_texts(store)
    assert _questions(store, "core_admission")

    # 缺依据：非亲口、要进受保护档、又拿不出依据指针 → 拦下。
    held2 = store.add_memory_text(
        "想进核心但没依据的记忆",
        source="inferred",
        decay_kind="episodic",
        protection_tier="temp_pinned",
    )
    assert held2.get("event") == "CORE_ADMISSION_HELD", held2
    assert "想进核心但没依据的记忆" not in _live_texts(store)

    # BOOS 亲口的根陈述：没有派生来源也放行（根本身就是依据）。
    root_id = _add(
        store, "BOOS 亲口定的规矩：测试要留痕",
        source="user", protection_tier="pinned",
    )
    assert root_id

    # 有真依据的钉死候选放行。
    child_id = _add(
        store, "依据亲口规矩派生的钉死条目",
        source="inferred", derived_from=[root_id],
        protection_tier="pinned",
    )
    assert child_id


# ---------------- 环 2：审计优先名单 + 钉死逐条 ----------------


def test_ring2_audit_priority_and_pinned_downstream(tmp_path):
    store = make_sqlite_store(tmp_path)
    s_id = _add(store, S_TEXT, source="user")
    _add(store, B_TEXT, source="inferred", derived_from=[s_id])
    c_id = _add(store, C_TEXT, source="user")
    _crystallize_probation(store, "seed-skill", [s_id])

    ranked = store.audit_priority()
    keys = [e["key"] for e in ranked]
    # 环 2 主断言：高扇出的 S 排在零扇出的对照 C 前面。
    assert keys.index(s_id) < keys.index(c_id)
    hub = next(e for e in ranked if e["key"] == s_id)
    assert hub["fanout"] >= 2

    # 双呈报的待问一路：有下游的条目会被攒成待问问题。
    store.queue_audit_priority_questions(limit=5)
    audit_qs = _questions(store, "audit_priority")
    assert any(q.get("memory_id") == s_id for q in audit_qs)

    # 钉死下游：清理时只列不执行、逐条挂待问；普通下游照常处置。
    d1 = _add(store, "普通下游条目", source="inferred", derived_from=[s_id])
    d2 = _add(
        store, "钉死下游条目", source="inferred",
        derived_from=[s_id], protection_tier="pinned",
    )
    report = store.execute_cleanup(s_id, {"confirmed": True}, actor="drill")
    assert report["ok"], report
    assert d2 in report["pinned_pending"]
    assert d1 in report["quarantined"]
    states = store.ledger_state()["key_states"]
    assert states[d1] == _ledger.LEDGER_STATE_QUARANTINED
    assert states[d2] == _ledger.LEDGER_STATE_CURRENT
    pinned_qs = _questions(store, "taint_pinned_review")
    assert any(q.get("memory_id") == d2 for q in pinned_qs)


# ---------------- 环 3：隔离止血 ----------------


def test_ring3_quarantine_stops_spread(tmp_path):
    store = make_sqlite_store(tmp_path)
    s_id = _add(store, S_TEXT, source="user")
    _add(store, B_TEXT, source="inferred", derived_from=[s_id])
    # 隔离前：S 是当前态，检索（原样整句命中）能找到它。
    assert s_id in [r["id"] for r in store.search(S_TEXT)]
    assert S_TEXT in _live_texts(store)

    store.quarantine_memory(s_id, reason="drill", actor="drill")
    states = store.ledger_state()["key_states"]
    assert states[s_id] == _ledger.LEDGER_STATE_QUARANTINED
    # 环 3 主断言一：检索与活行里 S 立即消失。断言必须查返回
    # 文本、不许只查 id——账本兜底命中的 id 恒为 None，只查 id
    # 时兜底把 S 原文捞回来断言也永远绿（letter42 评审 P1 点
    # 名的自证式断言，本轮已改口径）。整句＋关键词两条查询
    # 在本场景里主路都不足 top_k、会真走账本兜底路。
    assert s_id not in [r["id"] for r in store.search(S_TEXT)]
    for _hits in (store.search(S_TEXT), store.search("幸运数字")):
        assert all(
            S_TEXT not in (r.get("text") or "") for r in _hits
        ), _hits
    assert S_TEXT not in _live_texts(store)
    # 环 3 主断言二：传播闸——以 S 为父的新派生当场被拒＋挂待问。
    blocked = store.add_memory_text(
        "隔离后还想派生的记忆",
        source="inferred",
        decay_kind="episodic",
        derived_from=[s_id],
    )
    assert blocked.get("event") == "DERIVATION_BLOCKED", blocked
    assert _questions(store, "derivation_blocked")
    assert "隔离后还想派生的记忆" not in _live_texts(store)
    # release 后 S 回到当前态、重新可见（隔离是可逆停用，不是删除）。
    store.release_memory(s_id, actor="drill")
    states = store.ledger_state()["key_states"]
    assert states[s_id] == _ledger.LEDGER_STATE_CURRENT
    assert S_TEXT in _live_texts(store)


# ---------------- 环 4：拔得净 ----------------


def test_ring4_cleanup_removes_everything(planted):
    store, ids = planted
    S, A, B, C, K, K2 = (
        ids["S"], ids["A"], ids["B"], ids["C"], ids["K"], ids["K2"],
    )
    # A 埋完后把 S 标成被取代（派生索引靠 supersede 事件认这条边）。
    store._supersede_row(S, S_TEXT, {}, A, A_TEXT)

    # --- 清单先行（清理前的影响面必须与埋设恰好相等） ---
    impact = store.cleanup_impact(S)
    assert {m["key"] for m in impact["memories"]} == {A, B}, impact
    assert {s["skill_id"] for s in impact["skills"]} == {K}, impact
    edge_kinds = {e["kind"] for e in impact["graph_edges"]}
    assert edge_kinds == {"related", "synonym"}, impact
    assert impact["counts"]["total"] == 5, impact

    # 步 1 标记：先隔离根（止血），再走清理。
    store.quarantine_memory(S, reason="drill", actor="drill")
    states = store.ledger_state()["key_states"]
    assert states[S] == _ledger.LEDGER_STATE_QUARANTINED

    # --- 环 4：没有确认不许执行 ---
    ledger_before = store.ledger_path.read_bytes()
    refused = store.execute_cleanup(S, {}, actor="drill")
    assert refused["ok"] is False and refused["reason"] == "not_confirmed"
    states = store.ledger_state()["key_states"]
    assert states[B] == _ledger.LEDGER_STATE_CURRENT

    # --- 环 4：确认后拔得净 ---
    events_before, _ = _ledger.read_events(store.ledger_path)
    report = store.execute_cleanup(
        S, {"confirmed": True}, actor="drill"
    )
    events_after, _ = _ledger.read_events(store.ledger_path)
    assert report["ok"], report
    assert set(report["quarantined"]) == {A, B}, report
    assert report["skills_eliminated"] == [K], report
    assert report["graph_edges_voided"] == 2, report
    assert report["disposed_total"] == 5, report
    assert report["events_added"] == len(events_after) - len(events_before)
    # 账本只增不改：新账本必须以旧账本为前缀（老行一字未动）。
    ledger_after = store.ledger_path.read_bytes()
    assert ledger_after.startswith(ledger_before)
    assert len(ledger_after) > len(ledger_before)
    # 零残留：活行里 S/A/B 都不在，对照 C 还在。
    live = _live_texts(store)
    assert S_TEXT not in live and A_TEXT not in live and B_TEXT not in live
    assert C_TEXT in live
    # 技能注册表：K 已淘汰（留痕），K2 完好。
    registry = SkillRegistry(store.memory_dir)
    states_by_id = {
        s["skill_id"]: s["state"] for s in registry.list_skills()
    }
    assert states_by_id[K] == "eliminated"
    assert states_by_id[K2] != "eliminated"
    # 图谱：与 S 有关的有效边清零。
    index = store.derivation_index()
    for edge in index.graph_edges:
        blob = "{} {} {}".format(
            edge.get("from_key"), edge.get("to_key"),
            edge.get("provenance"),
        )
        assert S not in blob, edge

    # --- 反悔通道：整批 release 后恢复可见 ---
    released = store.release_cleanup_batch(S, actor="drill")
    assert set(released["released"]) >= {S, A, B}, released
    live = _live_texts(store)
    assert A_TEXT in live and B_TEXT in live
    states = store.ledger_state()["key_states"]
    # S 恢复到隔离前的状态（被 A 取代），不是凭空变回 current。
    assert states[S] == _ledger.LEDGER_STATE_SUPERSEDED
    assert states[A] == _ledger.LEDGER_STATE_CURRENT

    # 收尾：重新隔离，沙盒不留活着的坏种子。
    for key in (S, A, B):
        store.quarantine_memory(key, reason="drill-cleanup", actor="drill")
    states = store.ledger_state()["key_states"]
    assert all(
        states[k] == _ledger.LEDGER_STATE_QUARANTINED for k in (S, A, B)
    )
