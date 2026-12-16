# tests/test_fake_residence_correction_20261211.py
# 假住所事故回归：纠正元话语不得当新事实；无槽位/话题证据的碎片
# 不得套唯一住所行；透视不得漏纠正/冲突落行。全部虚构夹具、零真 API。

import json

import pytest

from memory import ledger as _ledger
from memory.correction_text import _detect_correction
from memory.sqlite_store import SQLiteStore, _looks_like_fact
from memory.timeutil import _now_iso
from tools.turn_trace import build_memory_actions_from_receipt, sanitize_turn_trace

ACCIDENT = "不对，刚说错了，不是细尖。我平时喜欢粗一点的钢笔，细的写着累"
OLD_PEN = "对了，我平时写字都喜欢用细尖的钢笔"
NEW_PEN = "我平时喜欢粗一点的钢笔，细的写着累"
OLD_HOME = "用户住在虚构城"


def _mock_judge(self, text, candidates, context=None):
    if "粗" not in (text or ""):
        return None
    for cand in candidates or []:
        if "细尖的钢笔" in (cand.get("text") or ""):
            return {
                "should_supersede": True,
                "target_id": cand.get("id"),
                "provider": "mock",
                "model": "mock",
                "slot": "喜欢用的钢笔",
                "reason": "mock",
            }
    return None


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(SQLiteStore, "_embed_text", lambda self, text: None)
    monkeypatch.setattr(SQLiteStore, "_ask_semantic_judge", _mock_judge)
    monkeypatch.setattr(
        SQLiteStore, "_ask_importance_judge",
        lambda self, text, context=None: None,
    )
    monkeypatch.setattr(SQLiteStore, "_judge_degraded", lambda self: False)
    s = SQLiteStore(memory_dir=str(tmp_path / "memory"))
    s.organizing_router = lambda: None
    return s


def _plant(store, text, **meta_over):
    created_at = _now_iso()
    key = _ledger.ledger_event_key(text, created_at + text + str(meta_over))
    meta = {
        "source": "user", "confidence": 1.0, "user_confirmed": True,
        "created_at": created_at, "write_seq": 1, "turn_id": None,
        "slot": None, "is_rule": False, "curated": False,
        "decay_kind": "episodic", "importance": "normal",
        "event_date": None,
    }
    meta.update(meta_over)
    store._insert_memory_row(key, text, meta, None)
    return key


def _plant_home(store, text=OLD_HOME, **over):
    meta = {"source": "inferred", "confidence": 0.7, "user_confirmed": False}
    meta.update(over)
    return _plant(store, text, **meta)


def _turn(store, text, turn_id, before=None):
    messages = list(before or [])
    messages += [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "好的"},
    ]
    receipt = store.save_turn(messages, turn_id=turn_id)
    thread = getattr(store, "_turn_organize_thread", None)
    if thread is not None and thread.is_alive():
        thread.join(timeout=30)
    return receipt


def _live(store):
    return [r[0] for r in store._conn.execute(
        "SELECT text FROM memories WHERE superseded=0 AND deleted=0 "
        "AND voided=0 ORDER BY rowid"
    ).fetchall()]


def _assert_no_fake(store, *bad):
    live = _live(store)
    for text in live:
        for token in bad:
            assert token not in text, live


# ---------- 源头：元话语跳过、取真事实 ----------

@pytest.mark.parametrize("text,expected", [
    (ACCIDENT, NEW_PEN),
    ("不对，刚才说错了，不是细尖。我平时喜欢粗一点的钢笔",
     "我平时喜欢粗一点的钢笔"),
    ("不对，口误了，不是寒原。我喜欢吃面", "我喜欢吃面"),
    ("不对，打错字了，不是A。我是说B", "我是说B"),
    ("错了，记岔了，不是昨天。是前天", "是前天"),
    ("不对，我刚才说错了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，刚说错了。我平时喜欢粗一点的钢笔", "我平时喜欢粗一点的钢笔"),
    ("说错了，不是细尖。我平时喜欢粗一点的钢笔", "我平时喜欢粗一点的钢笔"),
    ("不对，记错了，我喜欢粗尖", "我喜欢粗尖"),
    ("不对，写错了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，搞错了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
])
def test_detect_skips_correction_meta_and_takes_true_fact(text, expected):
    detected = _detect_correction(text)
    assert detected is not None, text
    assert detected["fact"] == expected, detected


@pytest.mark.parametrize("text", [
    "刚说错了", "刚才说错了", "我刚才说错了", "口误了", "打错字了",
    "记岔了", "记错了", "写错了", "讲错了", "搞错了",
    "不对，刚说错了，不是细尖", "用户住在刚说错", "我叫刚说错",
])
def test_meta_fragment_is_not_a_fact(text):
    assert _looks_like_fact(text)[0] is False, text


# ---------- 事故两条落库路 + 库形 ----------

def test_accident_direct_path_shape_no_fake_true_preference_lands(store):
    _plant_home(store)
    _plant(store, OLD_PEN, decay_kind="stable")
    receipt = _turn(store, ACCIDENT, "fake-res-direct")
    assert OLD_HOME in _live(store)
    assert NEW_PEN in _live(store), (receipt, _live(store))
    assert OLD_PEN not in _live(store)
    _assert_no_fake(store, "刚说错", "说错了")
    assert not any(
        q.get("kind") == "conflict"
        for q in store.pending_questions.find_questions()
    )


def test_accident_production_shape_core_plus_inferred_no_fake(store):
    _plant_home(store)
    _plant(store, "我住在虚构核心居", curated=True, decay_kind="stable")
    _plant(store, OLD_PEN, decay_kind="stable")
    receipt = _turn(store, ACCIDENT, "fake-res-prodlike")
    assert OLD_HOME in _live(store)
    assert NEW_PEN in _live(store), (receipt, _live(store))
    _assert_no_fake(store, "刚说错", "说错了")


@pytest.mark.parametrize("shape", ["zero", "multiple", "confirmed", "core"])
def test_accident_residence_library_shapes(store, shape):
    homes = []
    if shape == "multiple":
        homes = [OLD_HOME, "用户住在虚构镇"]
        for h in homes:
            _plant_home(store, h)
    elif shape == "confirmed":
        homes = [OLD_HOME]
        _plant(store, OLD_HOME)  # user_confirmed / 1.0
    elif shape == "core":
        homes = [OLD_HOME]
        _plant(store, OLD_HOME, curated=True, decay_kind="stable")
    _plant(store, OLD_PEN, decay_kind="stable")
    _turn(store, ACCIDENT, f"fake-res-{shape}")
    for h in homes:
        assert h in _live(store), _live(store)
    assert NEW_PEN in _live(store)
    _assert_no_fake(store, "刚说错", "说错了")


# ---------- 外部评审十条变体端到端（第 7/8 条单独断言语义） ----------

@pytest.mark.parametrize("idx,text,bad", [
    (1, "不对，刚说错了，不是细尖。我平时喜欢粗一点的钢笔", "刚说错"),
    (2, "不对，刚才说错了，不是细尖。我平时喜欢粗一点的钢笔", "刚才说错"),
    (3, "不对，口误了，不是寒原。我喜欢吃面", "住在口误"),
    (4, "不对，打错字了，不是A。我是说B", "住在打错字"),
    (5, "错了，记岔了，不是昨天。是前天", "住在记岔"),
    (6, "不对，我刚才说错了，不是细尖。我喜欢粗尖", "说错"),
    (9, "不对，刚说错了。我平时喜欢粗一点的钢笔", "刚说错"),
    (10, "说错了，不是细尖。我平时喜欢粗一点的钢笔", "住在说错"),
])
def test_hajimi_meta_variants_never_shell_residence(store, idx, text, bad):
    _plant_home(store)
    _plant(store, OLD_PEN, decay_kind="stable")
    _turn(store, text, f"fake-res-variant-{idx}")
    assert OLD_HOME in _live(store)
    _assert_no_fake(store, bad)
    # 元话语碎片本身也不许冒充记忆行
    for live in _live(store):
        assert live.rstrip("。！") not in {
            "刚说错了", "刚才说错了", "口误了", "打错字了", "记岔了", "说错了",
        }


def test_hajimi_variant7_full_residence_sentence_still_works(store):
    _plant_home(store)
    _turn(store, "不对，我住潮港", "fake-res-variant-7")
    assert "我住潮港" in _live(store)


def test_hajimi_variant8_bare_fragment_without_anchor_is_held(store):
    _plant_home(store)
    receipt = _turn(store, "不对，枫汀", "fake-res-variant-8")
    assert _live(store) == [OLD_HOME]
    assert receipt["held"], receipt


def test_non_meta_unanchored_fragment_not_shell_by_blacklist(store):
    # 「绿色」不在任何元话语词表里：靠话题锚定拦，不是穷举黑名单。
    _plant_home(store)
    receipt = _turn(store, "不对，绿色", "fake-res-green")
    assert _live(store) == [OLD_HOME]
    assert receipt["held"], receipt


# ---------- 正经纠正不误伤 ----------

def test_should_be_shenzhen_with_residence_context(store):
    store.add_memory_text("我住寒原", source="user")
    receipt = _turn(
        store, "不对，应该是枫汀", "fake-res-should",
        before=[{"role": "assistant", "content": "你现在住哪里？"}],
    )
    assert _live(store) == ["我住枫汀"], (receipt, _live(store))


def test_negated_old_residence_value_is_anchor(store):
    store.add_memory_text("我住寒原", source="user")
    _turn(store, "不是寒原，是枫汀", "fake-res-negated-old")
    assert "我住枫汀" in _live(store), _live(store)


def test_moved_to_shenzhen_still_works(store):
    store.add_memory_text("我住寒原", source="user")
    _turn(store, "我搬到枫汀了", "fake-res-moved")
    assert "我住枫汀" in _live(store), _live(store)


def test_meta_then_true_residence_fact_still_stored(store):
    _plant_home(store)
    _turn(store, "不对，刚说错了。我搬到虚构新城了", "fake-res-meta-true")
    assert any("虚构新城" in t for t in _live(store)), _live(store)
    _assert_no_fake(store, "刚说错")


def test_name_slots_never_fragment_shelled(store):
    _plant(store, "我叫虚构甲", slot="user_name")
    _plant(store, "你叫虚构乙", slot="agent_name")
    assert store._complete_correction_fragment(
        "枫汀", context_text="你现在住哪里？", current_text="不对，枫汀"
    ) == "枫汀"


def test_direct_fragment_completion_requires_anchor(store):
    _plant(store, "我住寒原", slot="residence")
    assert store._complete_correction_fragment("枫汀") == "枫汀"
    assert store._complete_correction_fragment(
        "枫汀", context_text="你现在住哪里？不对，应该是枫汀",
        current_text="不对，应该是枫汀",
    ) == "我住枫汀"
    assert store._complete_correction_fragment(
        "刚说错了", context_text="你现在住哪里？",
        current_text="不对，刚说错了",
    ) == "刚说错了"


# ---------- 透视：纠正/冲突/直路都不漏，且不带原文 ----------

def test_trace_records_supersede_and_conflict_pending():
    receipt = {
        "results": [
            {"id": "m1", "event": "SUPERSEDE", "memory": "记忆原文甲",
             "old_text": "旧原文甲"},
            {"id": "m2", "event": "CONFLICT_PENDING", "memory": "记忆原文乙",
             "old_text": "旧原文乙"},
            {"id": "m3", "event": "ADD", "memory": "记忆原文丙"},
        ],
        "held": [], "dropped": [],
    }
    actions = build_memory_actions_from_receipt(receipt)
    assert [(a["action"], a["id"]) for a in actions] == [
        ("supersede", "m1"), ("conflict_pending", "m2"), ("store", "m3"),
    ]
    clean = sanitize_turn_trace({"turn_id": "t", "memory_actions": actions})
    assert clean["memory_actions"] == actions
    assert "原文" not in json.dumps(clean, ensure_ascii=False)


@pytest.mark.parametrize("status,action", [
    ("updated", "supersede"),
    ("pending_question", "conflict_pending"),
])
def test_trace_records_direct_correction_missing_from_results(status, action):
    # 维护者诊断的直路：第一次 correct_memory 落行，results 里没有它。
    receipt = {
        "results": [], "held": [], "dropped": [],
        "correction": {
            "status": status, "memory_id": "m-direct",
            "new_text": "新原文", "old_text": "旧原文",
        },
    }
    actions = build_memory_actions_from_receipt(receipt)
    assert [(a["action"], a["id"]) for a in actions] == [(action, "m-direct")]


def test_trace_does_not_duplicate_correction_already_in_results():
    receipt = {
        "results": [{"id": "m1", "event": "SUPERSEDE", "memory": "x"}],
        "held": [], "dropped": [],
        "correction": {"status": "updated", "memory_id": "m1"},
    }
    assert len(build_memory_actions_from_receipt(receipt)) == 1


def test_change_to_fragment_with_residence_context(store):
    store.add_memory_text("我住寒原", source="user")
    _turn(store, "换成枫汀了", "fake-res-change-to",
          before=[{"role": "assistant", "content": "你现在住哪里？"}])
    assert _live(store) == ["我住枫汀"]


def test_predicate_correction_is_not_bare_fragment(store):
    assert store._correction_fragment_value("杯子不是左边，放右边") is None
    assert store._correction_fragment_value("杯子放右边") is None


def test_plan_change_meta_new_value_rejected():
    assert _detect_correction("雾泽不去了，换成刚说错了") is None


def test_direct_correction_and_store_reject_meta(store):
    _plant_home(store)
    out = store.correct_memory(OLD_HOME, "用户住在刚说错",
                               explicit_correction=True)
    assert out["status"] == "failed", out
    saved = store.add_memory_text("刚说错了", source="user",
                                  decay_kind="episodic")
    assert saved.get("event") != "ADD", saved
    assert _live(store) == [OLD_HOME]


# ---------- 返修（外部评审窄审查）：锚定收紧 / 谓语纠正 / 元话语变体 ----------

@pytest.mark.parametrize("context", [
    "好的，记住了", "我忍不住笑了", "住宿安排好了", "今晚住酒店",
    "程序卡住了", "把网站地址发我", "邮箱地址发我", "收货地址填好了",
    "IP地址是多少", "帮忙搬东西", "住在酒店里", "记住这个钢笔",
    "记住在心里", "老家在寒原",
])
def test_residence_anchor_rejects_non_residence_zhu_and_address(store, context):
    _plant(store, "我住寒原", slot="residence")
    assert store._complete_correction_fragment(
        "绿色", context_text=context, current_text="不对，绿色"
    ) == "绿色", context


@pytest.mark.parametrize("context", [
    "你现在住哪里？", "你住寒原吗？", "准备搬家了", "你的地址是？",
    "家庭地址变了", "定居在哪？", "住处换了", "我家在寒原",
])
def test_residence_anchor_accepts_true_residence_topics(store, context):
    _plant(store, "我住寒原", slot="residence")
    assert store._complete_correction_fragment(
        "枫汀", context_text=context, current_text="不对，枫汀"
    ) == "我住枫汀", context


def test_bare_zhu_fragment_is_its_own_residence_anchor(store):
    _plant(store, "我住寒原", slot="residence")
    assert store._complete_correction_fragment(
        "住枫汀", current_text="不对，住枫汀"
    ) == "我住枫汀"


def test_remembered_last_turn_does_not_shell_green_e2e(store):
    _plant_home(store)
    receipt = _turn(
        store, "不对，绿色", "fake-res-remembered",
        before=[{"role": "user", "content": "记住我喜欢钢笔"},
                {"role": "assistant", "content": "好的，记住了"}],
    )
    assert _live(store) == [OLD_HOME], receipt
    assert receipt["held"], receipt


@pytest.mark.parametrize("old,new", [
    ("钥匙挂窗边", "钥匙挂门口"),
    ("后天出发", "明天出发"),
    ("周二面试", "周三面试"),
    ("猫睡阳台", "猫睡沙发"),
    ("闹钟调六点", "闹钟调七点"),
])
def test_unanchored_predicate_correction_updates_old_memory_e2e(store, old, new):
    _plant(store, old)
    _plant_home(store)
    receipt = _turn(store, f"不对，{new}", f"fake-res-pred-{new}")
    assert new in _live(store), (receipt, _live(store))
    assert old not in _live(store)
    assert OLD_HOME in _live(store)
    assert not receipt["held"], receipt


def test_unanchored_bare_fragment_never_touches_slot_row(store):
    # 碎片可以试着命中非槽位旧行，但单值槽纠正必须有锚定：
    # 「虚构新城」和住所行再像，也不许把住所顶成光秃秃的碎片。
    _plant_home(store)
    receipt = _turn(store, "不对，虚构新城", "fake-res-bare-slot")
    assert _live(store) == [OLD_HOME], receipt
    assert receipt["held"], receipt


def test_unanchored_fragment_without_any_old_memory_is_held_not_stored(store):
    _plant_home(store)
    receipt = _turn(store, "不对，钥匙挂门口", "fake-res-pred-nomatch")
    assert _live(store) == [OLD_HOME], receipt
    assert receipt["held"], receipt


@pytest.mark.parametrize("text,expected", [
    ("不对，我嘴瓢了，不是细尖。我平时喜欢粗一点的钢笔",
     "我平时喜欢粗一点的钢笔"),
    ("不对，手误了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，我说反了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，我记反了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，写反了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，说串了，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
    ("不对，打错了字，不是细尖。我喜欢粗尖", "我喜欢粗尖"),
])
def test_more_meta_variants_skipped(text, expected):
    detected = _detect_correction(text)
    assert detected is not None and detected["fact"] == expected, detected


def test_wo_meta_variant_not_stored_e2e(store):
    _plant_home(store)
    _turn(store, "不对，我嘴瓢了，不是细尖。我平时喜欢粗一点的钢笔",
          "fake-res-zuipiao")
    assert "我平时喜欢粗一点的钢笔" in _live(store)
    _assert_no_fake(store, "嘴瓢")


def test_negated_old_value_needs_right_boundary(store):
    store.add_memory_text("我住寒原", source="user")
    assert store._complete_correction_fragment(
        "烧鹅", current_text="不是寒原烤鸭，是烧鹅") == "烧鹅"
    receipt = _turn(store, "不是寒原烤鸭，是烧鹅", "fake-res-duck")
    assert "我住寒原" in _live(store), (receipt, _live(store))
    _assert_no_fake(store, "住烧鹅", "住在烧鹅")


def test_trace_pending_question_with_only_question_id():
    receipt = {
        "results": [], "held": [], "dropped": [],
        "correction": {"status": "pending_question", "memory_id": None,
                       "question_id": "q-only"},
    }
    actions = build_memory_actions_from_receipt(receipt)
    assert [(a["action"], a["id"], a["question_id"]) for a in actions] == [
        ("conflict_pending", None, "q-only")]


def test_trace_real_save_turn_receipt_integration(store):
    _plant_home(store)
    receipt = _turn(
        store, "不对，应该是枫汀", "fake-res-trace-real",
        before=[{"role": "assistant", "content": "你现在住哪里？"}],
    )
    actions = build_memory_actions_from_receipt(receipt)
    clean = sanitize_turn_trace({"turn_id": "t", "memory_actions": actions})
    assert any(a["action"] in ("supersede", "conflict_pending") and a["id"]
               for a in clean["memory_actions"]), (receipt, clean)
    assert "枫汀" not in json.dumps(clean, ensure_ascii=False)
    assert "虚构城" not in json.dumps(clean, ensure_ascii=False)


def test_future_slot_fails_closed(store, monkeypatch):
    import memory.sqlite_store as ss
    _plant(store, "未来槽旧值")
    monkeypatch.setattr(
        ss, "_infer_fact_slot",
        lambda text: ("future_slot", "旧值") if "旧值" in (text or "")
        else (None, None),
    )
    assert store._complete_correction_fragment(
        "新值", context_text="你现在住哪里？", current_text="不对，新值"
    ) == "新值"


def test_add_memory_sensitive_before_meta(store):
    out = store.add_memory_text("不对，刚说错了，不是密码是123456",
                                source="user")
    assert out.get("event") == "SENSITIVE", out


def test_meta_trailing_after_strong_correction_keeps_fact(store):
    detected = _detect_correction("不对，我平时喜欢粗钢笔，刚才说错了")
    assert detected is not None
    assert detected["fact"] == "我平时喜欢粗钢笔", detected
    _plant_home(store)
    _turn(store, "不对，我平时喜欢粗钢笔，刚才说错了", "fake-res-meta-tail")
    assert "我平时喜欢粗钢笔" in _live(store), _live(store)
    _assert_no_fake(store, "说错了")


def test_meta_dunhao_negation_then_value(store):
    detected = _detect_correction("不对，刚说错了，不是细尖、是粗尖")
    assert detected is not None and detected["fact"] == "是粗尖", detected
    _plant_home(store)
    receipt = _turn(store, "不对，刚说错了，不是细尖、是粗尖",
                    "fake-res-dunhao")
    assert _live(store) == [OLD_HOME], receipt
    assert receipt["held"], receipt


def test_meta_only_trailing_budui_clause_not_stored(store):
    _plant_home(store)
    _turn(store, "不对，刚说错了，细尖不对", "fake-res-meta-neg")
    assert _live(store) == [OLD_HOME]


def test_distill_markers_synced_with_lead():
    from memory.correction_text import distill_correction_fact
    assert distill_correction_fact("口误了，口误了，口误了") is None
    assert distill_correction_fact("嘴瓢了，我喜欢粗尖") == "我喜欢粗尖"


def test_style_clause_fact_not_duplicated(store):
    _plant_home(store)
    _plant(store, OLD_PEN, decay_kind="stable")
    _turn(store, "不对，刚说错了。我平时喜欢粗钢笔，而且说简单点",
          "fake-res-style-dedupe")
    assert _live(store).count("我平时喜欢粗钢笔") == 1, _live(store)
    _assert_no_fake(store, "说简单点", "说错了")
