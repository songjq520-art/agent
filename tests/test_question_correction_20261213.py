# 问句与纠正第一期回归（2026-12-13）：虚构数据、零真 API。
# 只 mock 向量与判官边界；言语行为、入口、槽位、纠正和落库都跑真实代码。

import json
import math
import re

import pytest

from memory import ledger as _ledger
from memory.sqlite_store import SQLiteStore
from memory.timeutil import _now_iso

HOME = "我住虚构镇示例巷这边，晚上倒是挺安静的"
OLD_EAR = "对了我平时听歌都喜欢入耳式的耳机"
NEW_EAR = "我平时用头戴式的，入耳的戴久了耳朵疼"


@pytest.fixture
def store(tmp_path, monkeypatch):
    state = {"head_sim": 0.75, "embed_none": False, "judge_fail": False,
             "judge_calls": [], "judge_mode": None, "normalized": None}

    def embed(self, text):
        if state["embed_none"]:
            return None
        s = text or ""
        if "头戴" in s:
            x = state["head_sim"]
            return [x, math.sqrt(max(0.0, 1 - x * x)), 0.0, 0.0]
        if "入耳" in s or "钢笔" in s:
            return [1.0, 0.0, 0.0, 0.0]
        if "虚构" in s or "示例" in s:
            return [0.0, 1.0, 0.0, 0.0]
        if "荷湾" in s or "播客" in s:
            return [0.0, 0.0, 1.0, 0.0]
        if "脑子短路" in s or "手误" in s or "手滑" in s:
            return [0.36, 0.0, math.sqrt(1 - 0.36 ** 2), 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def judge(self, text, candidates, context=None):
        state["judge_calls"].append((text, list(candidates or [])))
        if state["judge_fail"]:
            return None
        # competent mock：只根据真实送审的整轮候选句和旧行裁决。
        if "纠正轮整轮裁决" not in (text or ""):
            return None
        if state["judge_mode"] == "coexist":
            return {"action": "coexist", "should_supersede": False,
                    "target_id": None, "new_sentence_idx": None,
                    "reason": "mock 判可并存"}
        pairs = re.findall(r"^(\d+)\. (.+)$", text, re.M)
        idx = next((int(i) for i, s in pairs if "头戴" in s), None)
        target = next((c for c in candidates or []
                       if "入耳" in (c.get("text") or "")), None)
        if idx is None or target is None:
            return {"action": "uncertain", "should_supersede": False,
                    "target_id": None, "new_sentence_idx": None,
                    "reason": "mock 拿不准"}
        return {"action": "supersede", "is_correction": True,
                "should_supersede": True, "target_id": target["id"],
                "new_sentence_idx": idx, "normalized_new_fact": state["normalized"],
                "provider": "mock", "model": "mock", "reason": "同主题纠正"}

    monkeypatch.setattr(SQLiteStore, "_embed_text", embed)
    monkeypatch.setattr(SQLiteStore, "_ask_semantic_judge", judge)
    monkeypatch.setattr(SQLiteStore, "_ask_importance_judge",
                        lambda self, text, context=None: None)
    monkeypatch.setattr(SQLiteStore, "_judge_degraded", lambda self: False)
    s = SQLiteStore(memory_dir=str(tmp_path / "memory"))
    s.organizing_router = lambda: None
    s._test_state = state
    return s


def _plant(store, text, **over):
    created = _now_iso()
    key = _ledger.ledger_event_key(text, created + text + str(over))
    meta = {"source": "user", "confidence": 1.0, "user_confirmed": True,
            "created_at": created, "write_seq": over.pop("write_seq", 1),
            "turn_id": None, "slot": None, "is_rule": False,
            "curated": False, "decay_kind": "stable", "importance": "high",
            "event_date": None}
    meta.update(over)
    store._insert_memory_row(key, text, meta, None)
    return key


def _turn(store, text, turn_id="t"):
    r = store.save_turn([{"role": "user", "content": text},
                         {"role": "assistant", "content": "好的"}],
                        turn_id=turn_id)
    th = getattr(store, "_turn_organize_thread", None)
    if th is not None and th.is_alive():
        th.join(timeout=30)
    return r


def _live(store):
    return [r[0] for r in store._conn.execute(
        "SELECT text FROM memories WHERE superseded=0 AND deleted=0 "
        "AND voided=0 ORDER BY rowid").fetchall()]


def _meta(store, text):
    row = store._conn.execute(
        "SELECT metadata_json, superseded FROM memories WHERE text=?",
        (text,)).fetchone()
    return (json.loads(row[0]), row[1]) if row else (None, None)


def _pending(store):
    return store.pending_questions.list_unanswered()


@pytest.mark.parametrize("text,slot", [
    ("那我住哪儿", "residence"), ("我住哪里", "residence"),
    ("我住什么地方", "residence"), ("我住在什么城市", "residence"),
    ("告诉我我住哪儿", "residence"), ("我家在哪儿", "residence"),
    ("我叫什么名字", "user_name"), ("我叫啥来着", "user_name"),
    ("我喜欢啥", None), ("我在哪儿", "residence"),
    ("你记得我住哪儿不", "residence"), ("那我住哪儿？", "residence"),
])
def test_speech_act_questions(text, slot):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act(text)
    assert r.has_question and r.confidence == "high", r
    assert r.question_slot == slot, r


def test_speech_act_normal_chinese_boundaries():
    from memory.speech_act import analyze_speech_act
    assert analyze_speech_act("我什么都吃").act == "declarative"
    assert analyze_speech_act("今天没什么事").has_question is False
    assert analyze_speech_act("我不得不出门").has_question is False
    assert analyze_speech_act("记住我住枫汀").has_question is False
    assert analyze_speech_act("我知道他住哪儿").act == "ambiguous"
    assert analyze_speech_act("我住虚构镇吧").confidence != "high"


def test_original_question_classify_scene_retrieve_and_no_receipt(store):
    from main import retrieve_memory_context
    from tools.followup_rewrite import classify_turn
    from tools.response_tact import decide_scene
    from web.server import _slot_conflict_reply_text
    _plant(store, HOME, slot="residence")
    for i in range(6):
        _plant(store, f"我喜欢第{i}种虚构茶", write_seq=i + 2)
    calls = []
    kind = classify_turn("那我住哪儿", [{"role": "user", "content": "耳机呢"}],
                         {}, model_caller=lambda p: calls.append(p) or "chitchat")
    assert kind == "followup_question" and calls == []
    scene = decide_scene("那我住哪儿", turn_kind="chitchat", prev_mode="chat")
    assert scene.scene in ("question", "followup")
    memories = retrieve_memory_context(store, "那我住哪儿", turn_id="q",
                                       min_score=0.65)
    assert memories and memories[0]["text"] == HOME and len(memories) <= 5
    assert _slot_conflict_reply_text(
        store, ["我住枫汀"], user_text="那我住哪儿") is None


@pytest.mark.parametrize("text", [
    "那我住哪儿", "那我住哪儿？", "你知道我住哪吗", "我住哪儿呢",
    "那我住哪", "我在哪", "我住哪", "我住哪里", "那我住哪儿来着",
    "我住哪儿啊", "我家在哪儿", "我住哪边", "我住什么地方",
    "我住在什么城市", "告诉我我住哪儿", "你记得我住哪儿不",
    "我住哪儿不", "我在哪儿", "我叫什么", "我喜欢什么",
    "我叫什么名字", "我叫啥来着", "我喜欢吃啥", "我喜欢啥",
    "那我叫啥", "我住虚构镇吗", "我住虚构镇吧",
])
def test_question_variants_never_store_or_hold(store, text):
    _plant(store, HOME, slot="residence")
    _plant(store, "我叫阿明", slot="user_name", write_seq=2)
    _plant(store, "我喜欢吃番茄面", write_seq=3)
    before = _live(store)
    _turn(store, text)
    assert _live(store) == before
    assert _pending(store) == []


def test_embedded_clause_holds_in_background(store):
    _turn(store, "我知道他住哪儿")
    assert _live(store) == []
    qs = _pending(store)
    assert len(qs) == 1 and qs[0]["review_by"] == "muse"
    assert qs[0]["ask_in_chat"] is False
    assert store.pending_questions.drain_for_chat() == []


def test_common_door_rejects_question_and_meta(store):
    assert store.add_memory_text(
        "那我住哪儿", source="user", decay_kind="stable"
    )["event"] == "INTAKE_DROPPED"
    assert store.add_memory_text(
        "手误打错了", source="user", decay_kind="stable"
    )["event"] == "INTAKE_DROPPED"
    assert _live(store) == []


@pytest.mark.parametrize("text", [
    "我住在潮港", "我住在虚构镇北苑三号楼", "我住示例",
    "我住老家", "我住公司宿舍", "记住我住枫汀", "我什么都吃",
])
def test_normal_statements_live(store, text):
    _turn(store, text)
    assert _live(store), text


@pytest.mark.parametrize("text", ["我住外面", "我住北", "我住老地方"])
def test_bare_residence_holds(store, text):
    _turn(store, text)
    assert _live(store) == []
    qs = _pending(store)
    assert qs and qs[0]["ask_in_chat"] is False
    assert qs[0].get("intake_category") == "slot_value_uncertain"


def test_single_slot_conflict_background_not_double_live(store):
    _plant(store, "我住青屿", slot="residence")
    r = _turn(store, "我住枫汀")
    assert _live(store) == ["我住青屿"] and r["held"]
    qs = _pending(store)
    assert len(qs) == 1 and qs[0]["kind"] == "slot_conflict_pending"
    assert qs[0]["review_by"] == "muse" and qs[0]["ask_in_chat"] is False
    assert qs[0]["candidate_text"] == "我住枫汀" and qs[0]["conflict_rows"]
    assert store.pending_questions.drain_for_chat() == []


def test_direct_single_slot_conflict_held(store):
    _plant(store, "我住青屿", slot="residence")
    out = store.add_memory_text("我住枫汀", source="user", decay_kind="stable")
    assert out["event"] == "INTAKE_HELD"
    assert out["intake_category"] == "slot_conflict_pending"
    assert _live(store) == ["我住青屿"]


def test_mixed_question_and_statement(store):
    _plant(store, HOME, slot="residence")
    _turn(store, "那我住哪儿，对了我不吃芹菜")
    assert HOME in _live(store)
    assert any("不吃芹菜" in x for x in _live(store))
    assert not any("住哪儿" in x for x in _live(store))


def test_greeting_and_chat_not_stored(store):
    from tools.response_tact import decide_scene
    assert decide_scene("在吗", turn_kind="chitchat").scene == "chat"
    assert decide_scene("在吗，有点无聊", turn_kind="chitchat").scene == "chat"
    _turn(store, "在吗，有点无聊")
    assert _live(store) == []


@pytest.mark.parametrize("lead", [
    "手误打错了", "刚说错了", "记岔了", "嘴瓢了", "手滑打错了",
    "我脑子短路了",
])
def test_correction_variants_supersede(store, lead):
    old = _plant(store, OLD_EAR)
    store._last_context_ids = [old]
    _turn(store, f"不对，{lead}，不是入耳的。{NEW_EAR}")
    assert OLD_EAR not in _live(store), _live(store)
    assert NEW_EAR in _live(store)
    meta, _ = _meta(store, NEW_EAR)
    assert meta["decay_kind"] == "stable" and meta["importance"] == "high"
    assert lead not in _live(store)


def test_original_correction_program_direct_zero_judge(store):
    old = _plant(store, OLD_EAR)
    store._last_context_ids = [old]
    _turn(store, f"不对，手误打错了，不是入耳的。{NEW_EAR}")
    assert OLD_EAR not in _live(store) and NEW_EAR in _live(store)
    assert store._test_state["judge_calls"] == []


def test_bare_value_negated_old_locates(store):
    old = _plant(store, OLD_EAR)
    store._last_context_ids = [old]
    _turn(store, "不是入耳的，是头戴式的")
    assert OLD_EAR not in _live(store), _live(store)
    assert any("头戴式" in x and "耳机" in x for x in _live(store))


def test_unrelated_true_sentence_not_mis_topped(store):
    home = _plant(store, HOME, slot="residence")
    old = _plant(store, OLD_EAR, write_seq=2)
    store._last_context_ids = [home, old]
    _turn(store, "不对，手误打错了，不是入耳的。我平时用头戴式的。"
                 "我下周要去荷湾出差。")
    assert HOME in _live(store) and OLD_EAR not in _live(store)
    assert any("荷湾出差" in x for x in _live(store)), _live(store)


def test_gray_turn_one_judge_and_other_sentence_normal(store):
    store._test_state["head_sim"] = 0.55
    old = _plant(store, OLD_EAR)
    _plant(store, "我平时喜欢听播客", write_seq=2)
    store._last_context_ids = [old]
    _turn(store, "不对，我记混了。我平时用头戴式的。我最近爱看纪录片。")
    correction_calls = [c for c in store._test_state["judge_calls"]
                        if "纠正轮整轮裁决" in c[0]]
    assert len(correction_calls) == 1, store._test_state["judge_calls"]
    assert OLD_EAR not in _live(store)
    assert any("纪录片" in x for x in _live(store))


def test_judge_offline_gray_background_hold(store):
    store._test_state.update(head_sim=0.55, judge_fail=True)
    old = _plant(store, OLD_EAR)
    store._last_context_ids = [old]
    _turn(store, "不对，我记混了。我平时用头戴式的。")
    assert _live(store) == [OLD_EAR]
    qs = [q for q in _pending(store) if q["kind"] == "correction_conflict_pending"]
    assert len(qs) == 1 and qs[0]["ask_in_chat"] is False
    assert store.pending_questions.drain_for_chat() == []


def test_vector_unavailable_multi_candidate_judge_offline_holds(store):
    store._test_state.update(embed_none=True, judge_fail=True)
    old = _plant(store, OLD_EAR)
    _plant(store, "我平时喜欢听播客", write_seq=2)
    store._last_context_ids = [old]
    _turn(store, "不对，我记混了。我平时用头戴式的。")
    assert OLD_EAR in _live(store)
    assert not any("头戴" in x for x in _live(store))
    assert any(q["kind"] == "correction_conflict_pending"
               for q in _pending(store))


def test_core_row_judge_suggestion_never_auto_tops(store):
    store._test_state["head_sim"] = 0.55
    old = _plant(store, OLD_EAR, curated=True)
    store._last_context_ids = [old]
    _turn(store, "不对，我记混了。我平时用头戴式的。")
    assert OLD_EAR in _live(store)
    assert not any("头戴" in x for x in _live(store))
    qs = [q for q in _pending(store) if q["kind"] == "correction_conflict_pending"]
    assert qs and qs[0]["ask_in_chat"] is False and qs[0].get("judge_suggestion")


def test_fake_residence_and_pen_regression(store):
    _plant(store, HOME, slot="residence")
    _turn(store, "不对，手误打错了", "a")
    _turn(store, "不对，刚说错了，不是细尖", "b")
    assert _live(store) == [HOME]
    _plant(store, "对了，我平时写字都喜欢用细尖的钢笔", write_seq=2)
    _turn(store, "不对，刚说错了，不是细尖。我平时喜欢粗一点的钢笔，细的写着累", "c")
    assert HOME in _live(store)
    assert any("粗一点的钢笔" in x for x in _live(store))
    assert not any("细尖的钢笔" in x for x in _live(store))


# ---- 2026-12-13 独立验收返修：几X了陈述 / coexist 整轮一次 /
# ---- normalized 程序校验 / 无锚定他人行 / legacy 向量不可用 ----

@pytest.mark.parametrize("text", [
    "我在枫汀住了几年了", "我住在枫汀几年了", "我工作几年了",
    "我去了几次了",
])
def test_first_person_ji_le_is_statement_not_silent_drop(store, text):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act(text)
    assert not (r.has_question and r.confidence == "high"), r
    _turn(store, text)
    assert _live(store) or _pending(store), text


@pytest.mark.parametrize("text", [
    "住了几年", "几年了？", "你在枫汀住了几年了", "我住了几年",
    "我工作几年了呢", "住在枫汀几年了",
])
def test_ji_question_boundaries_stay_questions(text):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act(text)
    assert r.has_question and r.confidence == "high", r


def test_speech_act_repair_boundaries(store):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act("我不确定是不是他")
    assert not (r.has_question and r.confidence == "high"), r
    assert analyze_speech_act("她长得怎么样我都喜欢").has_question is False
    assert analyze_speech_act("我今天怎么都睡不着").has_question is False
    _turn(store, "我住得挺舒服")
    assert _live(store) or _pending(store)


def test_gray_coexist_one_judge_and_meta_lead_not_live(store):
    store._test_state.update(head_sim=0.55, judge_mode="coexist")
    old = _plant(store, OLD_EAR)
    store._last_context_ids = [old]
    _turn(store, "不对，我脑子短路了。我平时用头戴式的")
    correction_calls = [c for c in store._test_state["judge_calls"]
                        if "纠正轮整轮裁决" in c[0]]
    assert len(correction_calls) == 1, store._test_state["judge_calls"]
    assert OLD_EAR in _live(store)
    assert not any("脑子短路" in x for x in _live(store)), _live(store)
    assert any("头戴" in x for x in _live(store)), _live(store)


def _two_ear_rows(store):
    old = _plant(store, OLD_EAR)
    _plant(store, "我跑步时也喜欢入耳式的耳机", write_seq=2)
    store._last_context_ids = [old]
    return old


@pytest.mark.parametrize("normalized", [
    "我住枫汀市示例区",      # 不含新值 + 凭空拼住所槽 + 话题无关
    "我喜欢头戴式的帽子",    # 含新值但话题与旧行无关
])
def test_bare_normalized_hallucination_held_not_topped(store, normalized):
    store._test_state["normalized"] = normalized
    _two_ear_rows(store)
    before = _live(store)
    _turn(store, "不是入耳的，是头戴式的")
    assert _live(store) == before, _live(store)
    assert any(q["kind"] == "correction_conflict_pending"
               for q in _pending(store))


def test_bare_normalized_grounded_still_supersedes(store):
    store._test_state["normalized"] = "我平时听歌用头戴式的耳机"
    _two_ear_rows(store)
    _turn(store, "不是入耳的，是头戴式的")
    assert OLD_EAR not in _live(store), _live(store)
    assert "我平时听歌用头戴式的耳机" in _live(store)


def test_negated_unique_other_person_without_anchor_held(store):
    other = "我朋友平时喜欢入耳式的耳机"
    _plant(store, other)
    store._last_context_ids = []
    _turn(store, "不是入耳的，是头戴式的")
    assert _live(store) == [other], _live(store)
    assert any(q["kind"] == "correction_conflict_pending"
               for q in _pending(store))


def test_negated_unique_other_person_with_context_anchor(store):
    other = "我朋友平时喜欢入耳式的耳机"
    mid = _plant(store, other)
    store._last_context_ids = [mid]
    _turn(store, "不是入耳的，是头戴式的")
    assert other not in _live(store), _live(store)
    assert any("朋友" in x and "头戴" in x for x in _live(store))


def test_legacy_single_candidate_vector_unavailable_no_bare_top(store):
    # 无关单候选（上下文兜底捞来的住所行）+ 向量不可用：不许裸顶。
    # 文本有话题锚的旧契约（钥匙挂窗边→钥匙挂门口）不在此列。
    store._test_state["embed_none"] = True
    old = _plant(store, HOME, slot="residence")
    store._last_context_ids = [old]
    out = store.correct_memory(
        "我平时用头戴式的耳机", "我平时用头戴式的耳机",
        exclude_identical_to_new=True, explicit_correction=True)
    assert out["status"] == "ambiguous", out
    assert _live(store) == [HOME]


# ---- 2026-12-13 真 API 补漏：疑问代词作定语/宾语是封闭功能类 ----
# 虚构用例：疑问句答对却落正式库：旧门靠动词白名单认
# 「什么」，「用」不在表里就漏。不加动词、不穷举名词——什么/啥只要
# 不是任指、否定不定、列举省略或条件不定，作定语还是宾语都是提问。

@pytest.mark.parametrize("text", [
    "我平时打字用什么键盘",      # 虚构用例
    "我用什么键盘",
    "我用的什么键盘",
    "我平时穿什么鞋",
    "我通勤坐什么车",
    "我平时戴什么耳机",
    "我选了什么颜色",
    "我报了什么班",
    "我平时用什么软件记账",      # 什么+名词 后面还有谓语
    "我靠什么提神",
    "我刚才说什么了",            # 宾语 + 句尾了
    "什么键盘好用",              # 句首定语
    "我平时打字用啥键盘",
    "没什么事吗",                # 句尾吗压过否定不定
    "我是不是用什么都行",        # 正反问压过任指
    "为什么都这么贵",            # 都不是任指
    "凭什么都让我做",
    "我为啥都睡不着",
])
def test_what_determiner_object_questions(text):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act(text)
    assert r.has_question and r.confidence == "high", r


@pytest.mark.parametrize("text", [
    "我什么都吃",                # 任指
    "我用什么都行",
    "什么键盘都行",
    "我什么键盘都能用",
    "什么机械键盘我都喜欢",      # 任指，名词长一点
    "随便用什么键盘都行",
    "不管什么键盘我都用",
    "今天没什么事",              # 否定不定
    "今天没啥事",
    "我没买什么东西",
    "我没说什么",
    "我没用过什么好键盘",
    "我没去什么地方",
    "我买了键盘什么的",          # 列举省略
    "有什么事就说",              # 条件不定
])
def test_what_universal_negative_not_questions(text):
    from memory.speech_act import analyze_speech_act
    r = analyze_speech_act(text)
    assert r.has_question is False, r


@pytest.mark.parametrize("text", [
    "我平时打字用什么键盘", "我平时穿什么鞋", "我选了什么颜色",
])
def test_what_question_never_store_or_hold(store, text):
    _plant(store, "我平时用机械键盘，薄膜的手感太软")
    before = _live(store)
    _turn(store, text)
    assert _live(store) == before
    assert _pending(store) == []
