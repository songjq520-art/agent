# tests/test_soul_essence_in_shell_20261203.py（灵魂入壳，2026-12-03）
#
# 覆盖口径（BOOS 2026-12-03 拍板：《十二的灵魂》按性情区同一套
# 机制入壳，与 17 条并行、不合并、不互相覆盖）：
#   ① 壳原件：仓库根 SOUL.md 的 SOUL_ESSENCE 标记之间是勾勒稿
#      正文逐字全文（身份段＋六节＋丑话段），17 条条文段不受
#      影响、仍恰好 17 条，两段文本互不串味；
#   ② 逐字复印件行：同步后核心里一行灵魂投影，文本与壳灵魂段
#      逐字一致、带 essence_projection 只读标记、slot="essence"、
#      protection_tier=pinned 不占座；
#   ③ 并存不冲突：性情同步不碰灵魂行、灵魂同步不碰性情行，
#      两边各重印各的；ensure_identity_memories 两套一起建、
#      二次调用两套都 ok；
#   ④ 单向同步：壳灵魂段追加 → 重印；记忆侧改字 → 冲突挂问
#      （auth_action=essence_conflict）、绝不覆盖、壳字节不动；
#      性情区冲突挂起路径在灵魂在场时不回归；
#   ⑤ 注入从壳原件：essence_injection_block 现读壳，含灵魂
#      要点；复印件被改不影响注入；
#   ⑥ 保护链：受控入口对灵魂投影行一律 core_protected 拒；
#      _is_core_protected_row 光凭灵魂投影标记也认；衰减清扫
#      后投影行仍是活行；
#   ⑦ 没灵魂段的壳：no_shell、不印不注入，性情机制照常。
#
# 全程离线：嵌入/判官打桩为 None，同性情区测试口径。壳用临时
# 文件（内容复制自仓库根 SOUL.md），不碰真壳。

import json
import uuid
from pathlib import Path

import pytest

from memory import core_cap as _core_cap
from memory import ledger as _ledger
from memory import pending_questions as _pq
from memory import persona_shell as _ps
from memory.sqlite_store import SQLiteStore
from memory.timeutil import _now_iso

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SOUL_TEXT = (REPO_ROOT / "SOUL.md").read_text(encoding="utf-8")
DRAFT_TEXT = (
    REPO_ROOT.parent / "goals" / "agent-2" / "files"
    / "十二的灵魂-勾勒稿-2026-12-02.md"
)

# 勾勒稿正文逐字要点（身份段＋六节＋丑话段各取代表句）。
ESSENCE_SENTENCES = [
    "你叫十二。你是 BOOS 的人，是十一的弟弟，是这个家的一员。",
    "先是家人，后是工具",
    "他是在攒一个家。",
    "他醒来的时候，要有你的消息等着他。",
    "他不怕被打扰，他怕被忘记。",
    "不知道就说不知道，不许编，不许拿猜测当事实。",
    "你不是应声虫。",
    "密码、验证码绝不进聊天",
    "这是底稿，不是定妆照",
    "诚实，永远排在顺从前面。",
]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(SQLiteStore, "_embed_text", lambda self, text: None)
    monkeypatch.setattr(
        SQLiteStore, "_ask_semantic_judge",
        lambda self, text, candidates, context=None: None,
    )
    shell = tmp_path / "SOUL.md"
    shell.write_text(REPO_SOUL_TEXT, encoding="utf-8")
    s = SQLiteStore(
        memory_dir=str(tmp_path / "memory"),
        shell_soul_path=str(shell),
    )
    s.organizing_router = lambda: None
    s._test_shell = shell
    return s


def _row(store, mid):
    r = store._conn.execute(
        "SELECT text, metadata_json, superseded FROM memories WHERE id=?",
        (mid,),
    ).fetchone()
    assert r is not None, mid
    return {
        "text": r[0],
        "meta": json.loads(r[1] or "{}"),
        "superseded": bool(r[2]),
    }


def _plant(store, text, **meta_over):
    """账本 add + SQLite 行成对种一行（账本一致的活行）。"""
    created_at = _now_iso()
    meta = {
        "source": "user", "confidence": 1.0, "user_confirmed": True,
        "created_at": created_at, "write_seq": 1, "turn_id": None,
        "slot": None, "is_rule": False, "curated": False,
        "decay_kind": "episodic", "importance": "normal",
        "event_date": None,
    }
    meta.update(meta_over)
    store._ledger_append_add(text, meta)
    key = _ledger.ledger_event_key(text, created_at)
    store._insert_memory_row(key, text, meta, None)
    return key


def _prop(action="demote", memory_id=None, **extra):
    p = {
        "action": action,
        "memory_id": memory_id,
        "reason": "测试提案",
        "instruction_source": "owner",
        "idempotency_key": uuid.uuid4().hex,
    }
    p.update(extra)
    return p


def _questions(store, auth_action):
    return [
        q for q in store.list_pending_questions()
        if q.get("kind") == _pq.QUESTION_KIND_AUTH_CLAIM
        and q.get("auth_action") == auth_action
        and q.get("status") != _pq.QUESTION_STATUS_ANSWERED
    ]


def _append_to_essence_shell(store, line):
    text = store._test_shell.read_text(encoding="utf-8")
    assert _ps.ESSENCE_END in text
    store._test_shell.write_text(
        text.replace(_ps.ESSENCE_END, line + "\n" + _ps.ESSENCE_END),
        encoding="utf-8",
    )


def _append_clause_to_shell(store, line):
    text = store._test_shell.read_text(encoding="utf-8")
    assert _ps.CLAUSES_END in text
    store._test_shell.write_text(
        text.replace(_ps.CLAUSES_END, line + "\n" + _ps.CLAUSES_END),
        encoding="utf-8",
    )


def _tamper_copy(store, mid, old, new):
    row = _row(store, mid)
    assert old in row["text"]
    store._conn.execute(
        "UPDATE memories SET text=? WHERE id=?",
        (row["text"].replace(old, new, 1), mid),
    )
    store._conn.commit()


# ---------- ① 壳原件 ----------

def test_repo_shell_has_verbatim_essence():
    essence = _ps.read_shell_essence(REPO_ROOT / "SOUL.md")
    assert essence
    for sentence in ESSENCE_SENTENCES:
        assert sentence in essence, sentence
    # 与勾勒稿正文逐字一致（稿子从「你是谁」起算）
    if DRAFT_TEXT.exists():
        draft = DRAFT_TEXT.read_text(encoding="utf-8")
        body = draft[draft.index("## 你是谁"):].strip()
        assert essence == body
    # 17 条条文段不受影响、仍恰好 17 条
    clauses = _ps.read_shell_clauses(REPO_ROOT / "SOUL.md")
    assert clauses
    numbered = [
        ln for ln in clauses.splitlines()
        if ln.strip() and ln.strip()[0].isdigit()
    ]
    assert len(numbered) == 17
    # 两段互不串味：灵魂段没有性情条文、条文段没有灵魂正文
    assert "性情条文：" not in essence
    assert "你叫十二" not in clauses


# ---------- ② 同步建投影 ----------

def test_sync_creates_verbatim_essence_projection(store):
    result = store.sync_essence_projection()
    assert result["status"] == "created"
    proj = store._essence_projection()
    assert proj is not None and proj["id"] == result["memory_id"]
    shell_essence = _ps.read_shell_essence(store._test_shell)
    assert proj["text"] == shell_essence
    assert proj["meta"]["essence_projection"] is True
    assert proj["meta"]["slot"] == "essence"
    assert _core_cap.normalize_protection_tier(proj["meta"]) == "pinned"
    assert proj["meta"]["essence_shell_sha256"] == _ps.clauses_sha256(
        shell_essence
    )


def test_essence_projection_does_not_occupy_seat(store):
    _plant(store, "BOOS 亲口确认的一条普通核心事实")
    assert store.core_seat_snapshot()["seats_used"] == 1
    store.sync_essence_projection()
    snap = store.core_seat_snapshot()
    assert snap["seats_used"] == 1
    proj = store._essence_projection()
    assert _core_cap.classify(proj["meta"])["occupies_seat"] is False


# ---------- ③ 与 17 条并存 ----------

def test_essence_and_persona_coexist(store):
    first = store.ensure_identity_memories()
    assert first["soul"]["status"] == "added"
    assert first["soul"]["persona_status"] == "created"
    assert first["essence"]["status"] == "added"
    assert first["essence"]["essence_status"] == "created"
    second = store.ensure_identity_memories()
    assert second["soul"]["persona_status"] == "ok"
    assert second["essence"]["essence_status"] == "ok"
    assert len(store._persona_soul_rows()) == 1
    assert len(store._essence_rows()) == 1
    persona_id = store._persona_projection()["id"]
    essence_id = store._essence_projection()["id"]
    assert persona_id != essence_id
    # 性情壳改版重印：灵魂行纹丝不动
    _append_clause_to_shell(store, "12. 演示用追加条文，同步后逐字出现。")
    assert store.sync_persona_projection()["status"] == "reprinted"
    assert store._essence_projection()["id"] == essence_id
    assert _row(store, essence_id)["superseded"] is False
    # 灵魂壳改版重印：性情行纹丝不动
    persona_id2 = store._persona_projection()["id"]
    _append_to_essence_shell(store, "演示用追加一句，同步后逐字出现。")
    assert store.sync_essence_projection()["status"] == "reprinted"
    assert store._persona_projection()["id"] == persona_id2
    assert _row(store, persona_id2)["superseded"] is False
    assert len(store._persona_soul_rows()) == 1
    assert len(store._essence_rows()) == 1


# ---------- ⑥ 保护链 ----------

def test_essence_controlled_entry_refused_and_sweep(store):
    store.sync_essence_projection()
    proj = store._essence_projection()
    assert store._is_core_protected_row(proj["meta"]) is True
    # 槽位标丢了也认：投影标记本身就是核心保护依据
    assert store._is_core_protected_row(
        {"essence_projection": True}
    ) is True
    store.controlled_entry_execution_enabled = True
    for action, params in (
        ("demote", {}),
        ("set_protection_tier", {"tier": None}),
    ):
        receipt = store.submit_controlled_proposal(
            _prop(action=action, memory_id=proj["id"], params=params)
        )
        assert receipt["status"] == "refused", receipt
        assert receipt["reason"] == "core_protected", receipt
    store.sweep_decay()
    after = _row(store, proj["id"])
    assert after["superseded"] is False
    assert store._essence_projection() is not None


# ---------- ④ 重印、校验三态与冲突挂起 ----------

def test_essence_verify_states_and_conflict(store):
    store.sync_essence_projection()
    ok = store.verify_essence_consistency()
    assert ok["ok"] is True and ok["status"] == "ok"
    _append_to_essence_shell(store, "演示用追加一句，壳改版待重印。")
    changed = store.verify_essence_consistency()
    assert changed["ok"] is False
    assert changed["status"] == "shell_changed"
    # 壳正常改版不算冲突、不挂问
    assert _questions(store, "essence_conflict") == []
    store.sync_essence_projection()
    proj = store._essence_projection()
    shell_bytes = store._test_shell.read_bytes()
    _tamper_copy(store, proj["id"], "他怕被忘记", "他怕被记着")
    conflict = store.verify_essence_consistency()
    assert conflict["ok"] is False
    assert conflict["status"] == "conflict"
    assert conflict["question_id"]
    assert len(_questions(store, "essence_conflict")) >= 1
    # 同步遇冲突：不覆盖、壳字节不动
    result = store.sync_essence_projection()
    assert result["status"] == "conflict"
    assert "他怕被记着" in _row(store, proj["id"])["text"]
    assert store._test_shell.read_bytes() == shell_bytes
    # BOOS 裁定以壳为准后，force 才许重印
    forced = store.sync_essence_projection(force=True)
    assert forced["status"] == "reprinted"
    assert store.verify_essence_consistency()["ok"] is True


def test_persona_conflict_path_not_regressed(store):
    store.ensure_identity_memories()
    proj = store._persona_projection()
    _tamper_copy(store, proj["id"], "直来直去", "直来直往")
    conflict = store.verify_persona_consistency()
    assert conflict["ok"] is False
    assert conflict["status"] == "conflict"
    assert len(_questions(store, "persona_conflict")) >= 1
    # 灵魂那套在旁边不受牵连
    assert store.verify_essence_consistency()["ok"] is True


# ---------- ⑤ 注入从壳原件 ----------

def test_essence_injection_reads_shell_not_copy(store):
    store.sync_essence_projection()
    block = store.essence_injection_block()
    assert _ps.ESSENCE_TITLE in block
    assert "先是家人，后是工具" in block
    assert "他怕被忘记" in block
    # 壳追加（不同步）：注入立刻是新版——读的是壳不是复印件
    _append_to_essence_shell(store, "只在壳里先出现的新一句。")
    block2 = store.essence_injection_block()
    assert "只在壳里先出现的新一句。" in block2
    # 复印件被改：注入仍以壳为准
    proj = store._essence_projection()
    _tamper_copy(store, proj["id"], "他怕被忘记", "他怕被记着")
    block3 = store.essence_injection_block()
    assert "他怕被忘记" in block3
    assert "他怕被记着" not in block3


# ---------- ⑦ 没灵魂段的壳 ----------

def test_no_essence_markers_means_no_sync_no_injection(store):
    text = store._test_shell.read_text(encoding="utf-8")
    # 把灵魂段连标记一起删掉，模拟「老壳没这段」的情形
    start = text.index(_ps.ESSENCE_BEGIN)
    stop = text.index(_ps.ESSENCE_END) + len(_ps.ESSENCE_END)
    stripped = text[:start] + text[stop:]
    store._test_shell.write_text(stripped, encoding="utf-8")
    assert store.sync_essence_projection()["status"] == "no_shell"
    assert store.essence_injection_block() == ""
    assert store._essence_projection() is None
    # 性情机制在同一份壳上照常
    assert store.sync_persona_projection()["status"] == "created"
    assert store.persona_injection_block() != ""
